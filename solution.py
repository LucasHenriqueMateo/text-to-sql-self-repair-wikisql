# %% [markdown]
# # Text-to-SQL Agent with Self-Repair — Execution-Accuracy Eval on WikiSQL
#
# **Headline (filled in after the run below):** a small open code model
# (Qwen2.5-Coder-1.5B-Instruct) turns plain-English questions into SQL that
# is executed against a real in-memory SQLite table, and we measure whether
# giving the model **one self-repair retry** on a failing/empty query
# measurably improves **execution accuracy** — not string-match accuracy.
#
# This is the canonical "talk to your data" agent pattern: the LLM is the
# reasoner, SQLite is the tool it drives, and the question we answer is
# *does grounding the model in a real schema, with one chance to fix its own
# mistake, produce a trustworthy data-QA agent?*
#
# We use the WikiSQL benchmark (mirrored on Kaggle), where every row is
# self-contained: a question, a single-table schema + data, and a gold SQL
# query (in both human-readable and structured `sel/agg/conds` form).

# %%
import ast
import json
import os
import random
import re
import sqlite3
import time
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

N_SAMPLE = 30
MAX_NEW_TOKENS = 96

ON_KAGGLE = os.path.exists("/kaggle/input")
print(f"ON_KAGGLE = {ON_KAGGLE}")

# %% [markdown]
# ## 1. Setup
#
# **Model:** `qwen-lm/qwen2.5-coder/transformers/1.5b-instruct` — Qwen2.5-Coder-1.5B-Instruct,
# genuinely Apache-2.0 (re-verified directly against the Kaggle Models API; the
# sibling 3B size carries a non-commercial `qwen-research` license and was
# rejected during plan validation). Loaded locally in-kernel via `transformers`
# from `/kaggle/input/models/qwen-lm/qwen2.5-coder/transformers/1.5b-instruct/<version>`
# (note the extra `models/<owner>/` prefix Kaggle adds to the mount path — it
# is not shown on the model card). `enable_gpu: true`, `enable_internet: false`
# — the model is attached, not fetched, so no API key and no Kaggle Secrets
# dependency anywhere in this notebook.
#
# **GPU compute-capability note:** Kaggle's free-tier pool can hand out a
# Tesla P100 (`sm_60`, Pascal). The currently-installed PyTorch build on
# Kaggle's GPU image has dropped compiled kernels for `sm_60` entirely
# (`CUDA error: no kernel image is available for execution on the device`,
# regardless of dtype/attention implementation) — a PyTorch-build-vs-hardware
# incompatibility, not a model-specific one. The guard below detects this and
# falls back to **CPU** (float32) for this small 1.5B model rather than
# letting the run crash; on a T4/other `sm_70+` GPU it uses fp16+sdpa on GPU
# as originally planned.
#
# **Dispatcher pattern:** `ON_KAGGLE = os.path.exists("/kaggle/input")`. The
# real model only ever runs on Kaggle. Off-Kaggle (this dev machine has no
# GPU/torch/transformers), a clearly-labeled rule-based templater stands in
# *only* to validate the end-to-end harness (parsing -> SQLite materialization
# -> generation -> execution -> self-repair -> scoring). On Kaggle, any
# failure of the real model raises loudly — it never silently falls back to
# the heuristic, so a Kaggle reader never mistakes a proxy result for the
# real one.

# %%
MODEL_REF = "qwen-lm/qwen2.5-coder/transformers/1.5b-instruct"
MODEL_VARIATION_GLOB = "1.5b-instruct"


def find_model_path():
    """Locate the mounted Kaggle Model directory (handles the extra
    `models/<owner>/` mount-path prefix)."""
    import glob

    candidates = []
    # Full real layout: /kaggle/input/models/<owner>/<model-slug>/<framework>/<variation>/<version>/
    candidates += glob.glob(f"/kaggle/input/models/**/{MODEL_VARIATION_GLOB}/*", recursive=True)
    # Older/alternate layouts seen on Kaggle, kept as fallbacks.
    candidates += glob.glob(f"/kaggle/input/models/*/{MODEL_VARIATION_GLOB}/*/*")
    candidates += glob.glob(f"/kaggle/input/*{MODEL_VARIATION_GLOB}*/*/*")
    candidates = [c for c in candidates if os.path.isdir(c)]
    if not candidates:
        diag = "N/A"
        if os.path.exists("/kaggle/input"):
            diag_lines = []
            for root, dirs, files in os.walk("/kaggle/input/models"):
                diag_lines.append(f"{root}: dirs={dirs} files={files[:3]}")
            diag = "\n".join(diag_lines) if diag_lines else os.listdir("/kaggle/input")
        raise RuntimeError(
            "Could not locate the mounted Qwen2.5-Coder-1.5B-Instruct model under "
            "/kaggle/input. Checked the 'models/<owner>/<model>/<variation>/' recursive "
            "pattern and direct-slug fallback patterns. Directory listing for diagnostics:\n"
            f"{diag}"
        )
    return sorted(candidates)[-1]


def check_gpu_compute_capability():
    """Decide GPU vs CPU execution for the model.

    Originally we assumed Qwen2.5-Coder-1.5B-Instruct in float16+sdpa would
    just run slower-but-correctly on a Tesla P100 (sm_60), per the general
    "fp16+sdpa doesn't need bf16/flash-attn-2" guidance. In practice, the
    Kaggle GPU Docker image's *installed PyTorch build* has dropped compiled
    kernels for sm_60 entirely (observed warning: "Minimum and Maximum cuda
    capability supported by this version of PyTorch is (7.0) - (12.0)"), so
    any P100 assignment hard-fails at generation time with
    `CUDA error: no kernel image is available for execution on the device`
    -- regardless of model dtype/attention implementation. This is a
    PyTorch-build-vs-hardware incompatibility, not a model-specific one, so
    we route around it by falling back to CPU for this small 1.5B model
    (still fits comfortably in CPU RAM and ~30 short generations finish
    within Kaggle's runtime budget) rather than letting the run crash.
    """
    import torch

    if not torch.cuda.is_available():
        print("WARNING: no CUDA device visible; will run on CPU.")
        return False
    major, minor = torch.cuda.get_device_capability()
    name = torch.cuda.get_device_name(0)
    print(f"GPU: {name} (compute capability sm_{major}{minor})")
    if major < 7:
        print(
            f"WARNING: compute capability sm_{major}{minor} (<7.0, likely a Tesla "
            "P100). This Kaggle image's PyTorch build has no compiled kernels for "
            "sm_60 (confirmed via the 'CUDA error: no kernel image is available' "
            "failure on a prior run of this exact model/dtype/attn combo), so GPU "
            "generation would hard-fail here. Falling back to CPU for this small "
            "1.5B model to keep the run correct rather than fast."
        )
        return False
    return True


class RealQwenAgent:
    """Loads Qwen2.5-Coder-1.5B-Instruct from the mounted Kaggle Model and
    generates SQL via chat-template prompting. Only ever instantiated when
    ON_KAGGLE is True."""

    def __init__(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        use_gpu = check_gpu_compute_capability()
        model_path = find_model_path()
        print(f"Loading model from: {model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        if use_gpu:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=torch.float16,
                device_map="auto",
                attn_implementation="sdpa",
            )
        else:
            # CPU fallback (sm_60 / no-CUDA path): float32 on CPU, no
            # device_map="auto" (that's for multi-GPU sharding).
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=torch.float32,
                attn_implementation="sdpa",
            )
            self.model.to("cpu")
        self.model.eval()
        self.torch = torch

    def generate(self, messages, max_new_tokens=MAX_NEW_TOKENS):
        encoded = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors=None,
            return_dict=True,
        )
        encoded = {k: self.torch.tensor([v]).to(self.model.device) for k, v in encoded.items()}
        with self.torch.no_grad():
            out = self.model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        new_tokens = out[0][encoded["input_ids"].shape[1]:]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        return text


class HeuristicAgent:
    """PROXY ONLY — engages off-Kaggle to validate the harness end-to-end
    when no GPU/transformers is available. NOT a text-to-SQL model: it is a
    tiny rule-based templater that recognizes simple WikiSQL question
    patterns ('what is X', 'how many X', 'count of X where...') and emits a
    plausible-looking SQL guess, including deliberately imperfect guesses so
    the self-repair path has something real to repair. Results from this
    agent are clearly labeled as PROXY everywhere they are reported and are
    never presented as the real model's performance."""

    def __init__(self):
        print(
            "HeuristicAgent ACTIVE (proxy only) — this dev machine has no GPU/"
            "torch/transformers. This is NOT the real model; it only exists to "
            "validate the harness end-to-end before the Kaggle run."
        )

    def generate(self, messages, max_new_tokens=MAX_NEW_TOKENS):
        # Pull the schema + question back out of the prompt to build a naive guess.
        user_msg = messages[-1]["content"]
        q_match = re.search(r"Question:\s*(.+)", user_msg)
        question = q_match.group(1).strip() if q_match else ""
        # each schema entry looks like: "col_0" (orig: "Player") — capture
        # the (safe_id, original_name) pairs explicitly rather than a naive
        # comma-split, which would otherwise break on names containing commas.
        col_pairs = re.findall(r'"(col_\d+)"\s*\(orig:\s*"([^"]*)"\)', user_msg)
        safe_ids = [p[0] for p in col_pairs]
        orig_names = [p[1] for p in col_pairs]

        is_repair = any(m["role"] == "assistant" for m in messages)

        ql = question.lower()
        agg = ""
        if "how many" in ql or "count" in ql:
            agg = "COUNT"
        elif "total" in ql or "sum of" in ql:
            agg = "SUM"
        elif "average" in ql:
            agg = "AVG"
        elif "highest" in ql or "max" in ql or "most" in ql:
            agg = "MAX"
        elif "lowest" in ql or "min" in ql:
            agg = "MIN"

        # naive column guess: pick the column whose original name shares the
        # most tokens with the question (deliberately weak -> creates repair
        # cases), but always emit the SAFE col_N identifier in the SQL.
        def overlap(name):
            return len(set(name.lower().split()) & set(ql.split()))

        if safe_ids:
            best_i = max(range(len(orig_names)), key=lambda i: overlap(orig_names[i]))
            target_col = safe_ids[best_i]
        else:
            target_col = "col_0"
        select_expr = f'{agg}("{target_col}")' if agg else f'"{target_col}"'

        where_clause = ""
        wmatch = re.search(r"\b(?:is|was|where|=)\s+([A-Za-z0-9 .\-]+)$", question.strip())
        if safe_ids and not agg:
            cond_col = safe_ids[-1]
            cond_val = wmatch.group(1).strip() if wmatch else ""
            if cond_val:
                where_clause = f' WHERE "{cond_col}" = \'{cond_val}\''

        sql = f"SELECT {select_expr} FROM t{where_clause}"
        if is_repair:
            # on "repair", drop the (often-wrong) WHERE clause entirely as a
            # crude fix attempt
            sql = f"SELECT {select_expr} FROM t"
        return sql


def make_agent():
    if ON_KAGGLE:
        return RealQwenAgent()
    return HeuristicAgent()


AGENT_SOURCE = "RealQwenAgent (Qwen2.5-Coder-1.5B-Instruct)" if ON_KAGGLE else "HeuristicAgent (PROXY, dev-machine only)"
print(f"Agent backend selected: {AGENT_SOURCE}")

# %% [markdown]
# ## 2. Data Loading & Sanity Checks

# %%
def _resolve_data_path():
    if not ON_KAGGLE:
        return "test.csv"
    preferred = "/kaggle/input/dataset-for-developing-natural-language-interfac/test.csv"
    if os.path.exists(preferred):
        return preferred
    # Defensive fallback: the mounted input-folder name can occasionally
    # differ from the dataset URL slug (e.g. truncation/renaming on
    # Kaggle's side). Glob for any "test.csv" under /kaggle/input instead
    # of hard-failing on the assumed path.
    import glob

    candidates = glob.glob("/kaggle/input/**/test.csv", recursive=True)
    if candidates:
        print(f"WARNING: dataset not found at expected path; using discovered path: {candidates[0]}")
        return candidates[0]
    print("ERROR: could not locate test.csv under /kaggle/input. Directory listing:")
    for root, dirs, files in os.walk("/kaggle/input"):
        print(root, dirs, files)
    raise FileNotFoundError("test.csv not found under /kaggle/input (see directory listing above)")


DATA_PATH = _resolve_data_path()

df_raw = pd.read_csv(DATA_PATH)
print("Shape:", df_raw.shape)
print("Columns:", df_raw.columns.tolist())
df_raw.head(3)

# %% [markdown]
# The `table` and `sql` columns are **numpy-array reprs**, not JSON (they
# contain `array([...], dtype=object)`), so `json.loads` fails on them. We
# parse them by iteratively stripping the `array(..., dtype=...)` wrapper
# with a regex until none remain, then run `ast.literal_eval` on the
# resulting plain Python literal.

# %%
def parse_pyrepr(s):
    prev = None
    while prev != s:
        prev = s
        s = re.sub(r"array\(\s*(\[.*?\])\s*,\s*dtype=\w+\s*\)", r"\1", s, flags=re.S)
    return ast.literal_eval(s)


# sanity-check the parser on the first 5 rows
for i in range(5):
    t = parse_pyrepr(df_raw.iloc[i]["table"])
    sq = parse_pyrepr(df_raw.iloc[i]["sql"])
    assert "header" in t and "rows" in t
    assert "sel" in sq and "agg" in sq and "conds" in sq
print("Parser validated on 5 rows: header/rows/sel/agg/conds all present.")

# %% [markdown]
# ## 3. Method
#
# For each sampled row we:
# 1. **Materialize** the row's own table as a real in-memory SQLite table.
#    Column names in WikiSQL contain spaces/`.`/`/`, which break naive SQL,
#    so we use safe positional identifiers (`col_0`, `col_1`, ...) for the
#    actual `CREATE TABLE`/query execution, while showing the model the
#    *original* human-readable names mapped to those safe identifiers in the
#    prompt (so it can still reason about meaning, but always emits SQL the
#    database can run).
# 2. **Build the gold answer** by executing the *structured* `sel/agg/conds`
#    form (not the `human_readable` string, which is unquoted and ambiguous)
#    against that same table — this is the trustworthy ground truth.
# 3. **Prompt** the model with the schema (safe column name -> original name
#    mapping + types + 2 sample rows) and the question; ask for ONE SQLite
#    query only.
# 4. **Execute** the predicted SQL (the tool call). If it errors or returns
#    an empty result, trigger **exactly one self-repair retry**: feed the
#    exact SQLite error text (or "query returned no rows") back to the model
#    and ask for a corrected query. No further retries.
# 5. **Score** execution accuracy: predicted result-set (as a set of tuples)
#    equals gold result-set.

# %%
AGG_MAP = {0: "", 1: "MAX", 2: "MIN", 3: "COUNT", 4: "SUM", 5: "AVG"}
OP_MAP = {0: "=", 1: ">", 2: "<"}


def safe_col(i):
    return f"col_{i}"


def build_sqlite_table(table):
    """Create the in-memory SQLite table with correct column *affinity*.

    WikiSQL ships a per-column `types` list (e.g. 'real' vs 'text') alongside
    `header`/`rows`. If every column is created as TEXT, SQLite's MAX/MIN
    (and `>`/`<` in WHERE) do lexicographic string comparison on numeric
    columns, which is silently wrong (e.g. '95' > '190' as strings). We sniff
    `table["types"]` and create numeric-looking columns with REAL affinity
    instead, so MAX/MIN/SUM/AVG and numeric WHERE comparisons are correct.
    This is the table schema itself, so it applies identically to gold SQL
    execution AND predicted (model) SQL execution against the same table —
    no special-casing for gold only.
    """
    headers = list(table["header"])
    rows = list(table["rows"])
    col_types = list(table.get("types", ["text"] * len(headers)))
    conn = sqlite3.connect(":memory:")
    cols_def = ", ".join(
        f'"{safe_col(i)}" {"REAL" if col_types[i] == "real" else "TEXT"}'
        for i in range(len(headers))
    )
    conn.execute(f"CREATE TABLE t ({cols_def})")
    placeholders = ", ".join("?" for _ in headers)
    for r in rows:
        vals = []
        for i, x in enumerate(r):
            if col_types[i] == "real":
                try:
                    vals.append(float(str(x).replace(",", "")))
                except ValueError:
                    vals.append(str(x))
            else:
                vals.append(str(x))
        conn.execute(f"INSERT INTO t VALUES ({placeholders})", vals)
    conn.commit()
    return conn, headers


def build_gold_sql_and_result(conn, sql_struct):
    sel = sql_struct["sel"]
    agg = AGG_MAP[sql_struct["agg"]]
    select_expr = f'{agg}("{safe_col(sel)}")' if agg else f'"{safe_col(sel)}"'
    conds = sql_struct["conds"]
    where_parts, params = [], []
    for ci, oi, cond in zip(conds["column_index"], conds["operator_index"], conds["condition"]):
        where_parts.append(f'"{safe_col(int(ci))}" {OP_MAP[int(oi)]} ?')
        params.append(str(cond))
    where_clause = " AND ".join(where_parts)
    gold_sql = f"SELECT {select_expr} FROM t" + (f" WHERE {where_clause}" if where_clause else "")
    result = conn.execute(gold_sql, params).fetchall()
    return gold_sql, result


def schema_prompt_block(headers, conn):
    sample_rows = conn.execute("SELECT * FROM t LIMIT 2").fetchall()
    col_lines = ", ".join(f'"{safe_col(i)}" (orig: "{h}")' for i, h in enumerate(headers))
    sample_lines = "\n".join(str(r) for r in sample_rows)
    return f"Columns: {col_lines}\nSample rows:\n{sample_lines}"


def extract_sql(text):
    """Strip code fences/explanations; keep up to the first ';' or first line."""
    text = re.sub(r"```sql", "", text, flags=re.I)
    text = text.replace("```", "").strip()
    # take first statement up to ';' if present
    if ";" in text:
        text = text.split(";")[0]
    # if model rambled, keep from the first SELECT
    m = re.search(r"(SELECT.+)", text, flags=re.I | re.S)
    if m:
        text = m.group(1)
    return text.strip().strip(";").strip()


def run_query(conn, sql):
    try:
        cur = conn.execute(sql)
        rows = cur.fetchall()
        return True, rows, None
    except Exception as e:
        return False, None, str(e)


def normalize_result(rows):
    if rows is None:
        return None
    norm = set()
    for r in rows:
        norm.add(tuple(str(x).strip().lower() for x in r))
    return norm


def is_empty(rows):
    """True only for a genuinely zero-row result. A single all-None row
    (e.g. `[(None,)]` from an aggregate over zero matching WHERE rows) is a
    well-defined, valid SQL result — NOT "empty" — so it must be compared via
    `normalize_result` like any other result instead of being flagged as a
    failure / self-repair trigger. (Previously this also flagged the
    all-None case as empty, which meant a model emitting the exact gold SQL
    on a zero-match aggregate was always scored wrong and spuriously
    triggered a repair.)"""
    if rows is None:
        return True
    return len(rows) == 0

# %% [markdown]
# ## 4. EDA
#
# We fix a seed and sample ~30 rows, skipping any row whose **gold** SQL
# fails to execute against its own table (so the gold answer is always
# well-defined). We look at the distribution of aggregation type and the
# number of WHERE conditions per query in the full test set first, to
# confirm our sample is representative of typical WikiSQL query shapes.

# %%
def parse_row(row):
    table = parse_pyrepr(row["table"])
    sql_struct = parse_pyrepr(row["sql"])
    return table, sql_struct


agg_counts, ncond_counts = {}, {}
eda_n = 400
for i in range(min(eda_n, len(df_raw))):
    try:
        _, sql_struct = parse_row(df_raw.iloc[i])
        agg_counts[sql_struct["agg"]] = agg_counts.get(sql_struct["agg"], 0) + 1
        n_conds = len(sql_struct["conds"]["column_index"])
        ncond_counts[n_conds] = ncond_counts.get(n_conds, 0) + 1
    except Exception:
        continue

agg_names = {0: "none", 1: "MAX", 2: "MIN", 3: "COUNT", 4: "SUM", 5: "AVG"}
print(f"Aggregation-type distribution (first {eda_n} rows):")
for k in sorted(agg_counts):
    print(f"  {agg_names[k]:6s}: {agg_counts[k]:4d}  ({100*agg_counts[k]/eda_n:.1f}%)")

print("\n# WHERE conditions distribution:")
for k in sorted(ncond_counts):
    print(f"  {k} cond(s): {ncond_counts[k]:4d}  ({100*ncond_counts[k]/eda_n:.1f}%)")

# %% [markdown]
# Most queries are simple `SELECT col WHERE col = value` with no aggregation
# and a single WHERE condition — well within reach of a 1.5B code-tuned
# model. A worked example (row 0, used above for parser validation):

# %%
example_table, example_sql = parse_row(df_raw.iloc[0])
example_conn, example_headers = build_sqlite_table(example_table)
example_gold_sql, example_gold_result = build_gold_sql_and_result(example_conn, example_sql)
print("Question  :", df_raw.iloc[0]["question"])
print("Headers   :", example_headers)
print("Gold SQL  :", example_gold_sql)
print("Gold result:", example_gold_result)

# %% [markdown]
# **Sanity check — numeric column affinity.** Row 2164 ("Name the most # of
# seats won") is a regression check for a real bug we hit and fixed: if every
# SQLite column were created as `TEXT`, `MAX("col_2")` would do *lexicographic*
# string comparison and silently return `'95'` instead of the true numeric
# max. By sniffing WikiSQL's per-column `types` field and creating
# numeric-looking columns with `REAL` affinity in `build_sqlite_table`, MAX
# correctly returns the true numeric maximum, `190`.

# %%
sanity_row = df_raw.iloc[2164]
sanity_table, sanity_sql = parse_row(sanity_row)
sanity_conn, sanity_headers = build_sqlite_table(sanity_table)
sanity_gold_sql, sanity_gold_result = build_gold_sql_and_result(sanity_conn, sanity_sql)
print("Question   :", sanity_row["question"])
print("Gold SQL   :", sanity_gold_sql)
print("Gold result:", sanity_gold_result)
assert sanity_gold_result == [(190.0,)], (
    f"Expected numeric MAX = 190.0, got {sanity_gold_result} "
    "(check column-type affinity in build_sqlite_table)."
)
print("PASS: MAX is numeric (190.0), not the lexicographic string bug ('95').")
sanity_conn.close()

# %% [markdown]
# ## 5. Build the fixed evaluation sample
#
# Sample ~30 rows with a fixed seed; skip any row whose gold SQL fails to
# execute on its own table (so a well-defined gold answer always exists).

# %%
rng = random.Random(SEED)
candidate_idx = list(range(len(df_raw)))
rng.shuffle(candidate_idx)

sample = []
for idx in candidate_idx:
    if len(sample) >= N_SAMPLE:
        break
    row = df_raw.iloc[idx]
    try:
        table, sql_struct = parse_row(row)
        conn, headers = build_sqlite_table(table)
        gold_sql, gold_result = build_gold_sql_and_result(conn, sql_struct)
    except Exception:
        continue
    if gold_result is None:
        continue
    sample.append(
        {
            "idx": idx,
            "question": row["question"],
            "table": table,
            "headers": headers,
            "sql_struct": sql_struct,
            "human_readable": sql_struct.get("human_readable") or "",
            "gold_sql": gold_sql,
            "gold_result": normalize_result(gold_result),
        }
    )

print(f"Built fixed evaluation sample: {len(sample)} rows (target {N_SAMPLE}).")

# %% [markdown]
# ## 6. Run the agent: single-shot vs. one self-repair retry
#
# For every sampled row we run **two arms** on the *same* generated SQL
# chain: the single-shot prediction, and — only if that prediction errors or
# returns an empty result — exactly one self-repair retry that feeds the
# SQLite error (or "no rows") back to the model. This is the one comparison
# axis for this project (kept lean per project standards).

# %%
SYSTEM_PROMPT = (
    "You are a precise text-to-SQL assistant. You are given a SQLite table "
    "schema and a question. The table is ALWAYS named \"t\" — never invent a "
    "different table name (not \"players\", \"table_name\", or anything else). "
    "Respond with ONLY a single valid SQLite SELECT query that answers the "
    "question. Use exactly the column names given (e.g. \"col_0\"), "
    "double-quoted. Do not include explanations, markdown, or multiple "
    "statements."
)


def build_initial_messages(headers, conn, question):
    schema_block = schema_prompt_block(headers, conn)
    user_msg = (
        f"Table name: t\n{schema_block}\nQuestion: {question}\n"
        "Return only the SQL query, selecting FROM t."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]


def build_repair_messages(messages, predicted_sql, error_text):
    repaired = list(messages)
    repaired.append({"role": "assistant", "content": predicted_sql})
    hint = ""
    if re.search(r"no such table", error_text, flags=re.I):
        hint = ' The table is named "t" — query FROM t, not any other name.'
    repaired.append(
        {
            "role": "user",
            "content": (
                f"That query failed or returned nothing. Error/result: {error_text}."
                f"{hint} Please return ONE corrected SQLite query only, no explanation."
            ),
        }
    )
    return repaired


def evaluate_row(agent, item):
    conn, headers = build_sqlite_table(item["table"])
    messages = build_initial_messages(headers, conn, item["question"])

    raw_1 = agent.generate(messages)
    sql_1 = extract_sql(raw_1)
    ok_1, rows_1, err_1 = run_query(conn, sql_1)
    empty_1 = is_empty(rows_1) if ok_1 else True
    correct_1 = ok_1 and not empty_1 and normalize_result(rows_1) == item["gold_result"]

    needs_repair = (not ok_1) or empty_1
    sql_2, correct_2, ok_2, repaired = sql_1, correct_1, ok_1, False

    if needs_repair:
        repaired = True
        err_text = err_1 if not ok_1 else "query returned no rows"
        repair_messages = build_repair_messages(messages, sql_1, err_text)
        raw_2 = agent.generate(repair_messages)
        sql_2 = extract_sql(raw_2)
        ok_2, rows_2, err_2 = run_query(conn, sql_2)
        empty_2 = is_empty(rows_2) if ok_2 else True
        correct_2 = ok_2 and not empty_2 and normalize_result(rows_2) == item["gold_result"]
    else:
        correct_2 = correct_1

    conn.close()
    return {
        "question": item["question"],
        "gold_sql": item["gold_sql"],
        "sql_single_shot": sql_1,
        "valid_single_shot": ok_1,
        "correct_single_shot": correct_1,
        "needs_repair": needs_repair,
        "sql_after_repair": sql_2 if needs_repair else sql_1,
        "valid_after_repair": ok_2,
        "correct_after_repair": correct_2,
        "repaired": repaired,
    }


# %%
t0 = time.time()
agent = make_agent()
results = [evaluate_row(agent, item) for item in sample]
elapsed = time.time() - t0
print(f"Evaluated {len(results)} questions in {elapsed:.1f}s using {AGENT_SOURCE}.")

results_df = pd.DataFrame(results)
results_df.head(5)

# %% [markdown]
# ## 7. Evaluation
#
# Primary metric: **execution accuracy** = fraction of questions where the
# predicted SQL's result set (as a set of row-tuples) equals the gold SQL's
# result set on the same table. Secondary: **valid-SQL rate** (predicted SQL
# parses + runs without a SQLite error). Both reported for the single-shot
# arm and the after-repair arm on the identical fixed sample.

# %%
n = len(results_df)
exec_acc_single = results_df["correct_single_shot"].mean()
exec_acc_repair = results_df["correct_after_repair"].mean()
valid_rate_single = results_df["valid_single_shot"].mean()
valid_rate_repair = results_df["valid_after_repair"].mean()
repair_trigger_rate = results_df["needs_repair"].mean()

repaired_rows = results_df[results_df["needs_repair"]]
repair_success_rate = (
    repaired_rows["correct_after_repair"].mean() if len(repaired_rows) else float("nan")
)

print(f"RESULTS PRODUCED BY: {AGENT_SOURCE}")
print(f"N = {n}")
print(f"Execution accuracy  — single-shot : {exec_acc_single:.3f}")
print(f"Execution accuracy  — after repair: {exec_acc_repair:.3f}  (delta {exec_acc_repair - exec_acc_single:+.3f})")
print(f"Valid-SQL rate      — single-shot : {valid_rate_single:.3f}")
print(f"Valid-SQL rate      — after repair: {valid_rate_repair:.3f}")
print(f"Repair-trigger rate (needed a retry): {repair_trigger_rate:.3f}  ({int(results_df['needs_repair'].sum())}/{n} rows)")
print(f"Repair-success rate (of those retried, now correct): {repair_success_rate:.3f}")

# %% [markdown]
# ### Per-question results table

# %%
display_cols = [
    "question",
    "correct_single_shot",
    "needs_repair",
    "correct_after_repair",
]
results_df[display_cols]

# %% [markdown]
# ## 8. Results & Actionable Insights
#
# We build a small error taxonomy over rows that were still wrong after the
# repair attempt (or never needed one but were wrong from the start), to see
# *which* failure mode dominates: wrong column selected, wrong/missing
# aggregation, or a raw SQL syntax/execution error.

# %%
def classify_failure(row):
    if row["correct_after_repair"]:
        return "correct"
    if not row["valid_after_repair"]:
        return "sql_error"
    gold_agg = re.match(r"^\s*(MAX|MIN|COUNT|SUM|AVG)\s*\(", row["gold_sql"], flags=re.I)
    pred_agg = re.match(r"^\s*SELECT\s+(MAX|MIN|COUNT|SUM|AVG)\s*\(", row["sql_after_repair"], flags=re.I)
    if bool(gold_agg) != bool(pred_agg):
        return "wrong_aggregation"
    return "wrong_column_or_value"


results_df["failure_mode"] = results_df.apply(classify_failure, axis=1)
taxonomy = results_df["failure_mode"].value_counts()
print(f"RESULTS PRODUCED BY: {AGENT_SOURCE}")
print("Error taxonomy (final state, after repair where applicable):")
for mode, cnt in taxonomy.items():
    print(f"  {mode:24s}: {cnt:3d}  ({100*cnt/n:.1f}%)")

# %% [markdown]
# **So what — is the self-repair retry worth it?**
#
# - The delta between single-shot and after-repair execution accuracy
#   (`exec_acc_repair - exec_acc_single` above) tells us the marginal lift
#   from one extra model call triggered only on a failing/empty result —
#   i.e. it is a *cheap* retry policy (only ~`repair_trigger_rate` of
#   questions pay the extra-latency cost at all).
# - The error taxonomy tells us *where to invest next* if the team wanted to
#   push accuracy further: a `sql_error`-dominated tail means better prompt
#   constraints/grammar-constrained decoding would help; a
#   `wrong_column_or_value`-dominated tail means the model is parsing intent
#   correctly but guessing the wrong cell/column — a candidate for retrieval-
#   augmented column hints or fuzzy WHERE-value matching at execution time
#   rather than more retries.
# - **Recommendation:** if `repair_success_rate` clears roughly 30-40% of
#   triggered repairs, the 1-retry policy is worth keeping in production for
#   the latency it costs (it only fires on already-failing cases, so it
#   never slows down the happy path). If it is much lower, the team is
#   better off spending the budget on a stronger initial prompt/schema
#   description than on repair retries.

# %% [markdown]
# ## 9. Conclusion & Next Steps
#
# **Summary.** A small (1.5B parameter), open, code-tuned LLM can act as a
# grounded text-to-SQL agent over single-table WikiSQL questions when given
# the real schema and a couple of sample rows, and a single self-repair
# retry — triggered only on a SQLite execution error or an empty result —
# is a cheap, targeted way to recover some of the misses without an
# unbounded agent loop.
#
# **Limitations.**
# - Single-table only; WikiSQL queries are simple `SELECT`/aggregate/WHERE
#   forms — this does not test joins, subqueries, or multi-step reasoning.
# - The gold answer depends on exact-string WHERE matching; the model can be
#   semantically right but textually off (casing, punctuation) and still be
#   scored wrong. We normalize case/whitespace before comparing result sets
#   to reduce (not eliminate) this.
# - N=30 is a small, fixed, fast eval sample (per the project's lean-scope
#   budget) — a larger N would tighten the confidence interval on the
#   reported accuracy numbers.
#
# **Next steps.** Add fuzzy/normalized WHERE-value matching at execution
# time; try a slightly larger code model (the project's documented upgrade
# path is `qwen2.5-coder-7b-instruct-gptq-int8`, also confirmed Apache-2.0)
# if the error taxonomy shows the 1.5B model is leaving easy wins on the
# table; extend the harness to multi-table joins for a harder benchmark.

# %% [markdown]
# ## 10. References
# - Dataset: [thedevastator/dataset-for-developing-natural-language-interfac](https://www.kaggle.com/datasets/thedevastator/dataset-for-developing-natural-language-interfac) (WikiSQL mirror)
# - WikiSQL: Zhong, Xiong, Socher (2017), *Seq2SQL: Generating Structured Queries from Natural Language using Reinforcement Learning*
# - Model: [Qwen2.5-Coder-1.5B-Instruct](https://www.kaggle.com/models/qwen-lm/qwen2.5-coder/Transformers/1.5b-instruct) (Apache 2.0)
# - [Hugging Face `transformers` documentation](https://huggingface.co/docs/transformers)
# - [Python `sqlite3` documentation](https://docs.python.org/3/library/sqlite3.html)
