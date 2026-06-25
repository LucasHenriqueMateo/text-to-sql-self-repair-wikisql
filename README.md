# Text-to-SQL Agent with Self-Repair (WikiSQL, Execution-Accuracy Eval)

> **A small open-weight code model (Qwen2.5-Coder-1.5B-Instruct) turns plain-English questions into real, executed SQL with 33.3% execution accuracy on a held-out WikiSQL sample — but a single self-repair retry, while it fixes most SQL syntax errors, adds zero net accuracy here because the dominant failure mode is the model picking the wrong column or filter value, not a query that fails to run.**

## Overview
Text-to-SQL is the agent pattern behind every "chat with your data" product: an LLM reads a question and a table schema, writes SQL, and a real database executes it. This project builds that loop end-to-end — natural-language question in, SQL out, SQL executed against a real in-memory SQLite table, result compared to the gold answer by **execution accuracy** (does the result set match), not brittle string matching on the SQL text itself. It also wires in one concrete agentic behavior: if the generated SQL errors or returns nothing, the agent gets exactly one self-repair retry, fed the real SQLite error text, to see whether a second chance measurably helps.

## Dataset
- **Source:** [thedevastator/dataset-for-developing-natural-language-interfac](https://www.kaggle.com/datasets/thedevastator/dataset-for-developing-natural-language-interfac) on Kaggle (a mirror of the WikiSQL benchmark)
- **What it contains:** 15,878 rows (`test.csv`), each with a natural-language `question`, a single-table `table` schema + data (numpy-repr encoded), and a `sql` field giving the gold query in both human-readable and structured `sel`/`agg`/`conds` form — enough to materialize a real per-question SQLite database and compute a trustworthy gold answer by execution.
- **License:** WikiSQL is the public Salesforce text-to-SQL benchmark (BSD-3-Clause upstream); this Kaggle mirror is openly downloadable.

## Approach
1. **Parse** the numpy-repr `table`/`sql` fields (regex-strip `array(...)` wrappers + `ast.literal_eval`) into clean Python structures.
2. **Materialize** each question's table as a real in-memory SQLite table, typing columns `REAL` or `TEXT` based on WikiSQL's own `types` metadata (so `MAX`/`MIN`/`SUM`/numeric comparisons get correct numeric, not lexicographic, semantics) and using safe positional column identifiers (`col_N`) to dodge WikiSQL's spaces/`.`/`/` in real column names.
3. **Gold answers** are computed by executing the structured `sel`/`agg`/`conds` form of the query (not the ambiguous human-readable string) against that same table.
4. **Agent**: `Qwen2.5-Coder-1.5B-Instruct`, loaded locally in-kernel via `transformers` from a Kaggle Model attachment (no API key, no internet dependency). The prompt gives the model the schema, sample rows, and explicitly states the SQLite table is always named `t` (a confabulation bug found and fixed during development — see below).
5. **Tool execution**: the generated SQL is run against the table; if it errors or returns an empty result, the agent gets **one self-repair retry**, with the exact SQLite error (or "no rows" message) fed back as a follow-up turn.
6. **Evaluation**: execution accuracy and valid-SQL rate are reported for both the single-shot and after-repair arms on the same fixed 30-row sample (seed 42), plus an error taxonomy of the final failure modes.
7. **Hardware note**: Kaggle's free-tier P100 GPU (`sm_60`) has no compiled PyTorch kernels for this CUDA capability on the current image, so the agent detects this and falls back to CPU generation for this 1.5B model — correct results, just slower (~9 min for 30 questions with retries).

### Bug found and fixed mid-project
An early run scored 0.000 execution accuracy across the board. Root cause: the prompt never told the model the actual SQLite table name (`t`), so the model confabulated plausible-sounding table names (`players`, `table_name`, `city`, ...) on every single query, which always failed with `no such table`. The fix: the system prompt now states the table is always named `t`, the user message prepends `Table name: t`, and the repair message adds a targeted hint when the SQLite error is specifically `no such table`. This single fix took single-shot execution accuracy from 0.000 to 0.333.

## Results
- **Execution accuracy — single-shot:** 0.333 (10/30)
- **Execution accuracy — after one self-repair retry:** 0.333 (10/30) — **delta: +0.000**
- **Valid-SQL rate (single-shot and after repair):** 0.967 (29/30) — the model almost always writes syntactically valid SQL
- **Repair-trigger rate:** 0.300 (9/30 rows needed a retry)
- **Repair-success rate (of retried rows, now correct):** 0.000
- **Final error taxonomy:** `wrong_column_or_value` 60.0% (18/30), `correct` 33.3% (10/30), `sql_error` 3.3% (1/30), `wrong_aggregation` 3.3% (1/30)
- **Actionable insight:** the self-repair retry is not worth its extra latency *in this configuration*. The agent's dominant failure mode is not "broken SQL" (valid-SQL rate is already 96.7% single-shot) — it's picking the **wrong column or the wrong filter value** inside an otherwise-runnable query. A self-repair loop that only re-prompts on SQL errors/empty results cannot catch or fix that class of mistake, because the query runs fine and returns a (wrong) non-empty answer. A more useful next step than a generic "retry on error" loop would be a repair trigger conditioned on low model confidence or a verification step that cross-checks the selected column/value against the question, not just whether the SQL executed.

## Tech stack
Python, `transformers`, PyTorch, `sqlite3` (the execution "tool"), `pandas`, `numpy`. LLM: Qwen2.5-Coder-1.5B-Instruct, loaded from Kaggle Models (Apache 2.0), run locally in-kernel — no external API, no Kaggle Secrets.

## Reproduce it
1. Open the notebook on Kaggle: **[Kaggle notebook](https://www.kaggle.com/code/lucashmateo/text-to-sql-agent-with-self-repair)**.
2. The model (`qwen-lm/qwen2.5-coder/transformers/1.5b-instruct`) is already attached via `model_sources` — just run all cells. GPU is enabled (the notebook detects and works around the P100/`sm_60` kernel-compatibility gap automatically by falling back to CPU); no API key or Secrets needed.
3. Or run locally: install `transformers`, `torch`, `pandas`, `numpy`, download the WikiSQL test.csv from the Kaggle dataset link above, and execute `solution.py` / `notebook.ipynb` (off-Kaggle it automatically uses a clearly-labeled weak heuristic proxy agent instead of the real model, purely to validate the harness).

## Links
- Kaggle notebook: https://www.kaggle.com/code/lucashmateo/text-to-sql-agent-with-self-repair
- GitHub repo: https://github.com/LucasHenriqueMateo/text-to-sql-self-repair-wikisql

---
Lucas Henrique Mateo · 2026
