# paper/v3_learnings - steps 04-05: the findings paper

One job: turn `results/v2` into tables and numbers, and write the paper around them.

## Inputs
- Working (this run): `../../results/v2/bigmama/summary.csv`, `runs.csv`, `foundation_vs_trained_bigmama.csv`, `foundation_s1_runs.csv`, `dsof_runs_agg.csv`, `dm_tests.csv`, `dm_tests_foundation.csv`; `../../results/v2/compare_local_vs_bigmama.csv`
- Reference (every run): `../../_shared/framing.md` (narrative rules, withdrawn claims), `../../_shared/diagnostics.md`, `references.bib`

Do NOT load: `../../_archive/` (the old CycleNet draft), the per-run JSONs.

## Process
1. `PYTHONPATH=. uv run --no-sync python paper/v3_learnings/make_tables.py --v2 results/v2` (from the repo root) writes `tables/numbers.tex` and `tables/*.tex`.
2. Edit `main_learnings.tex`. Every number is a macro from `tables/numbers.tex`, never typed.
3. Build: `latexmk -pdf main_learnings.tex` in this folder.
4. Independent checks (from the repo root): `uv run --no-sync python paper/v3_learnings/check_numbers.py` writes `check.md`; `uv run --no-sync python paper/v3_learnings/check_citations.py` (needs internet) writes `check_citations.md`.

## Outputs
- `tables/*.tex`, `tables/numbers.tex` (generated)
- `main_learnings.pdf`

## Check
`check.md` and `check_citations.md` start with `pass`. `latexmk` finishes with 0 errors and 0 undefined references, and `grep` finds no digits typed into result sentences of the `.tex` that are not macros.
