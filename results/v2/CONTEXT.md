# results/v2 - step 03: run outputs and their aggregates

One job: hold every v2 run and the CSVs aggregated from them. The only results the paper may cite.

## Inputs
- Working: run JSONs written by `srp26/bench` (step 02)
- Reference (every run): `../../_shared/protocol.md` (§8 statistics)

Do NOT load: the per-run JSON trees in bulk. Read the aggregate CSVs.

## Layout
- `<set>/` is the machine: `bigmama` (cluster, what the paper reports) or `local` (second machine, used for the reproduction check).
- `<set>/{lrsel,final}/<dataset>/H<h>/<model>/s<seed>.json`: trained models.
- `<set>/foundation/` (stride-H windows), `foundation_s1/` (stride-1), `finetune/`, `dsof/`: stage 2-3 runs.
- `.npy` per-window errors are git-ignored. The 2026-12-06 cluster backup is in `D:/uni/bigmama_backup_20261206/`.

## Process (from the repo root)
1. `uv run python -m srp26.bench.report --set bigmama` writes `runs.csv`, `summary.csv`, `summary.md`
2. `uv run python -m srp26.bench.report --compare local bigmama` writes `compare_local_vs_bigmama.csv`
3. `uv run python -m srp26.bench.report --foundation-compare bigmama` writes `foundation_vs_trained_bigmama.csv`
4. `uv run python -m srp26.bench.report --foundation-s1 bigmama` writes `foundation_s1_runs.csv`; `--dsof bigmama` writes `dsof_runs_agg.csv`
5. `uv run python -m srp26.bench.dm --set bigmama` writes `dm_tests.csv`; add `--foundation` for `dm_tests_foundation.csv`

## Outputs
Generated, never hand-edited: every `*.csv` and `summary.md` above. `FINAL_SUMMARY.md` is a written note from the end of stage 1.

## Check
Cross-machine agreement in `compare_local_vs_bigmama.csv` is within seed spread. Rerunning steps 1-5 reproduces the CSVs unchanged (`git diff --stat results/v2` is empty).
