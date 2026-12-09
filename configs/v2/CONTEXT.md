# configs/v2 - step 01: pre-registered job lists and selected learning rates

One job: hold the grid that every run comes from, and the learning rate chosen per (dataset, horizon, model).

## Inputs
- Reference (every run): `../../_shared/protocol.md` (grid, seeds, LR rule)
- Working: `../../results/v2/bigmama/lrsel/` (validation results that `select-lr` reads)

Do NOT load: the individual `jobs_*.jsonl` files unless the task names one (they are long machine lists).

## Process
1. Write job lists: `uv run python -m srp26.bench.grid jobs` (also `extra-jobs`, `stage2-jobs`; stage-3 lists come from `srp26.bench.finetune --make-jobs`).
2. After the lrsel runs: `uv run python -m srp26.bench.grid select-lr --set bigmama` (add `--extra` for the seven extra models). This writes `selected_lr.json`. Original cells are never changed by a merge.
3. If a best LR sits on a grid edge: `uv run python -m srp26.bench.grid edge-jobs --set bigmama`, run them, select again.

## Outputs
- `jobs_<phase>_<subset>[_<gpu>].jsonl`: one JSON job per line. The suffix `_2070` / `_6000` is the cluster GPU type. `_DO_NOT_SUBMIT` lists are kept as a record only.
- `selected_lr.json`: read by `srp26.bench.run --phase final`.

## Check
`uv run python -m srp26.bench.grid check --set bigmama --phase final` reports no missing cells, and no selected LR is on a grid edge.
