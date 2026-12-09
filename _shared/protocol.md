# Protocol - binding invariants for every number

Moved verbatim from AGENTS.md §5 on 2026-12-09. The full specification is [docs/controlled_rerun_protocol.md](../docs/controlled_rerun_protocol.md); this page is the binding summary.

## 5. Experimental Protocol (Binding Invariants)

All numbers follow [`docs/controlled_rerun_protocol.md`](../docs/controlled_rerun_protocol.md) and are produced by the v2 harness (`srp26/bench/`):

1. **Lookback / horizons**: $L = 336$; $H \in \{96, 192, 336, 720\}$; stride-1 test windows (foundation models: stride-$H$ windows, with trained models re-scored on the same windows).
2. **Datasets and splits**: ETTh1/ETTh2/ETTm1/ETTm2 use the 12/4/4-month chronological split; Weather, Traffic, Electricity, Solar use 70/10/20. Dataset checksums are verified.
3. **Lookback prefix**: validation and test slices include the preceding $L$ steps.
4. **Normalization**: `StandardScaler` fitted on the training split only; RevIN for all trained models except PatchTST. Metrics are computed in scaled space.
5. **Training**: Adam, cosine schedule, FP32, MSE loss, batch 32, ≤30 epochs, early stopping on validation MSE (patience 5). PatchTST uses its published recipe.
6. **Learning-rate selection**: per (dataset, horizon, model) on validation MSE with seed 2024; the grid is extended when the best value sits on an edge. Selected values live in `configs/v2/selected_lr.json`.
7. **Seeds**: report mean ± std over `[2024, 2025, 2026]`.
8. **Statistics**: claimed pairwise winners need Diebold–Mariano tests on the stored per-window errors. Wilcoxon tests across cells are descriptive only (horizons of one dataset are not independent).
9. **Zero tolerance on numbers**: every number in the paper comes from `results/v2/` via `paper/v3_learnings/make_tables.py` → `tables/numbers.tex` and `tables/*.tex`. **Never type numbers into the `.tex` by hand.** Do not mix in numbers copied from other papers at other lookbacks; all comparisons are run in the same harness.
