# srp26/bench - step 02: the v2 harness that produces every reported run

One job: train and evaluate models under the protocol, writing one JSON (plus `.npy` per-window errors) per run.

## Inputs
- Reference (every run): `../../_shared/protocol.md`, `../../_shared/diagnostics.md`
- Working: `../../configs/v2/` (job lists, `selected_lr.json`), `../../data_sets/` (checked against `CHECKSUMS.sha256`; override with env `SRP26_DATA_DIR`)

Do NOT load: `../../_archive/`, `../../fresh_experiments/` except `models.py` when checking `models_extra.py` equivalence.

## Files
| File | Job |
|---|---|
| `env.py` | Repo root, data dir, device |
| `data.py` | Splits, train-only scaler, lookback prefix |
| `models.py`, `models_extra.py` | Trained models (imports `models.cyclenet` from the repo-root `models/` package) |
| `train.py`, `metrics.py` | Training loop; MSE, skill, Parseval band split |
| `run.py` | Entry point (`--phase lrsel|final`, or `--jobs` list; dispatches on `phase`) |
| `grid.py` | Job lists, LR selection, completeness check |
| `foundation.py` | Zero-shot TimesFM, Chronos, TTM; Fourier and trend+Fourier decoupling |
| `finetune.py` | Chronos LoRA and TTM head fine-tuning |
| `dsof.py` | DSOF-SD distillation with the λ=0 control |
| `jobloop.py` | Shard loop; exit code 3 = sticky CUDA error |
| `report.py`, `dm.py` | Step 03 (see `../../results/v2/CONTEXT.md`) |

## Process
1. One run: `uv run python -m srp26.bench.run --set local --phase final --dataset ETTh1 --horizon 96 --model linear --seed 2024`
2. A job list: `uv run python -m srp26.bench.run --set <set> --jobs configs/v2/<list>.jsonl --shard i --n-shards n`
3. TTM fine-tuning uses `envs/ttm/.venv/bin/python` instead of `uv run python`.
4. Cluster: `uv run --no-sync python bigmama/v2_cluster.py {status|exec|fetch}` from the main checkout (needs paramiko). Stopped since 2026-12-06.

## Outputs
- `results/v2/<set>/<phase>/<dataset>/H<horizon>/<model>/s<seed>.json` (+ `.wmse.npy`)

## Check
`uv run pytest` passes (tests in `../../tests/`), and `grid check` shows the planned runs exist.
