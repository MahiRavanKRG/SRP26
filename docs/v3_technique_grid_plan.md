# Plan: technique × model grid (v3, drafted 2026-11-28)

Status: **proposal, waiting for the researcher's go-ahead.** Nothing below has been run.

## Question
Which frequency/decomposition technique helps which kind of model, on which kind of data? Every technique is applied the same way to every model, so a difference between two cells of a row is caused by the technique only.

## Grid: 6 techniques × 5 models × 5 datasets × 4 horizons

### Techniques (wrappers around any backbone; the backbone never changes)
The input window is split into components; components with a closed-form extension are extended analytically, the rest are forecast by the backbone; the forecasts are summed.

| # | Technique | Split of the 336-step input | Future of each component |
|---|---|---|---|
| T0 | none (control) | — | backbone on x |
| T1 | moving-average trend (DLinear-style) | trend = MA-25, remainder = x − trend | backbone on trend + backbone on remainder (separate weights; for Linear this is exactly DLinear) |
| T2 | seasonal profile (CycleNet-style, fixed) | profile = per-channel mean of each phase of the dataset period, estimated on the training split only | profile repeated by phase (closed form); backbone on x − profile |
| T3 | global Fourier | top-3 non-DC rFFT sinusoids of the window | closed-form sinusoid extension; backbone on the rest |
| T4 | trend + Fourier (FCMath-Tuned) | least-squares line + top-3 sinusoids of the detrended window | closed form; backbone on the rest |
| T5 | wavelet multi-resolution | 2-level DWT (periodization mode, exact length) split into A2, D2, D1 reconstructed in the time domain | backbone on each component (separate weights), forecasts summed |

All techniques sit inside the same RevIN as the backbone. T2 has no natural period on Exchange-Rate (daily data); there it uses the weekly 5-business-day period and is reported as such.

### Models
| Model | Kind | Training |
|---|---|---|
| Linear | lightweight linear | v2 protocol: LR grid + edge extension, 3 seeds |
| MLP (2 layers, 512 hidden, channel-independent) | lightweight non-linear | same |
| PatchTST/42 | heavyweight attention | published fixed recipe (as in v2), 3 seeds |
| TimesFM 2.5 | foundation, zero-shot | no training; stride-1 test windows; 1 run (deterministic) |
| ETS (additive error, damped trend, additive seasonality) | classical industry standard | parameters fitted per channel on the training split only; each test window updates the state with the fixed parameters and forecasts H steps |

### Datasets (one per structure type)
| Dataset | Type |
|---|---|
| ETTh1 | clean stable daily cycle |
| ETTh2 | same source with level drift (controlled pair with ETTh1) |
| Electricity | strong daily + weekly cycles, 321 channels |
| Weather | weak cycle, slow regimes |
| Exchange-Rate | non-periodic, random-walk-like (new; public LTSF dataset, 70/10/20 split, checksum added) |

Protocol otherwise unchanged: L = 336, H ∈ {96, 192, 336, 720}, train-only scaler, stride-1 test windows, per-window losses saved, DM tests with Holm correction, exact band decomposition.

## Size
| Part | Cells | Runs |
|---|---|---|
| Linear, MLP | 2 × 6 × 5 × 4 = 240 | ~960 LR-selection + 720 final |
| PatchTST | 6 × 5 × 4 = 120 | 360 final (T1 and T5 cost 2–3× a plain run) |
| TimesFM | 120 | 120 inference jobs (T1: 2 calls, T5: 3 calls per window) |
| ETS | 120 | 120 (cheap, CPU) |

Already available and reused: Linear × T0 (`linear`), Linear × T1 (`dlinear`), PatchTST × T0, TimesFM × T0/T3/T4 on ETTh1/ETTh2/Electricity/Weather (stride-1 results from stage 3).

## Work to do
1. Code (2 background agents, separate files):
   - `srp26/bench/techniques.py`: the six wrappers (T0–T5) for trained and zero-shot backbones, with exactness tests (components sum to x; closed-form extensions; T1 + Linear = DLinear; T5 reconstruction exact). MLP backbone. ETS runner (`srp26/bench/ets.py`). Neither statsmodels nor statsforecast is in `uv.lock` (checked 2026-11-28), so statsmodels is added with `uv add`, the lock is committed, and the cluster env is re-synced (`v2_cluster.py setup`) before the ETS jobs run; running jobs are unaffected.
   - Exchange-Rate: download, checksum, split, add to the dataset registry; tests.
   - Fix the two transform bugs found on 2026-11-28 (STFT drops the last 16 steps; db4 truncates 13 coefficients) and rerun STFT-Lin and db4-Lin (separate, cheap).
2. Job lists split by size: small (ETTh1, ETTh2, Weather, Exchange) → 2070 + 6000; Electricity → 6000 with --pack.
3. Cluster priority: hold the remaining 7-model big-dataset LR selection (408704 pending tasks), the big-dataset DSOF-SD (408920) and fine-tuning (408681, 408852) while the grid runs; release them afterwards.

## Timeline (target)
- 28 Nov: code + tests, submit the small-dataset part.
- 29–30 Nov: small-dataset results → poster figures (one 6 × 5 heatmap per dataset: relative MSE change vs. T0, DM-significant cells marked; band decomposition of the best technique per model).
- 1 Dec: poster. Electricity part continues; included in the talk on 3 Dec if finished.

## Decisions needed from the researcher
1. Go-ahead for the grid as specified (techniques, models, datasets).
2. Pause the 7-model big-dataset runs and the big-dataset DSOF-SD / fine-tuning while the grid runs (they resume afterwards).
3. Download Exchange-Rate (public dataset) — approved implicitly by choosing it.
