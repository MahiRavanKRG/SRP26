# AGENTS.md — AI Development Governance & Ground-Truth Rules
> **Project:** Ultra-lightweight MTS Forecasting Sandbox & Spectral Decomposition (SRP26)  
> **Institution:** University of Hildesheim | Supervisor: Jung Min Choi  
> **Researcher:** Aaditya Chaturvedi  
> **Scope:** Mandatory guidelines and ground truths for all AI agents, pair programmers, and assistants working on this repository.  
> **Last framing change:** 2026-11-27 — the paper is the v3 **findings study** (`paper/v3_learnings/`): a controlled comparison of model ingredients, not a new model (see §2). The earlier rule that CycleNet is the proposed model is retired.

---

## 1. Prime Directive: Ground-Truth Reality & Anti-Drift

1. **Codebase & Logs are Ground Truth**:
   - The v2 harness in `srp26/bench/`, the job lists and `selected_lr.json` in `configs/v2/`, and the result files in `results/v2/` are the actual state of the research.
   - Older code and results (`models/`, `experiment_cyclenet.py`, `results/cyclenet/`, `results/legacy_cyclenet/`, `results/transform_ablation/`, `results/dsof_sd_summary.md`) are **historical**. Do not quote them in the paper unless they are re-run in the v2 harness.
   - AI assistants must **never hallucinate architectures, replace actual models with simpler toys, or alter the research narrative** across sessions.
2. **Verification Gate Before Modifying Paper or Code**:
   - Before editing the paper or running experiments, read the recent session logs in [`.ai_history/`](.ai_history/) and check the current implementation.
   - Never assume past prompts or verbal summaries are accurate without cross-referencing files in the workspace.

---

## 2. Research Framing: A Findings Study, Not a Proposed Model

**Decision (2026-11-27, researcher):** the paper is [`paper/v3_learnings/main_learnings.tex`](paper/v3_learnings/main_learnings.tex). It is a findings study: a controlled comparison of model ingredients (inductive biases) whose contributions are **findings (L1–L11 in the paper), a corrected diagnostic, and a list of withdrawn claims** — not a new architecture. (The folder and file keep the name `v3_learnings` / `main_learnings.tex`.) `paper/main.tex` (the CycleNet-framed draft) is kept as an archive and is no longer the target; do not develop it further unless the researcher asks.

The supervisor (Jung Min Choi) has not yet signed off on this framing change. Do not describe it to others as approved.

### Model families (all equal participants, none is "ours")

| Family | Role in the study | Location |
| :--- | :--- | :--- |
| **Seasonal naive / repeat-last** | Untrained references; skill is reported against seasonal naive | `srp26/bench/models.py` |
| **Linear, DLinear, TF-Linear (rFFT, DCT, DWT, STFT)** | Linear maps with fixed transforms; isolate representation from function class | `srp26/bench/models.py` |
| **CycleNet family (Cyc-Fixed, CycleNet-Pro linear/MLP/CNN/SOR, `-CI` variants)** | Explicit periodic state with automatic FFT+ACF period discovery. **One family among others**, not the proposed model | `srp26/bench/models.py` |
| **PatchTST** | Patch Transformer, published recipe | `srp26/bench/models.py` |
| **Foundation models (TimesFM-2.5, Chronos-Bolt, Chronos-T5, TTM-R1)** | Zero-shot, with and without Fourier decoupling | `srp26/bench/foundation.py` |
| **DSOF-SD** | Spectral distillation from TimesFM; always compared against its λ=0 control | `srp26/bench/dsof.py` |
| **Band diagnostics** | Exact Parseval split of MSE into level/slow/daily/fast bands, used on *all* models | `srp26/bench/metrics.py` |

### Invariant rules for the narrative
- Never present CycleNet-Pro (or any other family) as the winner or the proposed method. Report it where it wins (e.g. real, stable periods) and where it loses (e.g. ETTh2, wrong period).
- Negative results are findings. Do not soften or drop them to make a model look better.
- The withdrawn claims in §6 of the v3 paper stay withdrawn (see §4 below). Do not reintroduce them.
- Figures must show what was actually run in the v2 harness.

---

## 3. Core Research Question (Supervisor Mandate)

> **"When does frequency-domain modeling actually help vs. fail in lightweight MTS forecasting?"**

The study answers it by isolating ingredients under one protocol: fixed spectral transforms, explicit periodic states (with automatic period discovery, no hard-coded periods in CycleNet-Pro), nonlinear and patch-based residual networks, channel mixing, zero-shot foundation models with and without Fourier decoupling, and spectral distillation.

---

## 4. Diagnostics: What Is Valid and What Is Retired

Based on the metric audit of 2026-11-18 (`.ai_history/session_log_20261118.md`):

**Use:**
- Exact Parseval band MSE with **physically defined bands**: level (DC), slow (>36 h), daily (8–36 h), fast (<8 h). MSE = level + slow + daily + fast.
- Band energy ratio, skill vs. seasonal naive (MASE-style), error vs. lead time, error over test time.
- FVU per band, with the understanding that **FVU ≈ 1 in an unpredictable band is expected** for an MSE-optimal forecast, not a failure.

**Retired — do not use in the paper:**
- Normalized-frequency bands (0.1 / 0.4 cycles/step) and the claim that the "mid band = periodic/harmonic error" (daily and weekly periods all fall in the low band).
- "FVU_high ≥ 1 = noise hallucination".
- LSD as a quality metric (it can reward worse forecasts; four inconsistent definitions existed). Appendix only, if at all.
- Rolling failure rate (self-referential threshold) and spectral coherence (broken: single segment gives coherence 1.0).

---

## 5. Experimental Protocol (Binding Invariants)

All numbers follow [`docs/controlled_rerun_protocol.md`](docs/controlled_rerun_protocol.md) and are produced by the v2 harness (`srp26/bench/`):

1. **Lookback / horizons**: $L = 336$; $H \in \{96, 192, 336, 720\}$; stride-1 test windows (foundation models: stride-$H$ windows, with trained models re-scored on the same windows).
2. **Datasets and splits**: ETTh1/ETTh2/ETTm1/ETTm2 use the 12/4/4-month chronological split; Weather, Traffic, Electricity, Solar use 70/10/20. Dataset checksums are verified.
3. **Lookback prefix**: validation and test slices include the preceding $L$ steps.
4. **Normalization**: `StandardScaler` fitted on the training split only; RevIN for all trained models except PatchTST. Metrics are computed in scaled space.
5. **Training**: Adam, cosine schedule, FP32, MSE loss, batch 32, ≤30 epochs, early stopping on validation MSE (patience 5). PatchTST uses its published recipe.
6. **Learning-rate selection**: per (dataset, horizon, model) on validation MSE with seed 2024; the grid is extended when the best value sits on an edge. Selected values live in `configs/v2/selected_lr.json`.
7. **Seeds**: report mean ± std over `[2024, 2025, 2026]`.
8. **Statistics**: claimed pairwise winners need Diebold–Mariano tests on the stored per-window errors. Wilcoxon tests across cells are descriptive only (horizons of one dataset are not independent).
9. **Zero tolerance on numbers**: every number in the paper comes from `results/v2/` via `paper/v3_learnings/make_tables.py` → `tables/numbers.tex` and `tables/*.tex`. **Never type numbers into the `.tex` by hand.** Do not mix in numbers copied from other papers at other lookbacks; all comparisons are run in the same harness.

---

## 6. Environment & Execution Standards

- **Dependencies**: always use `uv` (`uv run python <script>.py`); no raw system Python, no packages installed outside `uv`. torch is pinned to 2.8.0+cu128 (needed for Blackwell GPUs). TTM uses its own env (`envs/ttm`).
- **Cluster**: Bigmama (`master.ismll.de`); hardware and setup in [`docs/bigmama_hardware_and_environment.md`](docs/bigmama_hardware_and_environment.md).
- **LaTeX**: whenever modifying anything in `paper/`, verify compilation with `pdflatex` or `latexmk`. The document must compile with **0 errors**.
- **Session logs**: maintain `.ai_history/session_log_YYYYMMDD.md`. Log completed steps, major decisions, benchmark results and open items at the end of every work session.
