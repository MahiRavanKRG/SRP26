# Framing - ground truth, research framing and the research question

Moved verbatim from AGENTS.md §1-3 on 2026-12-09 (ICM restructure). One home: edit here, not in AGENTS.md.

## 1. Prime Directive: Ground-Truth Reality & Anti-Drift

1. **Codebase & Logs are Ground Truth**:
   - The v2 harness in `srp26/bench/`, the job lists and `selected_lr.json` in `configs/v2/`, and the result files in `results/v2/` are the actual state of the research.
   - Older code and results (`models/`, and everything in `_archive/`: `experiment_cyclenet.py`, `results/cyclenet/`, `results/legacy_cyclenet/`, `results/transform_ablation/`, `results/dsof_sd_summary.md`, moved there on 2026-12-09) are **historical**. Do not quote them in the paper unless they are re-run in the v2 harness.
   - AI assistants must **never hallucinate architectures, replace actual models with simpler toys, or alter the research narrative** across sessions.
2. **Verification Gate Before Modifying Paper or Code**:
   - Before editing the paper or running experiments, read the recent session logs in [`.ai_history/`](../.ai_history/) and check the current implementation.
   - Never assume past prompts or verbal summaries are accurate without cross-referencing files in the workspace.

---

## 2. Research Framing: A Findings Study, Not a Proposed Model

**Decision (2026-11-27, researcher):** the paper is [`paper/v3_learnings/main_learnings.tex`](../paper/v3_learnings/main_learnings.tex). It is a findings study: a controlled comparison of model ingredients (inductive biases) whose contributions are **findings (L1–L11 in the paper), a corrected diagnostic, and a list of withdrawn claims** — not a new architecture. (The folder and file keep the name `v3_learnings` / `main_learnings.tex`.) `_archive/paper/main.tex` (the CycleNet-framed draft) is kept as an archive and is no longer the target; do not develop it further unless the researcher asks.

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
- The withdrawn claims in §6 of the v3 paper stay withdrawn (see [diagnostics.md](diagnostics.md)). Do not reintroduce them.
- Figures must show what was actually run in the v2 harness.

---

## 3. Core Research Question (Supervisor Mandate)

> **"When does frequency-domain modeling actually help vs. fail in lightweight MTS forecasting?"**

The study answers it by isolating ingredients under one protocol: fixed spectral transforms, explicit periodic states (with automatic period discovery, no hard-coded periods in CycleNet-Pro), nonlinear and patch-based residual networks, channel mixing, zero-shot foundation models with and without Fourier decoupling, and spectral distillation.
