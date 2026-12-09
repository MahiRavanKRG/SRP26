# Paragraph-by-paragraph validity review: v3 paper

**File:** `paper/v3_learnings/main_learnings.tex` (state after commit `308294c` plus this pass).
**Second pass, 2 Dec 2026.** I checked every paragraph against the harness code (`srp26/bench/*`), the result files (`results/v2/bigmama/*`), the project docs, and the two position papers (arXiv HTML for Moretti et al., v2; Saqur et al., v2).

**Legend**
- ✅ **Valid**: checked against a source.
- 🔧 **Fixed**: the paragraph was wrong or overclaimed, and it has been corrected in this branch.
- ⚠️ **Valid with caveat**: true as written, but a reviewer may push on it. No change made.

This pass fixed 16 paragraphs; pass 1 (commit `308294c`) had fixed 9. Every other paragraph checked out, some with a caveat. **No result number in the paper is wrong.** Every error was in interpretation, wording, or description of the code or of other papers.

---

## Title and Abstract

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| A1 | Protocol: 8 datasets, L=336, 4 horizons, 3 seeds, LR selected per cell | ✅ | `run.py` (`LR_GRID`), `grid.py`, `data.py` |
| A2 | 17 trained models, run count, cross-machine agreement 311/312 | 🔧 pass 1 | "1696 runs" included 64 untrained reference runs; now `\nTrainedRuns` = 1632 |
| A3 | Exact band split; DM tests per cell | ✅ | `metrics.py`; Parseval error 4e-16; `dm.py` |
| A4 | (i) best model significantly better than the second in 4/32 cells | ✅ | `dm_tests.csv`; robust to the kernel fallback (pass 1 sensitivity check) |
| A5 | (ii) a fixed transform changes almost nothing | ✅ | Median ≤ 0.33% for rFFT/DCT/Haar |
| A6 | (iii) period choice matters more than adding the term | 🔧 pass 1 | Only Electricity supports it; now limited to that case |
| A7 | (iv) drifting data: error is in level and slow bands | ✅ | 57–78% share; slow-band FVU 0.96–1.09 for **all 17** models |
| A8 | (v) capacity gains come from the level band | 🔧 pass 1 | True on Weather, not on Solar (PatchTST's Solar gain is mostly daily band) |
| A9 | (vi) foundation models rarely beat a trained Linear model | ✅ | TimesFM 7/32, Bolt 3/32, T5 0/32 |

## 1 Introduction

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| I1 | DLinear history; many recent biases are spectral | ✅ | Standard literature; citations exist |
| I2 | Project history: CycleNet-Pro features; the audit found protocol artefacts | ✅ | `models/cyclenet/cyclenet_pro.py`; `docs/controlled_rerun_protocol.md` (C1–C11) |
| I3 | Saqur et al.: benchmarks dominated by periodicity, gains often illusory | ✅ | Their abstract and Sec. 1. Note that they frame it as raising questions rather than proving it |
| I4 | Moretti et al.: these choices "matter more than the sequence operator" | 🔧 pass 2 | Their wording is "can have a greater impact". Changed to "can matter more" |
| I5 | Contributions list; Table 1 (map of experiments) | ✅ | Consistent with Sections 4–6 |

## 2 Background and Related Work

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| R1 | DLinear, RevIN, Toner & Darlow, PatchTST, HDMixer descriptions | ✅ | Standard |
| R2 | CycleNet, TQNet, TimesNet | ✅ | Standard |
| R3 | FEDformer, FITS, FreTS, WPMixer, WaveMoE | ✅ | WPMixer citation corrected in pass 1 (AAAI 2025, arXiv 2412.17176) |
| R4 | "Recent work argues MSE training concentrates fit in low frequencies [FreqCycle, FreqLens]" | 🔧 pass 2 | FreqCycle argues models *focus* on low frequencies; FreqLens is an attribution method and makes no such argument. Now each paper is described by what it actually does |
| R5 | Foundation models (TimesFM, Chronos, Bolt, TTM) | ✅ | Model IDs in `foundation.py:74-78` match |
| R6 | "Saqur et al. show a classical AR model **matches the best** deep models on ETT" | 🔧 pass 2 | **Overstated.** Their Table 3 reports AR and Auto-AR on the 4 ETT datasets only, beating several (copied) deep baselines at some horizons. Changed to "competitive with several deep models" |
| R7 | "Moretti et al. show **by two-way ablations** that configuration and preprocessing **explain much of the reported progress**" | 🔧 pass 2 | **Not in their paper.** Their ablations change one factor at a time, and they never quantify a share of progress. Rewritten to describe what they actually did |
| R8 | Four design dimensions; forecasting model card | ✅ | Moretti et al. Sec. 1, Sec. 3, Sec. 4 |
| R9 | MASE, DM, HLN, Holm citations | ✅ | Standard |

## 3 Protocol and Model Families

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| P1 | Splits 12/4/4 months (ETT) and 70/10/20; scaler fitted on the training split only; lookback prefix; checksums; scaled metrics | ✅ | `srp26/data.py:125`, `bench/data.py` (`verify_dataset`, `val_start = train_end − L`) |
| P2 | Adam, cosine schedule, FP32, MSE, batch 32, 30 epochs, patience 5; LR grid and one-step edge extension | ✅ | `train.py`, `models.py:204`, `grid.py:73-94` |
| P3 | PatchTST "published recipe" | 🔧 pass 2 | Code uses **batch 128** on ETT and Weather, 32 on the large datasets (`models.py:203`). This was unstated; now in the text |
| P4 | Seeds 2024–2026; ETT re-run on a second machine | ✅ | `compare_local_vs_bigmama.csv`. Note: the main grid itself ran on two GPU types (RTX 2070, RTX PRO 6000; `controlled_rerun_protocol.md:234`) |
| P5 | Seasonal naive periods 24 / 96 / 144 | ✅ | `DatasetSpec.daily_period` |
| P6 | "All TF models span the same functions as Linear" | 🔧 pass 1 | False for STFT and db4 as implemented (both drop input) |
| P7 | Cyc-Fixed periods 24 / 96 / 168 / 144, linear backbone, no mixing | ✅ | `data.py` `cycle_len`; `models.py` `cyclenet_fixed` |
| P8 | CycleNet-Pro: FFT peaks of the channel-mean training series, ACF filter, variance-reduction rule, automatic mixing | ✅ ⚠️ | `models.py:169-181`. Caveat: it runs on the **unscaled** channel mean, so high-magnitude channels dominate (relevant to the Electricity period choice) |
| P9 | PatchTST/42, no residual attention, small config on ETTh1/2 | ✅ | `models.py:238-240` |
| P10 | Foundation models scored on stride-H windows, one seed, re-scored trained models on the same windows | ✅ | `n_windows` 4–120 in `foundation_vs_trained_bigmama.csv` |
| P11 | Fourier decoupling with top-3 rFFT bins excluding the mean | ✅ | `foundation.py:63, 100-115` |
| P12 | DSOF-SD: 5 warm epochs plus up to 25 distillation epochs, matched λ=0 control, ETTh1/2 | ✅ | `dsof.py:7-16, 312` |
| P13 | Model card (Table 2): Linear/DLinear/TF "Global" | ✅ ⚠️ | Shared head confirmed (`transform_ablation.py:39`). Caveat: PatchTST's affine RevIN has per-channel weights, which is strictly hybrid |

## 4 Measurement Tools

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| M1 | Parseval split exact; weights as stated | ✅ | `metrics.py` `parseval_weights`; max error 4e-16 |
| M2 | Bands: level = DC, slow > 36 h, daily 8–36 h, fast < 8 h | ✅ | `metrics.py:13-30` |
| M3 | "The daily cycle falls in the daily band at **every** sampling rate" | 🔧 pass 2 | At H=96 on 10-minute data the window is 16 h, so the 24 h cycle cannot be resolved. Now qualified |
| M4 | Empty band → zero error, FVU undefined | ✅ | `metrics.py` `lsd_n == 0` branch |
| M5 | FVU definition; FVU ≈ 1 is optimal in unpredictable bands | ✅ | Uses non-DC target energy (around the window mean). Standard result |
| M6 | Skill vs seasonal naive | ✅ | `metrics.py` `skill_mse` |
| M7 | DM: rectangular kernel at lag H−1, HLN correction, t(n−1), Holm; size 3–7% | ✅ 🔧 pass 1 | `dm.py`. The fallback to a Bartlett kernel in 22 tests is now disclosed, with a sensitivity check |
| M8 | Dropped diagnostics: LSD 56.1 vs 4.7 dB, correlation 0.88, coherence = 1 | ✅ | `docs/controlled_rerun_protocol.md:25, 101` (audit of 18 Nov). The audit script output isn't in `results/`; consider adding it |

## 5 Experiments

### E1: Is there a best model?

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| E1a | Gaps 0.6% / 2.7%; 5.5 models within 3%; winner list; ranks | ✅ 🔧 pass 1 | Recomputed; winner list completed |
| E1b | DM: 4/32 winners, median tie of 10, PatchTST lead not significant | ✅ | `dm_tests.csv` |
| E1c | Validation MSE agrees to 1e-9 across machines | ✅ | `controlled_rerun_protocol.md:234` |
| E1d | Traffic H=720 Cyc-Lin: "**one** diverging seed" | 🔧 pass 2 | **Wrong.** It is **two** of three seeds (0.816, 0.814 vs 0.466) at the selected LR 1e-2, an edge-extended value chosen with seed 2024 alone. Corrected |
| E1e | "A single-seed leaderboard would reorder many cells" | 🔧 pass 2 | It holds, but no number was given. Now generated: a single seed changes the best model in 4–9 of 32 cells |
| E1f | DLinear H=720 on ETTh2 0.3931; no breakdown | ✅ | `summary.csv` |
| E1g | "Real effects of the ingredients are of the order of 1–5%" | 🔧 pass 2 | MLP on Solar is −13.5% and PatchTST −20.4%. Now "most effects", naming the exception |

### E2: Fixed transforms

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| E2a | Medians and DM counts for rFFT/DCT/Haar/DLinear/STFT | ✅ | Macros regenerate identically |
| E2b | STFT sees 320/336 steps; db4 drops 13 coefficients | ✅ | Computed from `transforms.py` |
| E2c | Lesson: reparameterised linear map; rFFT/DCT advantage "plausibly" conditioning | ✅ ⚠️ | Hedged correctly. A reviewer may ask for an LR or optimiser sweep to show it |

### E3: Explicit periodic state

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| E3a | Medians −1.75 / −2.27%; 26/32 and 27/32 cells | ✅ | Macros |
| E3b | "Gain largest on Solar, ETTm2, Traffic **and appears in the daily band**" | 🔧 pass 2 | Only on Solar (and ETTm1, Traffic). On ETTm2 half the gain is in level and slow; on Weather it is almost all level |
| E3c | ETTh2 hurts by about 3%; Electricity weekly vs daily | ✅ 🔧 pass 1 | 6.4% vs 6.5% clarified |
| E3d | DM counts; weekly better in 4/4 Electricity horizons; extra periods on ETTm2/Traffic without benefit | ✅ | Effects table: −0.0 and +0.3 |
| E3e | Lesson: hybrid vs global confound | ✅ 🔧 pass 1 | Band evidence added |

### E4: Where the error lies

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| E4a | Level+slow shares 78/68/57%; daily shares and daily FVU on ETTh1/Solar/Traffic | ✅ | `tab_bands.tex` |
| E4b | "PatchTST and the other models also have slow-band FVU near 1" | ✅ | 0.96–1.09 for all 17 models on ETTh2, ETTm2, Weather |
| E4c | Daily band holds 12–23% on drifting data; this share bounds the gain | ✅ ⚠️ | Correct for the daily band. "Not predictable by any model **here**" is properly scoped. Avoid saying "not predictable at all" in the talk |

### E5: Capacity

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| E5a | MLP −13.5 / −9.3%; PatchTST −20.4 / −9.8% | ✅ | Effects table |
| E5b | "Most of this comes from the level band" | 🔧 pass 1 | Holds for Weather only |
| E5c | MLP vs Linear backbone counts; Traffic none; CNN 5,559 vs 32,534 params, +15.1%, rank 15.9; SOR +0.52% | ✅ | Macros |
| E5d | Lesson: level head / calendar features; "Moretti found calendar features matter **most** on Solar" | 🔧 pass 2 | They never rank ingredients. Their Table 2 shows covariates improve all 5 models on Solar and change the ranking there. Reworded |

### E6: Channel mixing

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| E6a | Mixing switched on for 7 of 8 datasets (not ETTh1) | ✅ | `runs.csv` `channel_dependence` |
| E6b | MLP 25/28, SOR 20/28; DM 5 and 7 better, 0 worse | ✅ | Macros |
| E6c | "For the **linear** and CNN backbones the difference is not consistent" | 🔧 pass 2 | For the linear backbone the median is −1.94% (as large as the MLP effect), with DM 8 better vs 3 worse, though in only 17/28 cells. Now stated as numbers |
| E6d | Penalties largest on Electricity / Traffic (+5%) | ✅ | +5.2 / +5.7 |
| E6e | "Moretti et al.: removing spatial attention did not hurt on the same four **large** datasets" | 🔧 pass 2 | Supported (their Table 4b: similar or better on Electricity, Weather, Traffic, Solar), but with a shorter lookback. Added that, dropped "large" |

### E7: Foundation models

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| E7a | Win counts vs seasonal naive and Linear; TimesFM wins Traffic at 4/4 horizons; TTM 1/8 | ✅ | Macros; `tab_foundation.tex` |
| E7b | Decoupling: TimesFM 0/32, Bolt 1/32, T5 13/32 (Electricity, Traffic, ETTh1), TTM 2/8 (Electricity, Traffic) | ✅ | `tab_fourier_decoupling.tex` |
| E7c | Top-3 base worse than seasonal naive in 18/32 cells; very large on ETTm1 and Solar | ✅ | 1.216 and 1.695 vs 0.496 and 0.351 |
| E7d | Reason 2: "**Missing level**: the base scored alone has no level" | 🔧 pass 2 | **Wrong for v2.** `fourier_base_forecast` has added the lookback mean back since the harness was first committed (`f48e1b7`, 20 Nov). Removed. The leakage reason is now backed by the data: the base is worse than seasonal naive on **all 4 sub-hourly** datasets and better on 3 of 4 hourly ones |
| E7e | Caveat: 1 seed, 4–120 windows, K=3 fixed, smallest Chronos-T5 | ✅ | `n_windows` 4–120 |

### E8: Spectral distillation

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| E8a | Linear hard −0.0% (4/8); SOR hard −5.0% (8/8); SOR control +2.2% vs warm; distilled SOR +3.3% vs linear control | ✅ | Macros |
| E8b | Benefit and consensus gates all-off in 58% and 83% of runs; teacher best only at ETTh1 H=720 | ✅ | `tab_dsof.tex` |
| E8c | Lesson: acts as a regulariser | ✅ ⚠️ | A reasonable reading. Not directly tested (e.g. against a control with weight decay or early stopping) |

## 6 Lessons about Experimental Design

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| L1–L3, L5 | Ablate per dimension; model card; test in native framework; measure error location first | ✅ | Follow from E2, E3, E4, E7 |
| L4 | "Saqur et al. show an AR model **matches** the best deep models on ETT; Moretti et al. show calendar features change rankings on Solar **and Traffic**" | 🔧 pass 2 | Saqur softened as in R6. Traffic rankings **do not change** in Moretti's Table 2; now Solar only |

## 7 Further Team Models, 8 Withdrawn Claims, 9 Threats

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| T1 | FD-CRF ran in its own pipeline; no numbers reported | ✅ ⚠️ | Honest. Get Philip Gentner to confirm the description |
| W1 | Withdrawn claims (DLinear breakdown, mid-band, FVU ≥ 1, LSD, CNN, decoupling, published numbers) | ✅ | Each matches `controlled_rerun_protocol.md` C1–C11 and current results |
| X1 | Threats: statistics, budget, implementation, scope, bands, identical configurations | ✅ | Consistent with code. Could add: the LR chosen with one seed caused the Traffic H=720 instability (E1d) |

## 10 Conclusion

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| C1 | Helps on Solar, Traffic, ETTm1 and Electricity (weekly) | ✅ | These are exactly the datasets where the gain is in the daily band (ETTm2's gain is half level), so the list is right |
| C2 | "Benefits are of the same order as period choice, channel mixing **and training budget**" | 🔧 pass 2 | The training-budget effect was never measured; it is only a named confound. Removed |
| C3 | Methodological bullet list | ✅ | Matches Section 6 |

---

## What is still unverified (not fixable from the repo)

1. **Saqur et al. Table 3 values.** The fetch tool could read only part of their HTML verbatim, and the Table 3 numbers came from a summary of it. Our softened wording ("competitive with several deep models") is safe either way.
2. **The audit numbers (LSD 56.1 / 4.7 dB, correlation 0.88)** are recorded in the protocol doc but not as script output in `results/`.
3. **The FD-CRF description** should be confirmed by its author.

## Build

`latexmk -pdf` compiles with 0 errors and no undefined references. New generated macros: `singleSeedFlipMin/Max`. No existing number changed.
