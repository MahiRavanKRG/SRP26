# SRP26 status report — 9 December 2026

**Project:** When does frequency-domain modeling help vs. fail in lightweight multivariate forecasting?
**Team:** Aaditya Chaturvedi, Philip Gentner, Abdelhadi Hadj Sahraoui, Syed Natiq Hussain Shah, Mohamad Taleb
**Supervisor:** Jung Min Choi
**Paper draft:** `paper/v3_learnings/main_learnings.pdf` (21 pages, compiles without errors)

All numbers below are copied from `paper/v3_learnings/tables/numbers.tex`, which `make_tables.py` generates from `results/v2/`.

---

## 1. Framing of the paper (needs your decision)

The draft is no longer framed around CycleNet-Pro as the proposed model. It is written as a **findings study**: a controlled comparison of model ingredients (fixed transforms, explicit periodic state, residual capacity, channel mixing, foundation models, Fourier decoupling, fine-tuning, spectral distillation) under one protocol. The contributions are the findings, the measurement tools and a list of claims from our earlier draft that we withdraw.

We made this change after the controlled re-run did not support our earlier claims for CycleNet-Pro. **You have not approved this framing yet**, and we would like your view before we continue writing.

## 2. Protocol

- **Data:** 8 datasets (ETTh1/h2/m1/m2, Electricity, Solar, Traffic, Weather).
- **Setup:** lookback 336; horizons 96/192/336/720; stride-1 test windows.
- **Training:** learning rate selected per cell on validation; 3 seeds.
- **Tests:** per-cell Diebold–Mariano tests with Holm correction.
- **Reproduction:** the ETT part of the grid was re-run on a second machine; 311 of 312 model–cell pairs agree within seed spread.
- **Band split:** an exact Parseval split of every error into level, slow (>36 h), daily (8–36 h) and fast (<8 h) bands.

## 3. What was run

| Part | Size | Status |
|---|---|---|
| Trained models (17, plus 2 untrained references) | 1696 final runs | complete |
| DM tests, trained models | 1040 tests | complete |
| Zero-shot foundation models (TimesFM-2.5, Chronos-Bolt, Chronos-T5, TTM-R1, TTM-R2), stride-H windows | all cells | complete |
| Same, on all stride-1 windows | 426 runs | complete except Chronos-T5 (18 of 32 cells) |
| Fourier and line+Fourier decoupling of the foundation models | all cells | complete |
| Fine-tuning (Chronos LoRA, TTM head), with and without decoupling | 448 runs | partial (see §5) |
| DM tests, foundation and fine-tuned models | 1447 tests | complete for the finished cells |
| Spectral distillation (DSOF-SD) with matched controls | 5 datasets complete | Electricity partial, not used |

## 4. Findings (E1–E9 in the paper)

1. **No single best lightweight model.**
   - The median gap between the best and second-best trained model is 0.6%, and about 5.5 models are within 3% of the best.
   - The best model is significantly better than the second best in only 4 of 32 cells.
   - Six different models win at least one cell.
2. **A fixed transform before a linear head changes almost nothing.**
   - rFFT- and DCT-linear differ from plain Linear by a median of −0.3%.
   - This is expected: an orthonormal transform plus a linear head is the same function class as a plain linear map.
3. **A learned periodic state helps when the period is real and stable.**
   - It improves Linear by a median of −1.75% (26 of 32 cells), or −2.27% with the known period.
   - It hurts on ETTh2.
   - On Electricity, choosing the weekly instead of the daily period matters more than having the cycle at all.
4. **On drifting datasets the error is mostly in bands no model predicts.**
   - Level plus slow error is 78% of the MSE on ETTh2, 68% on ETTm2 and 57% on Weather, and the slow-band FVU is about 1 for all models.
   - On Solar and Traffic the daily band dominates and is well predicted.
5. **Extra capacity mostly helps the level band.** This holds for MLP residuals and PatchTST, on Solar and Weather.
6. **Channel independence is the safer default.**
   - Forcing it improves the MLP backbone in 25 of 28 cells.
   - It is never significantly worse.
7. **Zero-shot foundation models rarely beat a trained linear model.**
   - On all stride-1 windows, TimesFM-2.5 beats Linear in 10 of 32 cells (median +5.9%), and the best trained model in 5 of 32.
   - Fourier decoupling never helps TimesFM-2.5 (0 of 32 cells).
   - Adding a fitted line to the decoupling base makes every model much worse; for TimesFM-2.5 the median change is +126%.
8. **Spectral distillation acts like a regularizer, not new information.**
   - With hard gates the SOR student beats its matched control in 19 of 20 cells, but only by a median of −1.3%.
   - That is −5.0% on ETTh1/ETTh2 and −0.9% on the three added datasets.
   - The distilled SOR student is still worse than the undistilled linear student.
9. **Fine-tuning brings TTM and Chronos-Bolt level with Linear, but no further.**
   - TTM-R2 improves over zero-shot in 32 of 32 cells (median −18.5%) and then beats Linear in 16 of 32.
   - Chronos-Bolt with LoRA beats Linear in 18 of 26 cells.
   - Neither reaches the best trained model: it beats them in 1 of 32 and 3 of 26 cells.
   - Fine-tuning makes Chronos-T5 worse.

## 5. Runs that were not completed

The second round of cluster runs was stopped on 6 December (we are no longer using the Bigmama cluster). Everything is backed up locally. Not completed:

- **Seven earlier team models** (Fourier-attention variants, FTQ-Net, TQNet, Freq-/Wavelet-DLinear, FreqMLP): learning-rate selection is 846 of 896 runs complete, but none of the 672 final runs was made. The paper reports no results for them.
- **Fine-tuning:** the Chronos-Bolt and Chronos-T5 variants cover 15–26 of 32 cells. TTM-R2 is complete.
- **DSOF-SD on Electricity:** partial, excluded.
- **Chronos-T5 zero-shot on stride-1 windows:** 18 of 32 cells.

The paper states these gaps in the protocol section and under threats to validity. Incomplete cells are excluded, not filled in.

**FD-CRF (Philip):** it was run in its own pipeline, not the shared harness. The paper describes the model but reports no numbers and makes no comparison.

## 6. Position in the literature

We ran a literature search (`reports/Frequency domain forecasting literature.md`). Within the limits of that search:

- **Not found in any published study:** isolating frequency-domain ingredients one at a time under one protocol, with significance tests and a per-band error split.
- **Closest studies:**
  - Moretti et al. (ICML 2026): design dimensions of deep forecasters, horizon 96 only, no frequency ingredients.
  - TimeRecipe: module combinations including an rFFT embedding, with no significant frequency-specific result.
  - Toner & Darlow (ICML 2024): linear models in frequency vs. time domain.
  - Abdelmalak et al.: channel independence vs. mixing; from your group.
- **No precedent found for:**
  - an additive per-band split of forecast MSE (the nearest is power-spectrum diagnostics in weather forecasting, WeatherBench 2)
  - Fourier decoupling of a frozen foundation model with a no-decoupling control
  - spectral distillation with a matched weight-0 control

Several citations in that report come from search snippets or memory and still need checking before they go into the paper.

## 7. Known weaknesses

- **Only standard, strongly periodic benchmarks.** Saqur et al. ("Seeking SOTA") argue that these favor simple models. We have no non-periodic or synthetic dataset.
- **One lookback (336).** Brigato et al. and Abdelmalak et al. show that rankings can change with the lookback.
- **Ingredients isolated inside one architecture family.** We do not test them across several architectures, as Moretti et al. do.
- **Foundation-model settings.** Zero-shot runs use one seed, and fine-tuning uses fixed learning rates.
- **Incomplete runs** (§5).

## 8. Questions for you

1. Do you agree with the findings-study framing, or should the paper return to a model-centred framing?
2. Which of the weaknesses in §7 must be addressed before submission? The cheapest options are one lookback-sensitivity check and one synthetic or non-periodic dataset, both small enough to run locally.
3. Should the unfinished parts (§5) be dropped from the paper, or finished on another machine?
4. Is there a target venue or deadline you have in mind (workshop, journal, or SRP report only)?
5. Should we release the harness on GitHub together with the paper?

## 9. Proposed next steps (pending your answers)

1. Discuss the framing and scope with you.
2. Check the unverified citations and add related work from the literature report.
3. If agreed, run the lookback check and one synthetic dataset locally.
4. Tighten findings E1–E9 and the threats section, and decide whether to merge the paper's findings list with the experiment map.
5. Prepare a public repository: harness, configs, result summaries, the `make_tables.py` pipeline, and a README with reproduction steps.
