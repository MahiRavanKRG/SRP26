# Comparison Target: related work vs. our study

**Our question (supervisor mandate):** *When does frequency-domain modelling actually help vs. fail in lightweight MTS forecasting?*
**Our study (paper/main.tex, v2):** one controlled harness; 8 datasets (ETTh1/2, ETTm1/2, Weather, Electricity, Traffic, Solar), L = 336, H ∈ {96, 192, 336, 720}, 3 seeds, 1,696 runs; one-change-at-a-time contrasts (cycle vs. none, discovered vs. known period, auto channel mixing vs. CI, backbone, input transform); exact Parseval split of MSE into level / slow / daily / fast; zero-shot foundation models; DSOF-SD distillation.

> Every claim below was checked against the PDF text (2026-11-22). The previous README (kept as `README_original.md`) had two PDFs that were the wrong papers and several claims that are not in the papers; see "Corrections" at the end.

---

## Papers in this folder

| # | Paper | Venue | File |
|---|---|---|---|
| 1 | Seeking SOTA: TSF Must Adopt Taxonomy-Specific Evaluation (Saqur, Bergmeir, et al.) | arXiv 2603.15506, 2026 (position) | `Seeking_SOTA_Taxonomy_Specific_Evaluation_2026.pdf` |
| 2 | Position: Current Benchmarking Hinders Real Progress in Deep Learning for TSF (Moretti, Marisca, Alippi, Cini) | ICML 2026 (arXiv 2512.22702) | `Moretti_Position_Current_Benchmarking_Hinders_Progress_ICML2026.pdf` |
| 3 | TFB: Comprehensive and Fair Benchmarking of TSF Methods (Qiu et al.) | PVLDB 2024 | `TFB_Comprehensive_Fair_Benchmarking_TSF_2024.pdf` |
| 4 | Exploring Progress in MTS Forecasting: Benchmarking and Heterogeneity Analysis — BasicTS+ (Shao et al.) | IEEE TKDE 2025 (arXiv 2310.06119) | `BasicTSplus_Benchmarking_and_Heterogeneity_Analysis_TKDE2025.pdf` |
| 5 | An Analysis of Linear Time Series Forecasting Models (Toner, Darlow) | ICML 2024 (arXiv 2403.14587) | `Toner_Darlow_Analysis_of_Linear_TSF_Models_ICML2024.pdf` |
| 6 | Are Transformers Effective for Time Series Forecasting? — DLinear (Zeng et al.) | AAAI 2023 (arXiv 2205.13504) | `DLinear_Are_Transformers_Effective_AAAI2023.pdf` |
| 7 | FITS: Modeling Time Series with 10k Parameters (Xu, Zeng, Xu) | ICLR 2024 (arXiv 2307.03756) | `FITS_Modeling_Time_Series_with_10k_Parameters_2024.pdf` |
| 8 | Frequency-domain MLPs are More Effective Learners in TSF — FreTS (Yi et al.) | NeurIPS 2023 (arXiv 2311.06184) | `FreTS_Frequency_Domain_MLPs_NeurIPS2023.pdf` |
| 9 | WFTNet: Exploiting Global and Local Periodicity in LTSF (Liu et al.) | ICASSP 2024 (arXiv 2309.11319) | `WFTNet_Exploiting_Global_and_Local_Periodicity_2024.pdf` |
| 10 | A Survey on Deep Learning based Time Series Analysis with Frequency Transformation (Yi et al.) | arXiv 2302.02173 | `Yi_Survey_Frequency_Transformation_TSA.pdf` |
| 11 | FFORMA: Feature-based Forecast Model Averaging (Montero-Manso, Athanasopoulos, Hyndman, Talagala) | IJF 2020 (Monash WP 19/18) | `FFORMA_Feature_Based_Model_Averaging_Hyndman_2020.pdf` |

Added 2026-11-22: #1 and #7 (correct versions), #2, #4, #5, #6, #8, #10.

---

## What each does, and how it differs from us

### A. Evaluation critiques (why our kind of study is needed)

**1. Seeking SOTA (position).** Argues the standard LTSF benchmarks (the same ETT / Electricity / Traffic / Weather family we use) are dominated by strong, persistent periodicity, so simple linear or statistical models capture them and deep models' small MSE gains are "illusory". Calls for (I) adding datasets with structural breaks, volatility and concept drift, and (II) mandatory classical baselines matched to each dataset's characteristics.
- *Agreement:* our results are the mechanism behind their argument: the recurrent cycle's gains come from the daily and weekly bands (Electricity, Traffic, Solar, ETTm1), and where the level drifts (ETTh2) the cycle hurts and most error is level error.
- *Difference / gap they expose in us:* we use only seasonal-naive and repeat-last as classical references — no ETS, ARIMA, VAR or closed-form linear regression — and all 8 of our datasets are from the periodicity-dominated family they criticise.

**2. Moretti et al. (ICML 2026 position).** Argues benchmarks fail to identify *which design choice* drives performance; design dimensions treated as implementation details (D1 local/global/hybrid configuration, D2 preprocessing and exogenous variables, D3 temporal processing, D4 spatial / inter-series processing) can matter more than the sequence layer. Proposes a "forecasting model card".
- *Agreement:* this is exactly our method — one-change contrasts. Our channel-mixing result is a D4 finding (the auto mixer is mostly harmful); RevIN and period discovery sit in D2/D3.
- *Difference:* they make the general case across architectures; we answer one specific question (frequency / periodic components) in depth.

### B. Benchmarks that relate performance to dataset characteristics

**3. TFB (PVLDB 2024).** 25 multivariate and 8,068 univariate datasets characterised by trend, seasonality, stationarity, shifting, transition and correlation; many statistical, ML and deep methods. Key observations (verbatim in substance): (1) VAR and linear regression beat recent SOTA methods on some datasets; (2) linear methods do well with increasing trend or significant shifts; (3) Transformers beat linear methods on datasets with marked seasonality and nonlinear patterns; (4) channel-dependent methods help substantially on strongly correlated datasets.
- *Difference:* far broader in datasets and methods, but compares whole models; it does not isolate representation domain or periodic components.
- *Tension worth discussing in our paper:* TFB (4) says channel dependence helps on correlated data, while our correlation-triggered residual mixer mostly hurt. These are different mechanisms (dedicated channel-dependent architectures vs. a residual MLP mixer added on top), so the results are compatible, but a reviewer will ask.
- *Consistency:* TFB (3) fits our finding that PatchTST is best on Solar and Weather.

**4. BasicTS+ (TKDE 2025).** Unified pipeline, 45+ models, ~20 datasets. Classifies datasets by temporal heterogeneity (stable patterns / significant distribution drift / unclear patterns) and spatial sample indistinguishability; finds earlier conclusions hold only for some data types — e.g. basic networks beat advanced ones only on datasets *without* stable temporal patterns.
- *Difference:* data-type taxonomy for model families, no frequency analysis.
- *Link to us:* their "distribution drift" class is our ETTh2 level-drift failure; their taxonomy could be the covariate we lack (see "What must be done").

**11. FFORMA (IJF 2020).** Computes 42 time-series features per series and trains a gradient-boosted meta-model to weight nine classical forecasting methods; 2nd in M4.
- *Difference:* classical methods, per-series selection, learned from data.
- *Link to us:* our period discovery and channel-mixing rule are hand-written feature-based selectors (spectral peak strength, correlation thresholds), and both failed where the heuristic and the useful choice disagree (Electricity: strongest spectral period 24 ≠ useful period 168). FFORMA is the principled alternative: learn the selection from validation performance.

### C. Linear and frequency-domain lightweight models

**5. Toner & Darlow (ICML 2024).** Proves that popular linear variants — DLinear, RLinear/NLinear (instance normalisation), FITS (Fourier space) — are functionally equivalent to unconstrained linear regression on an augmented feature set, admit closed-form solutions, learn nearly identical solutions, and the closed-form solution is better in 72% of their settings.
- *Agreement:* this is the same result as our Proposition (injective linear transform + linear head = Linear), which we confirmed empirically for rFFT, DCT, Haar-DWT and DLinear (effects < 1% on average).
- **Action:** our paper presents the proposition without citing them. It must cite Toner & Darlow and position ours as a controlled multi-seed confirmation that extends the comparison to DCT, wavelet and STFT inputs.

**6. DLinear (AAAI 2023).** Showed a one-layer linear model on a moving-average trend/seasonal split beats Transformer forecasters on the LTSF benchmarks.
- *Link to us:* our baseline. Per (5) and our data, the decomposition adds nothing over plain Linear once RevIN is used (+0.02% on average). The "DLinear 0.605 on ETTh2 H720" value quoted in our old draft comes from HDMixer's table of DLinear without RevIN.

**7. FITS (ICLR 2024).** Forecasts by interpolation in the complex frequency domain with one complex linear layer plus a low-pass filter; ~10k parameters; competitive with SOTA.
- *Link to us:* closest to our rFFT-input model. By (5) it is linear regression with a frequency-band constraint (the low-pass filter), so its gains should come from that constraint acting as a regulariser, not from the frequency representation — a hypothesis we have not tested (our transform ablation has no band truncation).

**8. FreTS (NeurIPS 2023).** MLPs applied to real and imaginary parts of the spectrum, across channels and time; argues frequency-domain MLPs have a "global view" and "energy compaction"; reports gains on 13 benchmarks (long-term setting with L = 96).
- *Difference:* a *nonlinear* frequency-domain model, so our proposition does not apply — the representation can change what an MLP learns more easily. Evaluated at L = 96 against other papers' settings, not in a controlled one-change ablation.
- *Gap:* "frequency-domain MLP vs. identical time-domain MLP under one protocol" is untested by FreTS and by us.

**9. WFTNet (ICASSP 2024).** Combines a Fourier branch (global periodicity) and a wavelet branch (local periodicity) weighted by a periodicity coefficient from the spectrum. Its ablation: the Fourier branch is better on Electricity (strongly periodic), the wavelet branch on the less periodic ETTh2.
- *Agreement:* same picture as ours — explicit periodic modelling pays on Electricity and not on ETTh2.
- *Difference:* one architecture with its own split (70/10/20 for all datasets, including ETT); no seeds or controlled baselines.

**10. Yi et al. survey.** Taxonomy of frequency-transform methods (Fourier, cosine, wavelet) by how they enter the network and by task. Background reading; no controlled comparison.

---

## Where our study sits

| | Datasets | Controlled one-change contrasts | Frequency / periodic focus | Classical baselines | Multi-seed |
|---|---|---|---|---|---|
| TFB, BasicTS+ | many, characterised | no (whole models) | no | TFB yes | partly |
| Seeking SOTA, Moretti | argument + examples | Moretti: yes (design dims) | no | demanded | — |
| Toner & Darlow | standard LTSF | theory + linear variants | linear only | closed-form LR | — |
| FITS, FreTS, WFTNet | standard LTSF | own ablations only | yes (proposed models) | no | no |
| **Ours** | 8 standard LTSF | **yes** | **yes** | naive only | **3 seeds, 1,696 runs** |

Our distinct contribution: a controlled, multi-seed, component-level answer for periodic and frequency components, with an exact band decomposition that locates gains by time scale.

## What must be done next (gaps this literature exposes)

1. **Cite and position against Toner & Darlow** (our proposition is their result for the linear case).
2. **Test where representation *can* matter:** identical MLP heads on time vs. frequency inputs (the FreTS question), and band-truncated linear models (the FITS low-pass question), in our harness.
3. **Use dataset characteristics as covariates:** compute TFB features (seasonality strength, ADF stationarity, shifting) or BasicTS+ classes per dataset and relate the cycle / transform gains to them — this turns "helps on Electricity, fails on ETTh2" into a rule.
4. **Add classical baselines** (ETS, ARIMA/VAR, closed-form linear regression) — demanded by Seeking SOTA and TFB.
5. **Add non-periodic data** (e.g. TFB datasets with structural breaks or drift) to test the boundary rather than only describe it.
6. **Replace heuristic selectors with validation-based selection** (FFORMA-style) for the period and the channel-mixing switch.
7. **Level / drift handling**, since level error is 4–63% of MSE in our results.

---

## Corrections to the previous README (`README_original.md`)

- `FITS_...pdf` was a medical-imaging paper (oral epithelial dysplasia); FITS is arXiv **2307.03756**, not 2307.03757. Replaced.
- `Seeking_SOTA_...pdf` was arXiv 2406.18534 ("Towards Compositionality in Concept Learning"); Seeking SOTA is arXiv **2603.15506** (2026, not 2024). Replaced. Both wrong files are in `_wrong_downloads/`.
- TFB: the claimed "10 application domains" and domain-level findings (Energy & Traffic → linear; Nature & Weather → patching; Economics → statistical) are not in the paper. TFB's findings are by dataset characteristics (listed above).
- WFTNet: it does not show "Fourier models fail on Weather"; its Fourier-vs-wavelet ablation is on Electricity vs. ETTh2.
- FFORMA's 42 features are general time-series features (some spectral), not "physical and spectral" features chosen for this purpose.
