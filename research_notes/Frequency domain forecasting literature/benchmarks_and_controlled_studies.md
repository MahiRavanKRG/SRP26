# Benchmarks, controlled-comparison studies and position papers on evaluation in long-term MTS forecasting

Scope note: compiled 2026-12-06. Details marked "(abstract only)" come from arXiv abstract pages; the rest come from the HTML full text. Some full texts were truncated during retrieval (noted where it matters). Nothing here was taken from the SRP26 repository.

## Q1. Which studies vary architectural ingredients in isolation under a fixed protocol, and what did they find?

### Takeaway
Three studies come closest to a "one ingredient at a time, one protocol" design. Moretti et al. (ICML 2026) swaps temporal and spatial operators, local embeddings and covariates inside fixed reference pipelines. TimeRecipe (Zhao et al. 2025/26) enumerates a combinatorial module space: instance norm, decomposition, five embedding types including Frequency, MLP/Transformer/RNN, and temporal vs. feature fusion. Li et al. (2023/26) isolate affine mapping, RevIN and lookback. Large benchmarks (TFB, BasicTS+, TSLib, GIFT-Eval, ProbTS, fev-bench) fix the protocol but compare whole models, not ingredients. They link model families to dataset characteristics only after the fact.

### Cited findings

**Moretti, Marisca, Alippi, Cini, "Position: Current Benchmarking Hinders Real Progress in Deep Learning for Time Series Forecasting", ICML 2026 (PMLR 306); arXiv v1 title "What Matters in Deep Learning for Time Series Forecasting?"**
- Main claim: differences usually treated as implementation details can matter more than the choice of sequence-modeling layer. Current benchmarking ignores core design dimensions and how they interact. — [PMLR](https://proceedings.mlr.press/v306/moretti26a.html); [arXiv 2512.22702](https://arxiv.org/html/2512.22702v1)
- Held fixed: Electricity, Weather, Traffic, Solar; horizon 96 only; 70/10/20 split; MSE/MAE on scaled data; 3 seeds (mean ± std); standardized inputs; RevIN inside the reference architectures (not varied); hidden size tuned over 32–256; identical settings on both sides of each comparison. Lookback is 96 in the main experiments and 336 for the temporal-operator table (except Solar). — [arXiv 2512.22702](https://arxiv.org/html/2512.22702v1)
- What is varied: global vs. local parameters (local embeddings on/off for Transformer, Crossformer, TimeMixer, iTransformer); covariates on/off; temporal operator (MLP, RNN, TCN, Transformer, Pyraformer-style attention vs. DLinear, PatchTST, TimeMixer) in a shared pipeline; spatial processing (e.g. iTransformer's channel attention replaced by a feed-forward layer). — [arXiv 2512.22702](https://arxiv.org/html/2512.22702v1)
- Findings (MSE, H=96):
  - Toggling local embeddings shifts results noticeably (Transformer on Traffic 0.417 to 0.392; iTransformer on Traffic 0.435 to 0.409).
  - Removing covariates hurts iTransformer (Traffic 0.409 to 0.444). Adding them helps PatchTST (Traffic 0.383 to 0.355).
  - No temporal operator wins everywhere; simple MLP and TCN are competitive (Electricity: PatchTST 0.125 vs. MLP 0.129). A local OLS linear model is among the best on Weather (0.144 vs. 0.174 for the global one).
  - Replacing iTransformer's spatial attention with a feed-forward layer gives equal or better MSE (Solar 0.208 to 0.194). — [arXiv 2512.22702](https://arxiv.org/html/2512.22702v1)
- Proposal: an auxiliary "forecasting model card" with these fields:
  - input window
  - transductive vs. inductive
  - missing-data handling
  - D1 global/local/hybrid
  - D2 preprocessing and exogenous variables
  - D3 temporal operators and their complexity
  - D4 spatial processing — [arXiv 2512.22702](https://arxiv.org/html/2512.22702v1); [ICML slides](https://icml.cc/media/icml-2026/Slides/67106.pdf)
- No significance tests appear in the main text; results are mean ± std over 3 seeds. Frequency-domain components are not discussed in the part retrieved (Appendix D onward was not read). — [arXiv 2512.22702](https://arxiv.org/html/2512.22702v1)

**Zhao, Ni, Xu, Liu, Jin, Prakash, "TimeRecipe: A Time-Series Forecasting Recipe via Benchmarking Module Level Effectiveness", arXiv 2506.06482 (v3, Mar 2026; no venue listed)**
- Module space:
  - pre-processing: Instance Normalization on/off, Series Decomposition on/off
  - embedding: Token, Patch, Invert, **Frequency** (rFFT in, irFFT replacing the projection), or none
  - feed-forward: MLP, Transformer, RNN
  - fusion: temporal or feature (channel independence is implicit in some combinations)
  - This gives over 100 architecture types and over 10,000 experiments. — [arXiv 2506.06482](https://arxiv.org/html/2506.06482)
- Held fixed: TSLib default training settings and a unified learning rate; architectural hyperparameters (hidden dim, layers, patch length) are tuned. 4 seeds. Datasets: ETT, ILI, ECL, Weather, Exchange, PEMS03/04/07/08, M4. Exact lookbacks were not visible in the retrieved text. — [arXiv 2506.06482](https://arxiv.org/html/2506.06482)
- Findings:
  - Instance norm generally helps on LTSF data but hurts on PEMS; it is most useful under large shift or low seasonality.
  - Decomposition helps in multivariate settings with low shift.
  - Patch embedding is favored when trend is high; Invert when there are many highly correlated features.
  - RNNs suit low horizon/lookback ratios.
  - The best searched configuration beats the best existing model in 92 of 102 scenarios (mean gain 5.4%, p = 0.0069). — [arXiv 2506.06482](https://arxiv.org/html/2506.06482)
- Module-vs-data-condition links are tested with t-tests (p ≤ 0.05). Data characteristics (trend, seasonality, stationarity, shift, transition, correlation) follow TFB. **No significant finding specific to the Frequency embedding** appears in the retrieved results table (Appendix C.1 was truncated). — [arXiv 2506.06482](https://arxiv.org/html/2506.06482)

**Li, Qi, Li, Xu, "Revisiting Long-term Time Series Forecasting: An Investigation on Linear Mapping", arXiv 2305.10721 (2023; journal version 2026)**
- Isolates affine mapping, RevIN, lookback and periodicity (simulated and real signals).
- Findings:
  - Different models learn similar input-to-output transition matrices, and a single affine layer explains much of benchmark performance.
  - Affine maps capture periodic signals well but struggle with non-periodic signals and with channels that have different periods.
  - RevIN helps on trends by making them behave more like periodic patterns.
  - Longer lookback helps on multi-channel data with differing periods. — [arXiv 2305.10721](https://arxiv.org/abs/2305.10721)

**Channel independence vs. dependence, isolated**
- Han, Ye, Zhan (arXiv 2304.05206): CI-trained models often beat CD-trained ones. They explain this as a capacity (CD) vs. robustness-under-drift (CI) trade-off and propose PRReg (predict residuals with regularization). (abstract only) — [arXiv 2304.05206](https://arxiv.org/abs/2304.05206)
- Abdelmalak, Madhusudhanan, **Choi**, Kloetergens, Yalavarthi, Stubbemann, Schmidt-Thieme, "Channel Dependence, Limited Lookback Windows, and the Simplicity of Datasets: How Biased is Time Series Forecasting?" (arXiv 2502.09683, v3 Feb 2026). (The arXiv page renders the fifth author as "Yalavarit", most likely a typo for Yalavarthi.)
  - Not tuning lookback can reverse rankings between univariate (CI) and multivariate (CD) methods.
  - CI models look SOTA on standard benchmarks mainly because those datasets have weak cross-channel correlation and simple patterns.
  - CD models do significantly better on ODE-generated data with strong cross-channel dependence.
  - Granger causality is suggested as a tool for choosing CI or CD.
  - Note: this ISMLL group (Schmidt-Thieme) includes the SRP26 supervisor. — [arXiv 2502.09683](https://arxiv.org/abs/2502.09683); [HTML](https://arxiv.org/html/2502.09683)
- TFB found that methods modeling channel dependence clearly improve MTS forecasting on strongly correlated datasets. — [TFB, arXiv 2403.20150](https://arxiv.org/html/2403.20150v4)

**Linear models with tuned ingredients**
- Huang, Xu, Darlow, "How Good Can Linear Models Be for Time-Series Forecasting?" (arXiv 2606.27282, Jun 2026). Ridge regression is used as a testbed. Lookback, local normalization, regularization and augmentation are searched on eight benchmarks.
  - The optimal lookback is series-specific and often non-monotonic in horizon.
  - Normalizing over a trailing fraction of the context is almost always preferred.
  - Tuned linear models beat Transformer/MLP/CNN baselines on 6 of 8 benchmarks. — [arXiv 2606.27282](https://arxiv.org/abs/2606.27282)
- Brigato et al. tuned DLinear on Weather at H=96 and cut MSE from 0.198 to 0.168 (about 15%). — [arXiv 2502.14045](https://arxiv.org/html/2502.14045v1)

**Large fixed-protocol benchmarks (whole models, not ingredients)**
- **TFB** (Qiu et al., PVLDB 2024): 21 univariate methods on 8,068 series and 14 MTS methods on 25 datasets.
  - Fixed chronological splits (7:1:2 or 6:2:2).
  - Up to 8 hyperparameter sets per method, starting from the paper's defaults; best result reported.
  - Data characteristics (STL trend/seasonality strength, ADF stationarity, Catch22 correlation, shift, transition).
  - Findings: Transformers do best on marked seasonality, nonlinear patterns and strong channel similarity; linear models do moderately better under strong trend or shift. PatchTST leads on strong seasonality, NLinear on trend/shift. VAR and LR beat recent SOTA on some datasets. No method wins everywhere. — [arXiv 2403.20150](https://arxiv.org/html/2403.20150v4); [code](https://github.com/decisionintelligence/TFB)
- **BasicTS+** (Shao et al., "Exploring Progress in Multivariate Time Series Forecasting: Comprehensive Benchmarking and Heterogeneity Analysis", IEEE TKDE; arXiv 2310.06119): over 45 methods in one pipeline.
  - Z-score inputs; metrics on re-normalized (original-scale) data.
  - LTSF: H=336 with lookback chosen from {96, 192, 336, 720} (best reported); per-dataset grid search.
  - Findings: on stable-pattern datasets, advanced Transformers clearly beat linear models. On drifting or unclear-pattern data (ETT, Exchange), linear models match or beat them, which the authors call an "illusion of progress" from over-reliance on ETT and Exchange. Spatial modules help only on datasets with high spatial indistinguishability. STID and Linear are recommended as baselines. — [arXiv 2310.06119](https://arxiv.org/html/2310.06119v2)
- **TSLib / "Deep Time Series Models: A Comprehensive Survey and Benchmark"** (Wang, Wu, Dong, Liu, Wang, Long, Wang; arXiv 2407.13278): 41 models, 30 datasets, 5 tasks; 16 deep models and 6 foundation models evaluated. Models with particular structures suit particular tasks. (abstract only; protocol details not retrieved) — [arXiv 2407.13278](https://arxiv.org/abs/2407.13278)
- **GIFT-Eval** (Aksu et al., arXiv 2410.10393): a zero-shot benchmark for general/foundation forecasters. 23 datasets, 144k series, 177M points, 7 domains, 10 frequencies; 17 baselines; a separate non-leaking pretraining corpus. (A Salesforce blog cites 28 datasets, apparently an earlier version.) — [arXiv 2410.10393](https://arxiv.org/html/2410.10393v2); [blog](https://www.salesforce.com/blog/gift-eval-time-series-benchmark/)
- **ProbTS** (Zhang, Wen, Zhang, Zheng, Li, Bian; NeurIPS 2024 D&B; arXiv 2310.07446): point vs. distributional forecasting across short and long horizons. Different forecasting needs lead to different data characteristics, which bias method preference. Strengths and weaknesses of conventional methods carry over to foundation models. (abstract only) — [arXiv 2310.07446](https://arxiv.org/abs/2310.07446)
- **fev-bench** (Shchur et al., AWS, arXiv 2509.26468, Sep 2025): 100 tasks from 96 datasets, 46 with covariates.
  - Aggregation by average win rate and by a skill score: 1 − geometric mean of the error ratio to Seasonal Naive, with ratios clipped to [0.01, 100].
  - Paired bootstrap 95% CIs over tasks (1,000 resamples).
  - Failed runs are scored as Seasonal Naive. — [arXiv 2509.26468](https://arxiv.org/html/2509.26468v1)
- **Unified LTSF Benchmark** (Cyranka et al., arXiv 2309.15946; ICLR 2024 submission): argues lookback lengths are not standardized and proposes short/medium/long lookback settings. Highlights LSTM and DeepAR as overlooked baselines and studies robustness to hyperparameters. (search snippet only) — [arXiv 2309.15946](https://arxiv.org/html/2309.15946)
- **Out of domain but methodologically close:** "A Controlled Comparison of Deep Learning Architectures for Multi-Horizon Financial Forecasting" (arXiv 2603.16886) uses Holm-corrected Diebold–Mariano tests. DLinear vs. PatchTST on EUR/USD is not significant. (search snippet only) — [arXiv 2603.16886](https://arxiv.org/html/2603.16886)

### Inferences
- No retrieved study combines everything below in one design:
  - single-ingredient swaps
  - an inductive-bias framing
  - several horizons {96, 192, 336, 720}
  - per-cell learning-rate selection
  - per-window significance tests
  - foundation models scored on the same windows
- Moretti et al. is closest in spirit, but it uses H=96 only, has no significance tests, and has no frequency ingredients. TimeRecipe is closest in combinatorial coverage, but it uses a unified learning rate and reports no frequency-specific result.
- Recurring cross-study pattern: whether a model family wins depends on data characteristics (seasonality strength, trend/shift, cross-channel correlation). This is consistent across TFB, BasicTS+, TimeRecipe and Abdelmalak et al.

### Gaps
- Full Moretti appendix (Appendix D onward) was not read; it may contain further ablations.
- Lookback and horizon values used in TimeRecipe were not visible in the retrieved text.
- TSLib benchmark protocol (lookback, tuning) was not retrieved beyond the abstract.

## Q2. Does any of them isolate frequency-domain ingredients specifically?

### Takeaway
No retrieved benchmark or controlled study isolates frequency-domain ingredients under a fixed protocol with a reported finding. TimeRecipe includes a "Frequency" embedding in its search space, but no significant frequency-specific result was found in the retrieved text. Frequency-model papers rely on self-reported ablations. FreTS itself notes that frequency-domain MLPs are equivalent to global convolutions in time, which bears on whether a fixed transform adds anything beyond reparameterization.

### Cited findings
- TimeRecipe's Frequency embedding (rFFT in, irFFT replacing the linear projection) is described as non-parametric and implemented only with MLPs. It does not appear among the significant module–condition links in the retrieved table. — [arXiv 2506.06482](https://arxiv.org/html/2506.06482)
- FreTS (Yi et al., NeurIPS 2023) states that frequency-domain MLP operations can be viewed as global convolutions in the time domain. — [NeurIPS 2023 paper](https://proceedings.nips.cc/paper_files/paper/2023/file/f1d16af76939f476b5f040fd1398c0a3-Paper-Conference.pdf)
- FreDF-style work (arXiv 2407.12415) reports that removing high-frequency components helps on some datasets and hurts on others. — [arXiv 2407.12415](https://arxiv.org/html/2407.12415v1)
- FRWKV (arXiv 2512.07539) ablates its frequency module against a parameter-matched linear projection, which is a useful control design, and reports a consistent drop without it. This is a self-reported ablation. — [arXiv 2512.07539](https://arxiv.org/html/2512.07539)
- Li et al. show that affine maps already capture periodic structure well, which limits how much headroom a fixed spectral transform can add for linear models. — [arXiv 2305.10721](https://arxiv.org/abs/2305.10721)
- Seeking SOTA argues that the standard LTSF datasets are dominated by strong, persistent periodicities that simple linear and statistical models capture. Any frequency-domain benefit measured on them may therefore reflect benchmark selection. — [arXiv 2603.15506](https://arxiv.org/abs/2603.15506)

### Inferences
- Under a fixed linear map, an orthogonal transform (rFFT, DCT, orthonormal DWT) does not change the function class. Gains can then come only from optimization or regularization effects. This follows from FreTS's equivalence statement plus linear algebra, but none of the retrieved benchmarks tests it empirically under one protocol. A controlled TF-Linear vs. Linear comparison would fill this gap.
- Band-wise error decomposition of all models (e.g. Parseval band MSE) does not appear in any of the retrieved benchmarks.

### Gaps
- I found no benchmark paper reporting a controlled frequency-vs-time ingredient result. A narrower search (FITS, Fredformer, FilterNet replications; critiques of frequency-domain forecasting) was not done within the tool budget.

## Q3. What do they say about lookback choice, hyperparameter tuning, horizon averaging and significance testing?

### Takeaway
- **Lookback:** there is broad agreement that it must be tuned or at least reported, because fixed short windows (e.g. 96) favor some families and can reverse rankings.
- **Tuning:** unified default settings disadvantage baselines; equal, documented budgets are recommended.
- **Horizon and dataset averaging:** this can flip winners, so all horizons should be reported and rank-based summaries preferred.
- **Significance testing:** rare in deep LTSF. Brigato et al. use Friedman and sign tests, TimeRecipe uses t-tests, fev-bench uses bootstrap CIs. Diebold–Mariano tests on stored per-window errors appear in finance applications but not in the retrieved LTSF benchmarks.

### Cited findings

**Lookback**
- Brigato et al. tune input length over 96–720 for every model and recommend treating it as a hyperparameter for every baseline. Fixed short windows can underfit linear models. — [arXiv 2502.14045](https://arxiv.org/html/2502.14045v1)
- Abdelmalak et al.: an untuned lookback can reverse CI-vs-CD rankings; lookback is tuned with Optuna. — [arXiv 2502.09683](https://arxiv.org/abs/2502.09683); [HTML](https://arxiv.org/html/2502.09683)
- TFB searches lookback in {96, 336, 512} for most MTS datasets and {36, 104} for short ones. — [arXiv 2403.20150](https://arxiv.org/html/2403.20150v4)
- BasicTS+ reports the best of {96, 192, 336, 720}. — [arXiv 2310.06119](https://arxiv.org/html/2310.06119v2)
- Huang et al.: the optimal lookback is series-specific and often non-monotonic in horizon. — [arXiv 2606.27282](https://arxiv.org/abs/2606.27282)
- Zeng et al. (DLinear, AAAI 2023) showed that Transformer forecasters did not benefit from longer lookbacks while linear models did. This motivates L=336 as a common setting. (cited from the well-known paper, not re-fetched this session) — [arXiv 2205.13504](https://arxiv.org/abs/2205.13504)

**Hyperparameter tuning**
- Brigato et al.: Optuna with 40 trials (TPE, successive halving), the same budget per model, and final models retrained with 3 seeds. Their tuned results matched or beat the originally reported numbers. Unified settings disadvantage baselines. — [arXiv 2502.14045](https://arxiv.org/html/2502.14045v1)
- TFB caps the search at 8 hyperparameter sets per method. — [arXiv 2403.20150](https://arxiv.org/html/2403.20150v4)
- Moretti et al. argue that implementation details (local embeddings, covariates, preprocessing) can outweigh the choice of architecture. — [PMLR](https://proceedings.mlr.press/v306/moretti26a.html)

**Evaluation artifacts**
- TFB "drop last" bug: dropping the final incomplete test batch makes scores depend on batch size (DLinear 0.4874 at batch size 1 vs. 0.4251 at 512). TFB disables it. — [arXiv 2403.20150](https://arxiv.org/html/2403.20150v4)
- BasicTS+: metrics on normalized data make errors look small; inconsistent pipelines (min-max vs. z-score, masked vs. plain MAE) explain up to 33% discrepancies across papers. — [arXiv 2310.06119](https://arxiv.org/html/2310.06119v2)

**Horizon and dataset averaging, dataset selection**
- Brigato et al.:
  - Dropping one horizon changes the winner (TimeXer, DLinear or iTransformer).
  - Averaging the four ETT datasets raised one model's win rate from 33.3% to 71.4%.
  - Recommendations: report all horizons and prefer rank-based summaries. — [arXiv 2502.14045](https://arxiv.org/html/2502.14045v1)
- Roque, Soares, Cerqueira, Torgo, "Cherry-Picking in Time Series Forecasting" (AAAI 2025): 13 models on 13 datasets. Recent deep models are highly sensitive to dataset selection; classical methods are more robust. Going from 3 to 6 datasets cuts the risk of wrongly naming the best method by about 40%. Seeking SOTA cites Roque et al. as showing that 4 datasets can make 46% of methods look best-in-class. — [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/34224); [arXiv 2412.14435](https://arxiv.org/html/2412.14435v1); [Seeking SOTA](https://arxiv.org/html/2603.15506v2)
- Saqur, Bergmeir, Horvath, Schmidt, Rudzicz, Lyons, "Seeking SOTA: Time-Series Forecasting Must Adopt Taxonomy-Specific Evaluation to Dispel Illusory Gains" (arXiv 2603.15506, v2 Aug 2026):
  - Standard LTSF datasets (ETT×4, Traffic, Electricity, Exchange, Weather, ILI) have strong persistent periodicities.
  - AR(d=0) and Auto-AR reach ETTh1 MSE 0.357–0.358 at H=96, on par with the best deep entries (about 0.359–0.363). On ETTm2, AR scores 0.163 vs. 0.158 for the best deep entry.
  - The paper criticizes reporting averaged MSE/MAE with per-horizon results hidden in appendices.
  - It calls for seasonal naive, ARIMA and ETS as mandatory baselines, stating the target functional of each metric, versioned splits, and living benchmarks (e.g. GIFT-Eval, Impermanent).
  - No DM test appears in the retrieved text. — [arXiv 2603.15506](https://arxiv.org/abs/2603.15506); [HTML v2](https://arxiv.org/html/2603.15506v2)

**Significance testing**
- Brigato et al.: Friedman test across models and datasets (iPatch comparison statistic 1.14, p = 0.95, so no champion). Pairwise sign tests on win counts; only iPatch vs. iTransformer is significant (11 of 14, p = 0.05). — [arXiv 2502.14045](https://arxiv.org/html/2502.14045v1)
- TimeRecipe: t-tests for module–condition links (p ≤ 0.05). — [arXiv 2506.06482](https://arxiv.org/html/2506.06482)
- fev-bench: paired bootstrap CIs over tasks. It prefers these to Nemenyi critical-difference tests, which it calls often overly conservative. A model counts as clearly better only if its pairwise CIs exceed the threshold against every competitor. — [arXiv 2509.26468](https://arxiv.org/html/2509.26468v1)
- TFB, BasicTS+ and Moretti et al. report no formal significance tests in the retrieved text. — [TFB](https://arxiv.org/html/2403.20150v4); [BasicTS+](https://arxiv.org/html/2310.06119v2); [Moretti](https://arxiv.org/html/2512.22702v1)
- Diebold–Mariano usage was found only in finance applications. Example: Holm-corrected DM tests comparing DLinear, PatchTST and ModernTCN, with several top-tier gaps not significant. — [arXiv 2603.16886](https://arxiv.org/html/2603.16886); [preprints.org 202506.2416](https://www.preprints.org/manuscript/202506.2416)
- A 2026 survey describes DM as the standard pairwise test and notes that multi-model comparisons need multiple-comparison control. — [arXiv 2609.13345](https://arxiv.org/pdf/2609.13345)

### Inferences
- Choices that the cited sources support or that are uncommon in the field:
  - A protocol with a fixed L=336 is defensible given BasicTS+ and Zeng et al., but it is open to the Brigato and Abdelmalak critique that lookback should be tuned. Report this as a stated limitation or justify it.
  - Per-cell learning-rate selection is a lighter form of the equal-budget tuning that Brigato et al. call for.
  - Diebold–Mariano tests on per-window errors would be uncommon among deep LTSF benchmarks.
  - Reporting skill against seasonal naive matches fev-bench and Seeking SOTA.
  - Treating cross-cell Wilcoxon tests as descriptive only is consistent with the non-independence concerns raised by Brigato et al.
- Seeking SOTA's periodicity critique implies that results on ETT, Electricity and Traffic say little about non-stationary regimes. This applies to any frequency-ingredient finding obtained on those datasets.

### Gaps
- I found no paper that runs DM tests on the standard LTSF benchmarks (ETT, Weather, Electricity, Traffic).
- The Seeking SOTA HTML was truncated in Appendix B; its taxonomy table (Appendix D.3) and any detailed living-benchmark protocol were not read.
- ProbTS and TSLib findings on lookback and normalization were not retrieved beyond the abstracts.
- Ahead of the talk, check the Moretti ICML camera-ready against the arXiv v1 numbers quoted above, since the camera-ready may differ.
