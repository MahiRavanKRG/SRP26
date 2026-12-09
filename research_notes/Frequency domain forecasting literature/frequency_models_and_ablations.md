# Frequency-domain and periodicity-based LTSF models: what their own ablations say about which ingredient helps

Scope note: compiled Dec 2026. Items marked [verified] were checked against the paper's arXiv page/HTML during this session. Items marked [from prior knowledge, not re-verified] are well-known papers whose arXiv IDs and headline claims I am confident in, but whose ablation numbers were not re-read this session; the report writer should treat their specific numbers as unverified. No numbers below should go into the SRP26 paper; they are context only (AGENTS.md section 5.9).

## Inventory (one line per model)

| Model | Venue | Ingredient(s) | Link |
|---|---|---|---|
| FEDformer | ICML 2022 | Fourier/wavelet-enhanced attention, random mode subset, seasonal-trend decomposition | [arXiv 2201.12740](https://arxiv.org/abs/2201.12740) [prior knowledge] |
| FiLM | NeurIPS 2022 | Legendre projection memory + Fourier-enhanced layer with low-rank mode selection | [arXiv 2205.08897](https://arxiv.org/abs/2205.08897) [prior knowledge] |
| DLinear | AAAI 2023 | Linear map + moving-average decomposition (time-domain reference) | [arXiv 2205.13504](https://arxiv.org/abs/2205.13504) [prior knowledge] |
| TimesNet | ICLR 2023 | FFT top-k period discovery, 1D-to-2D reshape, 2D conv | [arXiv 2210.02186](https://arxiv.org/abs/2210.02186) [prior knowledge] |
| FreTS | NeurIPS 2023 | MLPs on real/imag rFFT coefficients (channel and temporal learners) | [arXiv 2311.06184](https://arxiv.org/abs/2311.06184) |
| Koopa | NeurIPS 2023 | Fourier filter splitting time-invariant/time-variant parts, Koopman linear operators | [arXiv 2305.18803](https://arxiv.org/abs/2305.18803) [prior knowledge] |
| FITS | ICLR 2024 | Complex linear layer on low-pass rFFT spectrum (~10k params) | [arXiv 2307.03756](https://arxiv.org/abs/2307.03756) |
| SparseTSF | ICML 2024 | Period-w downsampling, shared linear map across phases | [arXiv 2405.00946](https://arxiv.org/abs/2405.00946) [verified] |
| Fredformer | KDD 2024 | Frequency-bias diagnosis; per-band normalisation + Transformer over frequency patches | [arXiv 2406.09009](https://arxiv.org/abs/2406.09009) [prior knowledge] |
| CycleNet | NeurIPS 2024 | Residual Cycle Forecasting (RCF): learnable per-channel cycle Q in R^(W x D), fixed W | [arXiv 2409.18479](https://arxiv.org/abs/2409.18479) [verified] |
| FilterNet | NeurIPS 2024 | Learnable frequency filters (PaiFilter static, TexFilter input-dependent) | [arXiv 2411.01623](https://arxiv.org/abs/2411.01623) [verified] |
| DiPE-Linear | 2024 preprint | Independent per-frequency linear map + time branch, mixed time/freq loss | [arXiv 2411.17257](https://arxiv.org/abs/2411.17257) |
| WPMixer | AAAI 2025 | Multi-level wavelet decomposition + patch mixer per sub-band | [arXiv 2412.17176](https://arxiv.org/abs/2412.17176) [prior knowledge; ID not re-verified] |
| FreEformer | 2025 preprint | Frequency-enhanced Transformer; Theorem: frequency-domain linear map = sum of circular convolutions | [arXiv 2501.13989](https://arxiv.org/abs/2501.13989) |
| FreDF | ICLR 2025 | Frequency-domain loss (FFT and other orthogonal bases), label-autocorrelation bias argument | [arXiv 2402.02399](https://arxiv.org/abs/2402.02399) [verified] |
| TQNet | ICML 2025 | Periodically shifted learnable query vectors for channel correlation + MLP | [arXiv 2505.12917](https://arxiv.org/abs/2505.12917) / [PMLR](https://proceedings.mlr.press/v267/lin25e.html) |
| FIRE | 2025 preprint | Unified frequency-domain decomposition; addresses drift of FFT bases | [arXiv 2510.10145](https://arxiv.org/abs/2510.10145) |
| FreDN | 2025 preprint | Learnable frequency decomposition; "spectral entanglement" of trend and periodic energy | [arXiv 2511.11817](https://arxiv.org/abs/2511.11817) |
| FRWKV | Dec 2025 preprint | Linear attention on rFFT spectra | [arXiv 2512.07539](https://arxiv.org/abs/2512.07539) |
| FreqLite | 2026 preprint | Spectrum used only to split bands; real-valued time-domain linear head per band | [arXiv 2606.01339](https://arxiv.org/abs/2606.01339) |
| CAMP | Aug 2026 preprint (Choi, Yalavarthi, Schmidt-Thieme) | Per-window adaptive cycle learning (ACL), horizon-guided patch mixer, SWT multi-resolution residual | [arXiv 2608.04051](https://arxiv.org/abs/2608.04051) [verified] |

## Which papers separate "the transform/representation" from "the learnable function class"? Theoretical equivalence results

### Takeaway
The clearest separation is theoretical, not empirical: Toner and Darlow (ICML 2024) prove that FITS, DLinear and related linear models are the same function class as unconstrained linear regression (the DFT is a linear bijection), and FreEformer proves a frequency-domain linear map equals a sum of circular convolutions in time. Most model papers themselves (FreTS, FITS, FilterNet) argue for frequency-domain benefits without controlling for function class; FITS itself concedes it "remains a time domain model".

### Cited Findings
- Toner and Darlow show several popular linear forecasters, including DLinear and FITS, can each be rewritten as unconstrained linear regression over an augmented feature set, with a closed-form least-squares solution; the parametric families are equal "up to choice of data normalisation" — [arXiv 2403.14587](https://arxiv.org/abs/2403.14587); [PMLR v235](https://proceedings.mlr.press/v235/toner24a.html)
- Their existence argument relies on DFT bijectivity: since the FITS complex weight matrix can be any complex matrix, any linear map can be expressed as a FITS model, and vice versa — [arXiv 2403.14587v2 HTML](https://arxiv.org/html/2403.14587v2)
- Empirically, the closed-form least-squares solutions were better forecasters than the trained models in 72% of test settings — [arXiv 2403.14587](https://arxiv.org/abs/2403.14587)
- FITS paper: although FITS interpolates in the frequency domain, it "fundamentally remains a time domain model" — [arXiv 2307.03756v3](https://arxiv.org/html/2307.03756v3)
- Caveat: FITS's low-pass cutoff truncates the spectrum, so a truncated FITS is a constrained (lower-rank / band-limited) linear map rather than the full class; the equivalence concerns the unconstrained case — inference from [Toner and Darlow](https://arxiv.org/abs/2403.14587) and [FITS](https://arxiv.org/abs/2307.03756)
- FreEformer Theorem 1: a linear transformation in the frequency domain is equivalent to a sum of circular convolutions applied to the series and its modulated versions; the authors present the frequency view as computationally simpler, not more expressive — [arXiv 2501.13989](https://arxiv.org/pdf/2501.13989)
- FilterNet invokes the convolution theorem (pointwise multiplication in frequency = circular convolution in time) and claims its filters "can approximately surrogate the linear and attention mappings"; no formal bound is given — [arXiv 2411.01623](https://arxiv.org/html/2411.01623)
- FreTS argues frequency-domain MLPs benefit from a "global view" and "energy compaction" — [arXiv 2311.06184](https://arxiv.org/pdf/2311.06184). Note: an MLP on real/imag parts of a linear transform of the input is still a time-domain MLP whose first layer is pre-multiplied by a fixed matrix, so any gain is from optimisation/inductive bias, not function class (inference; consistent with Toner and Darlow).
- FreqLite (2026) explicitly uses the spectrum only to split bands and forecasts each band with a real-valued linear head in the time domain — [arXiv 2606.01339](https://arxiv.org/pdf/2606.01339)
- FreDF tests multiple orthogonal bases for its loss (Legendre, Fourier, Chebyshev, Laguerre); Legendre and Fourier perform best, which the authors attribute to orthogonality — i.e. the loss-domain benefit is not unique to Fourier — [arXiv 2402.02399v3](https://arxiv.org/html/2402.02399v3)
- A KDD 2025 survey states it is still unclear why frequency transformation enhances time-series analysis and what its limitations are — [arXiv 2302.02173](https://arxiv.org/html/2302.02173v6)

### Inferences
- For linear models, any accuracy difference between "time-domain linear" and "frequency-domain linear" must come from parameterisation constraints (spectral truncation, diagonal/filter structure, weight sharing), initialisation, or optimisation dynamics, not representational power. Papers that claim a frequency-domain linear model "captures more" without matching the constraint are confounded.
- For loss functions (FreDF), unitary-DFT MSE equals time-domain MSE by Parseval; FreDF's gain therefore comes from using a non-squared (L1/MAE-type) per-coefficient loss and/or reweighting, not from the domain per se. (Inference — I did not verify FreDF's exact loss norm this session; the report writer should check before stating.)

### Gaps
- No source found that explicitly addresses whether DFT normalisation (unitary vs not) matters to the linear equivalence; by linearity it should not change the class, but this was not verified in a source.
- I found no paper that runs a single controlled experiment with identical function class across several fixed transforms (rFFT, DCT, DWT, STFT) for LTSF. DCT-based models (e.g. FECAM, [arXiv 2212.01209](https://arxiv.org/abs/2212.01209), prior knowledge, not re-verified) and STFT-based LTSF models were not verified this session.

## Which papers explicitly test learned/explicit periodic states and period choice; what happens with wrong periods or non-periodic data?

### Takeaway
CycleNet and SparseTSF are the two papers that directly test wrong period lengths: in CycleNet a wrong W makes RCF collapse to roughly the no-RCF baseline; in SparseTSF performance declines only mildly away from w=24 on ETTh1. CAMP (2026) replaces fixed W with per-window FFT cycle detection and shows CycleNet's RecurrentCycle is worse inside its architecture, but runs no wrong-period or non-periodic test. All three state in their limitations that unstable, multiple, very long, or absent periods are a problem, but none tests on a non-periodic dataset.

### Cited Findings
CycleNet (NeurIPS 2024) [verified]
- RCF ablation at H=96: Linear on Electricity 0.197 -> 0.141 MSE (28.6%); Linear on Traffic 0.645 -> 0.480 (25.6%); MLP on Electricity 0.175 -> 0.136 (22.2%) — [arXiv 2409.18479](https://arxiv.org/html/2409.18479)
- RCF does not help strong backbones uniformly: PatchTST on Traffic 0.436 -> 0.438 (-0.5%), iTransformer on Traffic 0.395 -> 0.415 (-5.1%) MSE (MAE drops) — [arXiv 2409.18479](https://arxiv.org/html/2409.18479)
- Wrong cycle length (Table 6, H=96): Electricity correct W=168 gives 0.142, wrong W (144/96/24) gives 0.195-0.196 vs 0.197 without RCF; Traffic correct 0.480, wrong 0.617-0.618 vs 0.645; ETTh1 correct W=24 0.377, wrong 0.383-0.395 vs 0.384 without RCF. Authors: with incorrect W, performance is "almost the same as when RCF is not used at all" — [arXiv 2409.18479](https://arxiv.org/html/2409.18479)
- Note on ETTh1: some wrong W values (up to 0.395) are worse than no RCF (0.384), so wrong periods can slightly hurt, not only be neutral — same source (inference from the table values).
- At L=336 with Linear backbone, RCF gives no gain on Weather (0.245 vs 0.245) and only small gains on ETTm2 (0.266 vs 0.269) and ETTh2 (0.451 vs 0.460) — [arXiv 2409.18479](https://arxiv.org/html/2409.18479)
- Per-channel cycles: same W for all channels but distinct learned patterns per channel; authors argue this shows the need to model each channel's periodic pattern separately — [arXiv 2409.18479](https://arxiv.org/html/2409.18479)
- Longer look-backs make the learned cycle smoother, "reducing the reliance on the learned pattern component" (App. C.1) — [arXiv 2409.18479](https://arxiv.org/html/2409.18479)
- Limitations: unsuitable when cycle length varies over time (ECG example), when channels have different cycle lengths (single W), for long cycles (yearly needs decades of data), and with large outliers — [arXiv 2409.18479](https://arxiv.org/html/2409.18479)

SparseTSF (ICML 2024) [verified]
- Period choice on ETTh1 (avg MSE): w=6 0.405, w=12 0.400, w=24 0.394, w=48 0.402; at H=336 w=48 (0.399) beats w=24 (0.404) — [arXiv 2405.00946](https://arxiv.org/html/2405.00946)
- Very long w (H=720): Weather 0.332 at w=144 vs 0.318 at w=2; ETTm1 0.450 at w=144 vs 0.429 at w=1 — i.e. on these datasets the "correct" long period is worse than nearly no downsampling — [arXiv 2405.00946](https://arxiv.org/html/2405.00946)
- Sparse technique gains vary: Linear avg +4.7%, Transformer +21.4%, GRU +12.4%; but regressions on ETTh2 (Linear H=96 0.257 -> 0.267, -3.9%; Transformer H=192 -1.0%) — [arXiv 2405.00946](https://arxiv.org/html/2405.00946)
- Theorem 3.4 effectiveness result assumes exact periodicity P(t)=P(t+w) — [arXiv 2405.00946](https://arxiv.org/html/2405.00946)
- Limitations: periods >100 give "overly sparse parameter connections"; only one main period; for data "lacking clear periodicity... such as financial data" it "may not be the preferred choice"; main experiments use only four daily-periodic datasets — [arXiv 2405.00946](https://arxiv.org/html/2405.00946)
- Look-back must cover the cycle: Traffic avg 0.635 at L=96 vs 0.405 at L=720, attributed to L=96 not covering the weekly cycle — [arXiv 2405.00946](https://arxiv.org/html/2405.00946)

CAMP (arXiv Aug 2026; Choi, Yalavarthi, Schmidt-Thieme) [verified]
- Adaptive Cycle Learning detects dominant frequencies separately per input window, without predefined cycle length — [arXiv 2608.04051](https://arxiv.org/abs/2608.04051)
- Ablation (avg MSE): removing ACL raises MSE on all seven datasets (e.g. Traffic 0.405 -> 0.425, ETTh2 0.309 -> 0.320); swapping ACL for CycleNet's RecurrentCycle is worse on all seven (ETTh2 0.318, Traffic 0.432); each variant independently tuned — [arXiv 2608.04051v1](https://arxiv.org/html/2608.04051v1)
- ACL plugged into CycleNet gives relative MSE improvements of 2.41% (ETTm1), 2.40% (Traffic), 1.28% (Weather) (Table 4) — [arXiv 2608.04051v1](https://arxiv.org/html/2608.04051v1)
- Fig. 1 motivation: median dominant period changes with look-back on Weather and ETTm1, stays near 24 on ETTh1 — [arXiv 2608.04051v1](https://arxiv.org/html/2608.04051v1)
- No wrong-period or non-periodic-data experiment; conclusion concedes FFT cycle estimation "may be less reliable for short or weakly periodic inputs" — [arXiv 2608.04051v1](https://arxiv.org/html/2608.04051v1)

Other periodic-state models
- TQNet uses periodically shifted learnable vectors as attention queries (a periodic-state idea from the CycleNet authors' group); ablations compare global vs per-sample query/key designs, concluding combining global and local correlations helps, best on datasets with >100 variables — [arXiv 2505.12917](https://arxiv.org/html/2505.12917v2)
- TimesNet discovers top-k periods via FFT amplitude per batch and reshapes to 2D [prior knowledge, not re-verified] — [arXiv 2210.02186](https://arxiv.org/abs/2210.02186)
- Koopa separates time-invariant and time-variant components with a Fourier filter and fits Koopman linear operators [prior knowledge, not re-verified] — [arXiv 2305.18803](https://arxiv.org/abs/2305.18803)

### Inferences
- Explicit periodic states act as a "correct-or-nothing" prior: with the right period they help most for weak backbones (Linear/MLP) on strongly periodic, multi-channel data (Electricity, Traffic); with the wrong period they revert to (or slightly below) the backbone. Gains shrink with stronger backbones and longer look-backs.
- Period choice evidence is confined to ETTh1/Electricity/Traffic/Weather/ETTm1; nobody tests the periodic-state ingredient on a genuinely aperiodic dataset (e.g. Exchange) in these papers.

### Gaps
- CycleNet's Table 6 only covers H=96; no multi-horizon wrong-W study found.
- CAMP does not compare per-window ACL against a dataset-level ACF/FFT period selector (the closest is RecurrentCycle with fixed W), so "per-window detection" vs "automatic dataset-level detection" is not separated.
- TQNet ablation numbers were not extracted.

## Which papers report failure cases or datasets where frequency modeling did not help?

### Takeaway
Failure cases are reported mostly incidentally: Traffic is the recurrent weak spot for linear/periodic/frequency models (CycleNet, SparseTSF, FilterNet, CAMP all lose there to channel-mixing models like iTransformer, PatchTST or SRSNet); ETTh2 and Weather show small or negative gains for periodic ingredients; Exchange is rarely tested. Recent work attributes failures to non-stationarity ("spectral entanglement") and to benchmark selection favouring periodic data.

### Cited Findings
- CycleNet: Traffic is the main weak spot (CycleNet/Linear 0.485 vs iTransformer 0.428 MSE, L=96), attributed to missing inter-channel modelling and outliers; RCF gives no gain on Weather and small gains on ETTh2/ETTm2 at L=336 — [arXiv 2409.18479](https://arxiv.org/html/2409.18479)
- SparseTSF: trails PatchTST on all Traffic horizons and on Electricity H=96; after a code-bug fix (App. D.1) ETTh2 H=96 is 0.294 vs FITS 0.272; sparse technique regresses on ETTh2 for Linear H=96 — [arXiv 2405.00946](https://arxiv.org/html/2405.00946)
- FilterNet: iTransformer best on Traffic (H=96 TexFilter 0.430 vs 0.395); FITS beats PaiFilter on Exchange H=720 (0.828 vs 0.840); at L=336, PatchTST edges PaiFilter on Electricity H=96 (0.130 vs 0.132). FilterNet claims 95% significance but describes no test procedure; it also states complexity O(log L), which conflicts with the usual O(L log L) for FFT — [arXiv 2411.01623](https://arxiv.org/html/2411.01623)
- CAMP: not best on Traffic (SRSNet MSE 0.392 vs 0.405; PatchTST MAE 0.266 vs 0.277); on PEMS loses some settings to iTransformer and SCINet and to CycleNet/Linear on PEMS03 H=96 (0.182 vs 0.187); authors hypothesise dense channel mixing is less suitable for highly multivariate data — [arXiv 2608.04051v1](https://arxiv.org/html/2608.04051v1)
- CycleNet RCF hurts iTransformer on Traffic by 5.1% MSE — [arXiv 2409.18479](https://arxiv.org/html/2409.18479)
- FreDN: frequency methods on non-stationary real series suffer "spectral entanglement" (trend and periodic energy overlap) and heavy complex-valued computation — [arXiv 2511.11817](https://arxiv.org/html/2511.11817)
- FIRE motivates its design by concept drift in FFT bases (new frequency bases appear over time) — [arXiv 2510.10145](https://arxiv.org/html/2510.10145v1)
- Fredformer argues models exhibit frequency bias, over-fitting high-energy (mostly low-frequency) components and under-learning low-energy ones [prior knowledge, not re-verified] — [arXiv 2406.09009](https://arxiv.org/abs/2406.09009)
- FreDF reports no dataset/backbone where it hurt in the parts read; adding the time-domain loss to the frequency loss gives only small improvements; optimal alpha usually near but below 1 (e.g. 0.8 on ETTh1); main benchmark uses L=96 with iTransformer as main backbone — [arXiv 2402.02399v3](https://arxiv.org/html/2402.02399v3)
- Benchmark critique: a 2026 preprint "Seeking SOTA: Time-Series Forecasting Must Adopt Taxonomy-Specific Evaluation" argues standard LTSF benchmarks are dominated by strong persistent periodicity, so gains may reflect benchmark selection — reported via search summary; exact arXiv ID not confirmed this session (a candidate surfaced as arxiv.org/pdf/2603.15506 but the title mapping was not verified).
- A Nov 2025 preprint proposes "spectral predictability" Omega (frequency-domain concentration) and reports foundation models beat lightweight task-trained baselines when Omega is high, with the advantage vanishing as Omega falls — reported via search summary; the arXiv ID was not confirmed (a candidate surfaced as arxiv.org/pdf/2511.08884).

### Inferences
- The pattern across papers: frequency/periodic ingredients help most on strongly periodic, stable data (Electricity, Traffic for weak backbones, ETTh1) and least on ETTh2, Weather, Exchange; on Traffic the bottleneck is channel interaction, not frequency representation.
- Failures are rarely the focus; they surface in "Imp." rows, appendices, or bug-fix errata, and the main-table lookback (often L=96) differs from the setting where linear models are strongest (L=336/720), which can inflate apparent frequency gains.

### Gaps
- No paper found that targets Exchange or a non-stationary dataset to test when frequency ingredients fail systematically.
- ETTh2 behaviour (wrong/weak period) is reported only as small numbers in tables; no paper analyses why.

## Do any of these papers use a single shared protocol across many frequency ingredients, significance tests, or per-frequency-band error diagnostics?

### Takeaway
None of the model papers checked uses one controlled protocol to compare many frequency ingredients; lookbacks differ (L=96 main tables in CycleNet/FilterNet/FreDF; L in {96,336,512} best-of in CAMP), ablations are within-architecture, and significance testing is absent or undocumented. Per-frequency-band error is shown only qualitatively (FreDF plots); no paper found reports an exact band decomposition of MSE.

### Cited Findings
- CAMP: look-back chosen per model/dataset/horizon from {96, 336, 512}, three seeds, means reported, no significance tests, no per-frequency diagnostics; not stated whether baselines got the same look-back search — [arXiv 2608.04051v1](https://arxiv.org/html/2608.04051v1)
- CycleNet main results at L=96, STD comparison at L=336, longer look-backs in Table 8 — protocols differ across tables — [arXiv 2409.18479](https://arxiv.org/html/2409.18479)
- FilterNet: main results at L=96, appendix at L=336; claims 95% significance with no procedure described — [arXiv 2411.01623](https://arxiv.org/html/2411.01623)
- FreDF: high-frequency misses shown only visually; no per-band error metrics — [arXiv 2402.02399v3](https://arxiv.org/html/2402.02399v3)
- Toner and Darlow compare trained linear models to closed-form OLS across 72 settings in one protocol — the closest to a controlled comparison, but limited to linear models — [arXiv 2403.14587](https://arxiv.org/abs/2403.14587)
- A 2025 survey of frequency-domain time-series analysis lists open challenges and benchmarks — [arXiv 2504.07099](https://arxiv.org/html/2504.07099v4)

### Inferences
- A study that (a) fixes L, splits and LR selection across transforms, periodic states, channel mixing and nonlinearity, (b) uses Diebold-Mariano tests on per-window errors, and (c) decomposes MSE into physically defined frequency bands would fill a gap not covered by any paper checked here.

### Gaps
- Not checked this session: WPMixer, Fredformer, FEDformer, FiLM, FreTS, TimesNet, Koopa ablation tables (claims above are from prior knowledge). Amplifier (AAAI 2025), TimeKAN and SRSNet appear as CAMP baselines but were not verified; links omitted for that reason.
- FreDF appendices (PatchTST backbone, varying input length) and the last ~15% of the FreDF and CycleNet HTML were not read.
