# Pre-publication review: "Taking Frequency-Domain Forecasting Apart" (v3)

**Reviewed:** `paper/v3_learnings/main_learnings.tex` at commit `be6c457` (branch `claude/presentation-paper-7596bd`), 2 Dec 2026.
**Method:** I regenerated every table from the raw results, checked every hand-typed number against the tables, read the implementation behind each code-level claim, recomputed the per-cell winners, and checked the 2026 references online.

## Verdict

The paper's numbers can be trusted. All 11 generated tables and `numbers.tex` regenerate **byte-identically** from `results/v2` with `make_tables.py`. The protocol described matches the code. The paper's framing (lessons from an exploratory study, with withdrawn claims) is honest and defensible.

I found **no fabricated or wrong result numbers**. I did find four places where the text claimed more than the data shows, one undisclosed step in the statistics, one wrong citation, and some small inaccuracies. All of these are fixed in this branch. None of them changes a headline conclusion.

## What I verified (holds as written)

| Claim | Evidence |
|---|---|
| Tables and macros come from `results/v2` | Regenerated; byte-identical (`diff` on all 12 files) |
| 1696 runs = 17 trained models × 32 cells × 3 seeds + 2 references × 32 | `runs.csv` row counts per model |
| Parseval split is exact | `parsevalMaxErr` = 4e-16 |
| STFT sees only 320 of 336 steps | `srp26/transforms.py`: 1 + (336−64)//32 = 9 frames, so the last frame ends at step 320 |
| db4 drops 13 coefficients | level-2 db4 on 336 gives 171+89+89 = 349 coefficients, truncated to 336 |
| Period discovery uses the channel-mean training series, FFT peaks and an ACF filter | `models/cyclenet/cyclenet_pro.py:605-609` |
| Periods per dataset (Table 4) | `runs.csv` `periods` column |
| Slow-band FVU ≈ 1 for *every* model on ETTh2/ETTm2/Weather | Recomputed: 0.96–1.09 for all 17 models |
| Six distinct per-cell winners; PatchTST 11, Cyc-Fixed 8, Cyc-MLP-CI 6 | Recomputed from `summary.csv` |
| E5/E3/E6 percentages typed in prose (13.5, 9.3, 20.4, 9.8, ~3, +5) | Match `tab_effects_by_dataset.tex` |
| Saqur et al. (arXiv 2603.15506), Moretti et al. (ICML 2026, PMLR v306), WaveMoE, FreqCycle, FreqLens | All exist with the cited authors and IDs |

## Issues found and fixed in this branch

1. **Overclaim: "extra capacity gains come from the level band"** (abstract (v), E5 found/learned). This is true on Weather (−7.6 of −9.3 points for the MLP). On Solar it is false for PatchTST: −11.6 points in the daily band against −7.4 in level. For the MLP on Solar it is about half (−6.7 level, −6.5 daily). I rewrote all three places to say this.
2. **Overclaim: "choosing the period matters more than adding the term"** (abstract (iii)). The only evidence is Electricity; on the other seven datasets the fixed and automatic periods agree or differ without effect. I limited the claim to datasets with more than one plausible period.
3. **New evidence for the paper's own hybrid-vs-global caveat** (E3). The band split shows that the cycle's gain on Weather is almost all in the level band (−1.5 of −1.7) and on ETTm2 about half is in the level and slow bands. That points to per-channel parameters, not periodicity. Only on Solar, ETTm1 and Traffic is the gain mainly in the daily band. I added this to E3. It strengthens the paper and supports the Moretti framing.
4. **Undisclosed step in the DM test.** In 22 of 1040 tests the rectangular long-run variance was not positive, and the code (`srp26/bench/dm.py:81`) silently switched to a Bartlett kernel with bandwidth 2H. The paper's own simulation shows that this kernel over-rejects (9–13%). Another 18 "tests" compared identical forecasts (p = 1) but were counted in the 1040. **Sensitivity check:** treating all 22 as not significant leaves all 4 significant winners unchanged and moves four paired counts by 1 (SOR-CI>SOR 7→6, Haar>Linear 11→10, STFT<Linear 22→21, rFFT<Linear 3→2). The paper now discloses both, using generated macros.
5. **Winner list incomplete** (E1). It omitted Cyc-Lin-CI's 2 wins and lumped the transform models together. Cyc-Fixed's 2 ETTh1 wins are ties with Cyc-Lin-CI (identical forecasts). Fixed with generated macros.
6. **"1696 runs" described as trained runs** (abstract). 64 of them are untrained references. The abstract now uses the new macro `\nTrainedRuns` = 1632.
7. **Model-family text said all TF models span the same functions as Linear.** This is false for the STFT and db4 as implemented, since both drop input. Corrected.
8. **Electricity 6.5%.** The ratio of the two averages quoted next to it is 6.4%; 6.5% is the mean of the per-horizon changes. Both are now stated.
9. **Wrong citation:** WPMixer was listed as arXiv 2405.01234 (2024). It is AAAI 2025, arXiv 2412.17176. Fixed.
10. **Red `[TODO]` in the rendered PDF** (Further Team Models). Commented out so it doesn't show tomorrow. Restore it when team models are added.

New macros added to `make_tables.py`: `nTrainedRuns`, `winsCycLinCI`, `winsDCT`, `winsrFFT`, `nDMBartlett`, `nDMIdentical`. Every existing number and table is unchanged. The paper compiles with latexmk: 0 errors, no undefined citations.

## Open issues (not fixed; decisions or new runs needed)

**Must do before submission**
- **A1. Check one sentence about Saqur et al. against their PDF.** We say "a classical autoregressive model matches the best deep models on the ETT benchmarks" (Related Work and Lesson 4). I could confirm the abstract, which calls for "robust classical and simple baselines", but not this specific finding. Quote their table or soften the sentence.
- **A2. Supervisor sign-off on the reframing** (TODO.md item 7 is still open).
- **A3. `AGENTS.md` is stale.** It still says CycleNet is "the proposed model" and that DLinear "breaks down on ETTh2". The paper now withdraws the second claim and is no longer a proposed-model paper. Update `AGENTS.md`, or future AI sessions will push the old story back in.

**Reviewers will ask (cheap experiments, ranked by value per GPU-hour)**
1. **Local-parameter control for E3**: Linear plus a per-channel learned bias/level, with no cycle. This directly separates "periodicity" from "hybrid parameters", which is the paper's biggest open confound, and the band evidence in issue 3 suggests the answer. A linear model, so it takes minutes.
2. **Classical baselines**: closed-form ridge on the lookback (Toner & Darlow) plus a per-channel AR/ETS on the 7-channel datasets. Saqur et al. explicitly ask for these. Without them, Lesson 4 criticises our own paper.
3. **Fix STFT (pad or hop so the final frame ends at step 336) and db4 (keep all coefficients, use a 349-dim head) and re-run.** This turns two "no conclusion" rows into evidence for E2.
4. **Period chosen on validation error** instead of spectral peak strength. This tests the E3 lesson directly. Also note that the period search runs on the *raw, unscaled* channel mean, so on Electricity a few high-load channels dominate the choice. That is a plausible reason the daily period won.
5. **PatchTST budget confound**: run it with the shared 30-epoch, tuned-LR recipe, or give Cyc-MLP-CI 100 epochs.
6. **Fourier base**: fit sinusoids by least squares at the discovered periods instead of rFFT bins, which avoids leakage. Re-score on ETTm1 and Solar.
7. Lookback sensitivity (L ∈ {96, 720}) on two datasets.

**Minor**
- Several numbers are still typed by hand in the prose (13.5, 9.3, 20.4, 9.8, "12–23", "+5", the LSD 56.1/4.7 dB, 0.88). I checked all of them, but under the paper's own rule they should become macros.
- `\xmMedAbs` prints "0.000%". Say "identical to three decimals (deterministic kernels)" instead of reporting a percentage.
- FreqCycle is now AAAI 2026 (DOI 10.1609/aaai.v40i33.40042). Moretti et al. is PMLR v306. Update the bib entries.
- The DM tests use seed-averaged losses (already disclosed). A seed-level bootstrap would close this gap.
- Possible venues: an ICML/NeurIPS time-series workshop or a TMLR-style reproducibility/negative-results track. The "withdrawn claims" section is a strength for those venues.

## Q&A preparation for the talk (answers grounded in the results)

- **"So which model is best?"** Under one protocol, none overall. The best model is significantly better than the runner-up in only 4 of 32 cells, and a median of 10 of 17 models are statistically tied with the best.
- **"Does frequency-domain modelling help or not?"** As a change of basis, no: a fixed transform plus a linear head spans the same functions. As a learned cycle, yes but modestly: a median −1.75% vs Linear, significant in 6 of 32 cells. It works where the daily band carries the error (Solar, ETTm1, Traffic) and with the right period (Electricity, weekly: −6.5%).
- **"Why not on ETTh2/Weather?"** 57–78% of the error there is in the level and slow bands, and no model's slow-band FVU drops below about 0.96. It isn't predictable from 336 steps.
- **"Isn't the cycle gain just extra per-channel parameters?"** Possibly in part. On Weather the gain is almost all in the level band. We name this as a confound, and the clean control (Linear plus a per-channel level) is our next experiment.
- **"Why did foundation models do badly?"** They are zero-shot and per channel. TimesFM-2.5 beats a trained Linear in only 7 of 32 cells, but wins Traffic at all 4 horizons.
- **"Are your DM tests valid with overlapping windows?"** We use the rectangular kernel at lag H−1 with the HLN correction. In simulation it holds a 3–7% rejection rate at a nominal 5%, and we apply Holm per family. 22 tests needed a fallback kernel, and removing them changes no winner.
- **"How do you know the numbers are right?"** Every table is generated by one script from the result CSVs and regenerates byte-identically. The ETT grid was re-run on a second machine, and 311 of 312 cells agree within seed spread.

Sources checked online: [WPMixer arXiv 2412.17176](https://arxiv.org/abs/2412.17176v1), [Seeking SOTA arXiv 2603.15506](https://arxiv.org/abs/2603.15506), [Moretti et al. PMLR v306](https://proceedings.mlr.press/v306/moretti26a.html), [WaveMoE arXiv 2604.10544](https://arxiv.org/pdf/2604.10544), [FreqLens arXiv 2602.08768](https://arxiv.org/abs/2602.08768), [FreqCycle AAAI 2026](https://ojs.aaai.org/index.php/AAAI/article/view/40042).
