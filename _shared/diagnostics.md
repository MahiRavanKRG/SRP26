# Diagnostics - what is valid and what is retired

Moved verbatim from AGENTS.md §4 on 2026-12-09.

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
