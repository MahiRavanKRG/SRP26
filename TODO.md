# SRP26 — To-do (written 2026-11-27)

**Deadlines:** poster (A3) + presentation submitted ~**1 Dec 2026** · presentation on **3 Dec 2026**.

## Story (agreed 2026-11-27)
We set out to build a better frequency-domain model (CycleNet-Pro). A controlled, DM-tested re-run showed that on the standard benchmarks most differences between models are noise, and the remaining gains come from a few design choices (period choice, channel mixing, level). This independently confirms two 2026 position papers and adds the mechanism via the exact band decomposition:
- **Seeking SOTA** (Saqur, Bergmeir et al., arXiv 2603.15506): standard LTSF benchmarks are dominated by strong periodicity → gains are illusory; asks for drifting/break datasets and classical baselines.
- **Moretti et al.** (ICML 2026, arXiv 2512.22702): benchmarks don't show which design choice drives performance; design dimensions matter more than the architecture; "forecasting model card".
- Both papers are **cited and used** in the paper, poster and talk. Missing drifting data is **not** to be presented as a limitation.

## Tasks, in order
1. [ ] **Commit the DM-test work** (srp26/bench/dm.py, tests/test_dm.py, results/v2/bigmama/dm_tests.csv, results/v2/dm_size_simulation.csv, paper/v3_learnings changes) — review first.
2. [ ] **Run Exchange-rate (drifting, non-periodic) on Bigmama** in the v2 harness: LR selection + final grid, 3 seeds, all models. Fallback if it doesn't finish: frame the standard benchmarks as deliberately chosen to show what they can/cannot tell you.
3. [ ] **Cite both 2026 papers in the v3 paper** (Related Work + Introduction + Discussion: our findings as empirical confirmation + mechanism).
4. [ ] **Cheap additions both papers ask for:**
   - [ ] closed-form linear regression baseline (Toner & Darlow link)
   - [ ] dataset characteristics (seasonality strength, stationarity, drift) vs. where the cycle helps/hurts
   - [ ] model card table (RevIN, channel independence, period rule, lookback, …)
5. [ ] **A3 poster** (LaTeX, reuse paper tables/numbers) — due ~1 Dec. Ask: is there a department/university template?
6. [ ] **Slides** for 3 Dec (Slides artifact → .pptx/PDF, or .pptx directly), built from the poster content.
7. [ ] **Summary for supervisor Jung Min Choi**: new framing, DM results, this plan — he has not yet signed off on the framing change.

## Later / if time
- [ ] Classical baselines: ETS, ARIMA per channel, VAR (small datasets).
- [ ] Verify Fourier-base level handling on ETTm1/Solar (paper TODO in L9).
- [ ] Confirm `*_ci` == non-CI and `cyclenet_fixed` == `cyclenet_pro_linear_ci` identities are by design.
- [ ] PatchTST training-budget confound; Traffic H720 `cyclenet_pro_linear` unstable seed; TTM only H96; re-verify 2026 arXiv refs (WaveMoE, FreqCycle, FreqLens).
- [ ] Housekeeping: copy `.ai_history/session_log_20261127.md` from this worktree to `D:\uni\SRP26\.ai_history\`; write a log for the 2026-11-22 commits; clean `desktop.ini` files out of `.git/refs`; merge this branch (`claude/project-planning-discussion-2c4bf9`) into `Aaditya`.
