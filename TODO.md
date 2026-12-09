# TODO - SRP26 status and open work

Updated 2026-12-09. One home for status: update this file when a task finishes. Pipeline steps are defined in [CONTEXT.md](CONTEXT.md).

## Where things stand
- Steps 01-03 (grid, runs, aggregates) are **finished**. The Bigmama cluster was stopped on 2026-12-06. Backup: `D:/uni/bigmama_backup_20261206/`. Incomplete runs are listed in [docs/supervisor/status_report_20261209.md](docs/supervisor/status_report_20261209.md) §5 and stated in the paper.
- Poster and talk (3 Dec 2026) are done: `paper/poster/`, `paper/slides/`.
- The paper ([paper/v3_learnings](paper/v3_learnings/CONTEXT.md)) covers E1-E9, including the stage-3 results (stride-1 zero-shot, fine-tuning, DSOF on 5 datasets).
- The supervisor has **not** approved the findings-study framing. The status report and email draft are ready in `docs/supervisor/`, not sent.

## Open, in order
1. [ ] **Researcher:** read the supervisor drafts and send them (step 06). An agent does not send them.
2. [ ] **Researcher:** review the stage-3 paper changes (E7-E9, protocol, threats).
3. [ ] **Check citations** in the paper against the PDFs in `papers/` or the publisher page. The literature report tags many claims [A]/[S]/[P], meaning not verified. This includes the 2026 arXiv references (WaveMoE, FreqCycle, FreqLens).
4. [ ] **Independent number check:** recompute a sample of paper numbers from the raw JSONs with a fresh script, not with `make_tables.py`.
5. [ ] **Human code review** of `srp26/bench/dm.py` and `stage3()` in `paper/v3_learnings/make_tables.py`.

## Waiting on the supervisor's answers (status report §8)
- [ ] Framing: findings study, or back to a model-centred paper.
- [ ] Which weaknesses to address: a lookback-sensitivity check; one synthetic or non-periodic dataset. Both are small enough to run locally.
- [ ] The unfinished runs: drop them, or finish on another machine. These are 7 extra models (0/672 finals), partial fine-tuning, DSOF on Electricity, and Chronos-T5 stride-1.
- [ ] Target venue or deadline; public GitHub release of the harness.

## Later / if time
- [ ] Classical baselines (ETS, ARIMA per channel, VAR); a closed-form linear regression baseline.
- [ ] Verify Fourier-base level handling on ETTm1/Solar.
- [ ] Confirm the `*_ci` == non-CI and `cyclenet_fixed` == `cyclenet_pro_linear_ci` identities are by design.
- [ ] PatchTST training-budget confound; unstable Traffic H720 `cyclenet_pro_linear` seed.

## Housekeeping
- [ ] Merge this branch (`claude/presentation-paper-7596bd`) into `Aaditya` so the main checkout gets the ICM layout.
- [ ] Fix the 3 `tests/test_bench_finetune.py` failures (a `packaging` version error in the venv).
- [ ] Update the README cluster section (it still describes `bigmama_deployment`, not `bigmama/v2_cluster.py`).
- [x] `.acl-recovery/`: log deleted and folder git-ignored (commit 96538cf, merged 2026-12-09).
- [ ] Restore the icm-architect skill files in `.claude/skills/` (lost to Drive sync).
- [ ] Clean `desktop.ini` files out of `.git/refs`.
