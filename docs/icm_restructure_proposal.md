# ICM restructure proposal for SRP26

Status: **carried out 2026-12-09** (Phase A and the approved Phase B rows), not yet committed. Deviations from the plan below:
- AGENTS.md §5 was kept as `_shared/protocol.md` (binding summary linking the full spec), not reduced to a bare link.
- **Held, not archived:** root shims `dataloader.py`, `diagnostics.py`, `metrics.py` (imported by `tests/test_srp26_core.py::test_legacy_facade_imports`); `bigmama/run_cluster_job.py` (used in `docs/bigmama_hardware_and_environment.md`); `bigmama/cache_*.py` (model cache helpers).
- **Also archived:** the loose v1 result files in `results/` (`dlinear_*`, `freq_*`, `wavelet_*` JSONs, `results/README.md`, `results/published/`, `results/dsof_sd_summary.md`).
- `.agents/rules/project_rules.md` archived to `_archive/.agents/rules/` on the owner's go-ahead. Still open: `.acl-recovery/`.
- `_tools/links.py` was written new (the skill's copy had vanished from disk).
- Checks after migration: `links.py` pass; pytest 100 passed / 3 failed (same 3 `test_bench_finetune` failures as before the move, a `packaging` version error in the venv); `main_learnings.tex` builds with 0 errors.
Method: icm-architect skill, Restructure mode (inventory → classify → find referrers → propose → approve → migrate).

## 1. What the repo is (the hidden form)

The repo is an **umbrella** over three things that grew together:

| Part | Form | Where it lives now |
|---|---|---|
| The v2 study (protocol → runs → aggregates → tables → paper) | **Pipeline**, already finished (cluster stopped 2026-12-06) | `configs/v2/`, `srp26/bench/`, `bigmama/v2_cluster.py`, `results/v2/`, `paper/v3_learnings/` |
| Talk, poster and supervisor deliverables | Shelf of products built from the pipeline output | `paper/slides/`, `paper/poster/`, `docs/supervisor/` |
| Literature and notes | Shelf (knowledge) | `papers/`, `reports/`, `research_notes/`, parts of `docs/` |

Around these are about 20 legacy areas from before the v2 harness, which `AGENTS.md` already marks as historical.

## 2. Main constraint: folder names are hardcoded

Renaming the live folders into `stages/01_…` would break working code and the frozen cluster layout:

- `srp26/bench/env.py:15-16`: `REPO_ROOT = parents[2]`, `DATA_DIR = REPO_ROOT/"data_sets"`
- `srp26/bench/report.py:17`, `dm.py:258,268`: `results/v2/<set>/…`
- `configs/v2` is read by `run.py`, `grid.py`, `dsof.py`, `foundation.py`, `finetune.py`, `make_tables.py`, `envs/ttm/pyproject.toml`
- `bigmama/v2_cluster.py:63-98`: syncs `srp26 models configs data_sets` to `~/SRP26_v2` and runs `envs/ttm`
- `paper/v3_learnings/make_tables.py` reads `results/v2` and writes `tables/`
- `pyproject.toml`: packages `srp26*` and `models*`

**Recommendation:** keep every live folder where it is. Make the structure ICM by adding catalog and contract files, and move only legacy items with no live referrer into `_archive/`.

This breaks invariant 3 (numbered folders) on purpose. The order lives in the root `CONTEXT.md` instead. The reason will be written there.

## 3. Phase A: additive only (no file moves)

| New or changed file | Role | Content |
|---|---|---|
| `AGENTS.md` (rewrite, ≤60 lines) | Catalog L0 | Identity, routing table "task → folder"; no rules inline |
| `CLAUDE.md` (new, 1 line `@AGENTS.md`) | Pointer | So Claude Code reads the same entry file |
| `CONTEXT.md` (new, root) | Catalog L1 | The study pipeline in one screen: 01 protocol → 02 run → 03 aggregate → 04 tables → 05 paper → 06 deliverables, each with its folder, command and check |
| `_shared/framing.md` | Factory | Current `AGENTS.md` §2–3 (findings-study framing, model families, narrative rules, research question) |
| `_shared/diagnostics.md` | Factory | Current `AGENTS.md` §4 (valid vs retired diagnostics) |
| `_shared/environment.md` | Factory | Current `AGENTS.md` §6 (uv, torch pin, cluster, LaTeX, session logs) |
| (no copy) protocol | Factory | `AGENTS.md` §5 shrinks to a link to `docs/controlled_rerun_protocol.md` (one home per fact) |
| `configs/v2/CONTEXT.md` | Contract 01 | Job lists and `selected_lr.json`; check: LR not on grid edge |
| `srp26/bench/CONTEXT.md` | Contract 02 | Run harness; commands; check: `uv run pytest` |
| `results/v2/CONTEXT.md` | Contract 03 | Layout (`<set>/{lrsel,final,foundation,foundation_s1,finetune,dsof}`), `report.py` / `dm.py` commands, which CSVs are generated |
| `paper/v3_learnings/CONTEXT.md` | Contract 04+05 | `make_tables.py` command; numbers only via `numbers.tex`; check: latexmk 0 errors / 0 undefined |
| `paper/slides/CONTEXT.md`, `paper/poster/CONTEXT.md` | Contract 06 | Inputs and build command |
| `docs/supervisor/CONTEXT.md` | Contract 06 | Status report and email drafts; check: researcher reads before anything is sent |
| `papers/CONTEXT.md` | Shelf catalog | Points to `papers/`, `reports/`, `research_notes/`, `docs/literature_mapping.md` |
| `_tools/links.py` | Tool | Copied from the skill after reading it; checks that links and input paths resolve |

`TODO.md` stays as the single status file. Session logs stay in `.ai_history/` (git-ignored).

## 4. Phase B: archive moves (each needs approval)

Destination `_archive/` keeps the same relative path (e.g. `_archive/cluster/`). Copy, check file count and hash, then remove the original.

| Path | Role | Live referrers found | Proposal |
|---|---|---|---|
| `cluster/` | Dead (v1 runner) | Mentioned in README and docs only | Archive |
| `octpresentation/` | Dead (Oct talk) | README only | Archive |
| `experiment_cyclenet.py`, `experiment_transform_ablation.py` | Dead | Docs; `scripts/run_all_cyclenet_benchmarks.py` | Archive together with `scripts/` |
| `dataloader.py`, `diagnostics.py`, `metrics.py` (root shims) | Dead | Imported only by `cluster/`, `experiment_cyclenet.py`, `scripts/run_three_model_comparison.py` | Archive together with those |
| `scripts/` | Dead (v1 paper scripts) | `bigmama/*` v1 scripts, `bigmama_deployment/*` | Archive, except none is used by v2 |
| `bigmama/` except `v2_cluster.py` | Dead (v1 cluster scripts) | Each other | Archive; keep `v2_cluster.py` and `README.md` |
| `results/cyclenet/`, `results/legacy_cyclenet/`, `results/transform_ablation/`, `results/v2_paper/`, `results/wavelet_ETTh1_*.json`, `results/spectral_benchmark_summary.*` | Dead (historical results) | Docs; `scripts/paper_v2_report.py` | Archive |
| `paper/main.tex`, `paper/main.pdf`, `paper/figures/`, `paper/tables/` | Dead (CycleNet draft, archived per AGENTS.md) | `octpresentation`, `scripts/` only; v3 paper, slides and poster do not use them | Archive |
| `RESEARCH_UPDATE_REPORT.md` | Dead | README, docs | Archive |
| `.agents/rules/project_rules.md` | Dead and **contradicts** AGENTS.md (calls CycleNet-Pro the proposed model, uses retired FVU bands) | Possibly read by another agent tool | Ask owner, then archive |
| `.acl-recovery/` | Dead | None | Ask owner |

**Held (live referrers, stay where they are):**

- `models/`: imported by `srp26/bench/models.py`, `dsof.py`, `foundation.py` and tests.
- `fresh_experiments/models.py`: loaded by `tests/test_bench_extra_models.py` for equivalence tests.
- `bigmama_deployment/remote_exec.py`: imported by `bigmama/v2_cluster.py` and tests.
- `data_sets/`, `envs/ttm/`, `tests/`.

The rest of `fresh_experiments/` and `bigmama_deployment/` could be archived later, once the tests no longer need them.

`docs/` keeps the binding protocol and specs. The planning files (`srp_2month_project_plan.md`, `strategic_alignment_concept.md`, `expert_audit.md` and similar) could be sorted into `_archive/docs/` in a later pass.

## 5. Outside consumers to confirm (nothing in the tree names these)

1. **Cluster:** `~/SRP26_v2` on Bigmama mirrors the live layout. It has stopped, but a future `v2_cluster.py sync` expects the same folders. Phase A and B keep them.
2. **Google Drive sync:** the repo sits in a Drive folder (`desktop.ini` in every folder). Moves will sync to Drive.
3. **Main checkout:** `D:/uni/SRP26` holds `.claude/skills/` and the cluster `.venv`. This proposal runs on the worktree branch and reaches main only by merge.
4. **Overleaf, teammates' copies, or other scripts** that use absolute paths into this repo: unknown, owner to confirm.

## 6. Not proposed

- **No System map (`map/`) for the code.** `srp26/bench` has 15 files; one `CONTEXT.md` answers "what is X". The form's own guidance says to stop there.
- **No new numbered stage folders.** The study is finished; renaming would break code for no new runs.

## 7. Check before Phase B

After Phase A:

- `python -I _tools/links.py` passes.
- `uv run pytest` passes.
- `latexmk` builds `main_learnings.tex` with 0 errors.
- A cold walk test from `AGENTS.md` reaches any task in two reads or fewer.

Phase B is then done one table row at a time, rerunning the same checks.
