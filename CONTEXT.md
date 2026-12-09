# CONTEXT.md - the SRP26 study pipeline in one screen

The study runs as six steps. Each step's output is the next step's input. All commands run from the repo root.

| # | Step | Folder (contract) | Writes | Check |
|---|---|---|---|---|
| 01 | Pre-register the grid, select learning rates | [configs/v2](configs/v2/CONTEXT.md) | `configs/v2/jobs_*.jsonl`, `selected_lr.json` | `grid check` reports every cell complete; no LR on a grid edge |
| 02 | Run trained, zero-shot, fine-tuned and DSOF jobs | [srp26/bench](srp26/bench/CONTEXT.md) | `results/v2/<set>/{lrsel,final,foundation,foundation_s1,finetune,dsof}/` | `uv run pytest` passes; `grid check` shows no missing runs |
| 03 | Aggregate runs, cross-machine comparison, DM tests | [results/v2](results/v2/CONTEXT.md) | `results/v2/<set>/*.csv`, `summary.md` | `report --compare local bigmama` agreement within seed spread |
| 04 | Turn results into paper numbers and tables | [paper/v3_learnings](paper/v3_learnings/CONTEXT.md) | `paper/v3_learnings/tables/numbers.tex`, `tables/*.tex` | No number typed by hand in the `.tex` |
| 05 | Write and build the paper | [paper/v3_learnings](paper/v3_learnings/CONTEXT.md) | `main_learnings.pdf` | `latexmk` with 0 errors, 0 undefined references |
| 06 | Deliverables: slides, poster, supervisor report | [slides](paper/slides/CONTEXT.md), [poster](paper/poster/CONTEXT.md), [supervisor](docs/supervisor/CONTEXT.md) | PDFs, drafts | Researcher reads; nothing is sent without their go-ahead |

**Status:** steps 01-03 are finished (cluster stopped 2026-12-06). The incomplete runs are listed in the paper's "Runs that were not completed" paragraph. Steps 04-06 continue. Open items are in [TODO.md](TODO.md).

**Factory (every run):** `_shared/` (framing, protocol, diagnostics, environment), `data_sets/` (checksummed data, `CHECKSUMS.sha256`), `envs/ttm/` (separate env for TTM).
**Product (per run):** `results/v2/`, `paper/v3_learnings/tables/`, the built PDFs.

## Invariants broken on purpose
- **No numbered stage folders (invariant 3).** `configs/v2`, `results/v2`, `data_sets` and `srp26/bench` are hardcoded in `srp26/bench/env.py`, `report.py`, `dm.py`, `make_tables.py`, and in the cluster sync in `bigmama/v2_cluster.py` (remote `~/SRP26_v2`). Renaming them would break the code and the frozen cluster layout. The numbering lives in this table instead.
- **Code shares the tree with the workspace.** `srp26/` and `models/` are a Python package (`pyproject.toml`); `models/` stays because `srp26/bench` imports `models.cyclenet` and `models.dsof_sd`.
