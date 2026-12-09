# AGENTS.md - entry and routing for SRP26

**Project:** When does frequency-domain modeling help or fail in lightweight multivariate forecasting? (Student research project, University of Hildesheim, ISMLL. Supervisor: Jung Min Choi. Researcher: Aaditya Chaturvedi.)
**State:** the v2 study is finished. The cluster was stopped on 2026-12-06. The paper is the v3 findings study, a controlled comparison of model ingredients, not a new model. The supervisor has not yet signed off on this framing.

This file only routes. Rules live in `_shared/`; how each folder works lives in its `CONTEXT.md`.

## Read first, every session
1. [_shared/framing.md](_shared/framing.md): ground truth, framing, narrative rules. Binding.
2. The latest session log in `.ai_history/` (git-ignored, main checkout) and [TODO.md](TODO.md).

## Routing

| Task | Go to |
|---|---|
| See the whole pipeline and its order | [CONTEXT.md](CONTEXT.md) |
| Check what a number must satisfy | [_shared/protocol.md](_shared/protocol.md), full spec [docs/controlled_rerun_protocol.md](docs/controlled_rerun_protocol.md) |
| Use or judge a diagnostic | [_shared/diagnostics.md](_shared/diagnostics.md) |
| Run anything (uv, torch, cluster, LaTeX, session logs) | [_shared/environment.md](_shared/environment.md) |
| Job lists, selected learning rates | [configs/v2/CONTEXT.md](configs/v2/CONTEXT.md) |
| Train or evaluate a model; harness code | [srp26/bench/CONTEXT.md](srp26/bench/CONTEXT.md) |
| Read or aggregate results; DM tests | [results/v2/CONTEXT.md](results/v2/CONTEXT.md) |
| Edit the paper or its tables | [paper/v3_learnings/CONTEXT.md](paper/v3_learnings/CONTEXT.md) |
| Slides or poster | [paper/slides/CONTEXT.md](paper/slides/CONTEXT.md), [paper/poster/CONTEXT.md](paper/poster/CONTEXT.md) |
| Supervisor report and emails | [docs/supervisor/CONTEXT.md](docs/supervisor/CONTEXT.md) |
| Literature, notes, specs | [papers/CONTEXT.md](papers/CONTEXT.md) |
| Old code and results (do not cite) | `_archive/` |
| Check that links and contract paths resolve | `uv run --no-sync python -I _tools/links.py` |

## Folder conventions
- Underscore folders are about the workspace: `_shared/` (factory: rules), `_tools/` (scripts), `_archive/` (historical, never cited).
- Live folder names (`configs/v2`, `results/v2`, `data_sets`, `srp26/`, `models/`) are fixed: code and the cluster sync use them. That is why stages are not numbered folders (see [CONTEXT.md](CONTEXT.md)).
- [README.md](README.md) is the human-facing overview.
