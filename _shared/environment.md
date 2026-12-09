# Environment - execution standards

Moved verbatim from AGENTS.md §6 on 2026-12-09.

## 6. Environment & Execution Standards

- **Dependencies**: always use `uv` (`uv run python <script>.py`); no raw system Python, no packages installed outside `uv`. torch is pinned to 2.8.0+cu128 (needed for Blackwell GPUs). TTM uses its own env (`envs/ttm`).
- **Cluster**: Bigmama (`master.ismll.de`); hardware and setup in [`docs/bigmama_hardware_and_environment.md`](../docs/bigmama_hardware_and_environment.md).
- **LaTeX**: whenever modifying anything in `paper/`, verify compilation with `pdflatex` or `latexmk`. The document must compile with **0 errors**.
- **Session logs**: maintain `.ai_history/session_log_YYYYMMDD.md`. Log completed steps, major decisions, benchmark results and open items at the end of every work session.
