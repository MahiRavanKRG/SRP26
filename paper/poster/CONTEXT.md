# paper/poster - step 06: A3 poster

One job: the poster and its figures.

## Inputs
- Working: `../../results/v2/` (same sources as `make_tables.py`), `../v3_learnings/tables/numbers.tex`
- Reference (every run): `logos/`; Fira Sans fonts from the local MiKTeX install

Do NOT load: the `.aux/.log/.nav/.snm/.toc/.out` build files.

## Process
1. Figures: `uv run python paper/poster/make_poster_figs.py --v2 results/v2` (from the repo root) writes `figures/`.
2. Build: `latexmk -pdf poster.tex` in this folder.

## Outputs
- `figures/*.pdf`, `poster.pdf`

## Check
The poster builds with 0 errors and fits one A3 page.
