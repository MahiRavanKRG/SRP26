# paper/slides - step 06: talk slides (ISMLL template)

One job: the talk decks. `slides.tex` is the story deck, `slides_intro.tex` the intro deck.

## Inputs
- Working: `../v3_learnings/tables/` (tables reused), `../poster/figures/` (figures reused), `team/tablefinal.tex` (the team's table, verbatim), `../../results/v2/bigmama/summary.csv`
- Reference (every run): `ismll-*.cls`, `ismll-*.sty`, `icons/`

Do NOT load: the `.aux/.log/.nav/.snm/.toc/.bcf/.run.xml` build files.

## Process
1. Team table: `uv run python paper/slides/make_team_table.py` (from the repo root) writes `team/tab_team.tex`.
2. Build: `latexmk -pdf slides.tex` and `latexmk -pdf slides_intro.tex` in this folder.

## Outputs
- `slides.pdf`, `slides_intro.pdf`, `team/tab_team.tex`

## Check
Both decks build with 0 errors, and the researcher pages through the PDF.
