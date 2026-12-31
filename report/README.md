# Report

- `SM26MTECH11003_FOML_Project_Report.pdf`: final report (IEEE conference format, 7 pages including references)
- `latex/`: LaTeX source. `main.tex` is the text; the tables in `tables/` are generated directly from the
  result files by `code/scripts/18_report_tables.py`, and the figures in `figures/` by
  `code/scripts/17_report_figures.py`.

To compile: `pdflatex main.tex` twice inside `latex/` (any TeX Live / MiKTeX installation, or upload the
folder to Overleaf). `IEEEtran.cls` is included.
