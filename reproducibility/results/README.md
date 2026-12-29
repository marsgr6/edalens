# Results

EDALens 0.6.5 from PyPI, 29 December 2026, on an Apple M4 with 16 GB (versions in `environment.csv`).
The computer was about 11% slower that day than for 0.6.4: timed in turn, 0.6.5 took 3% less time than 0.6.4 on average.

| File | What it has |
|---|---|
| `reproducibility_cases.csv` | Each block of code exported by the app, run in a new process and compared with the page (relative tolerance 1e-9) |
| `reproducibility_summary.csv` | The same, counted by page and chart; `reproducibility_app_errors.csv` lists the options that stopped a page (none) |
| `numerical_vs_r.csv`, `numerical_reference.csv` | EDALens against R |
| `numerical_vs_wrapped.csv` | EDALens against direct calls to statsmodels and Prophet |
| `prophet_lite.csv`, `prophet_lite_changepoints.csv` | The simplified Prophet of the browser mode against Prophet |
| `performance.csv` | Median seconds of each function, by number of rows |
| `chart_facts.csv`, `new_year_days.csv` | The numbers the text gives about the figures |
| `tests.txt` | The automated tests |

Limits: the options of the app were changed one at a time, not combined. Only one of the 96 forecast values agrees closely with R: the two programs
can stop at different solutions. The anomalies and the changepoints were not compared with an independent program.
