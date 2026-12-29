# Comparison with existing tools

Tested on 2026-12-23. **Tested** = a script in `probes/` ran it (output in `results/`);
**source** = read in the tool's code; **docs** = the tool's own documentation. The desktop
programs (jamovi, JASP, iNZight) and Radiant's interface were not opened by hand.

## Python tools

| Criterion | EDALens 0.5.9 | D-Tale 3.23.0 | PyGWalker 0.5.0.5 | Mito 0.2.69 | Lux 0.5.1 | ydata-profiling 4.18.4 | Sweetviz 2.3.3 | AutoViz 0.1.905 |
|---|---|---|---|---|---|---|---|---|
| No-code interface | Yes | Yes | Yes, drag and drop | Yes, spreadsheet | Partly: suggested charts | No, automatic report | No, automatic report | No, automatic charts |
| Exports code that recreates the result | Charts, tests and time series; **not cleaning** [1] | Columns, filters, normality tests, correlations, charts; **not decomposition** [2] | Not in this version; `to_code` is in the unreleased 0.6.0rc0 [3] | Yes, table edits **including cleaning** [4] | Charts only [5] | No | No | No |
| Exported code uses the same functions as the interface | Yes, `edalens` [1] | No, separate pandas/scipy code [2] | n/a | No, pandas code [4] | No, Altair/Matplotlib code | n/a | n/a | n/a |
| Group tests with effect sizes and assumption checks | Yes [1] | No; Shapiro-Wilk and Jarque-Bera for one column [2] | No [6] | No [4] | No [6] | No; ADF and chi-squared [6] | No [6] | No [6] |
| Post-hoc comparisons | Yes [1] | No | No | No | No | No | No | No |
| Time series | Decomposition, anomalies, forecasting, changepoints [1] | Decomposition and filters (STL, HP, BK, CF) [2] | No | No | No | Stationarity, seasonality, gaps, ACF/PACF [7] | No | No |
| Works without a Python server | Yes, browser mode (loads Python from the internet; Prophet is replaced by `prophet_lite`) | No, Flask | Yes, HTML page [3] | Not stated | No, Jupyter widget | Report only | Report only | Charts only |
| Report export | HTML, PDF, Python script | Chart HTML, CSV | HTML, PNG, SVG | Not stated | HTML | HTML, JSON | HTML | PNG, SVG, JPG, HTML |
| Licence | GPL-3.0-or-later | LGPL | Apache-2.0 | AGPL-3.0 | Apache-2.0 | MIT | MIT | Apache-2.0 |
| Last release (UTC) | 2026-12-24 | 2026-12-15 | 2026-12-14 | 2026-07-21 | 2022-02-19 | 2026-04-22 | 2026-04-11 | 2024-06-10 |

## Statistics programs with an interface over R

| Criterion | EDALens 0.5.9 | jamovi (jmv 2.8.0) | JASP 0.99.0 | Radiant (basics 1.6.6, data 1.6.9) | iNZight 4.4.2 |
|---|---|---|---|---|---|
| No-code interface | Yes | Yes | Yes | Yes | Yes |
| Exports code that recreates the result | Python | R, for each analysis; not the data import [8] | R, for each analysis [9] | R, **including data changes** [10] | R, including data changes; no code found in the time series module [11] |
| Exported code uses the same functions as the interface | Yes | Yes, `jmv` [8] | Yes, `jasp*` modules [9] | Yes, `radiant.*` [10] | Yes, `iNZight*` packages [11] |
| Runs outside the program | Yes, PyPI | Yes, CRAN [8] | The code supports it through `jaspSyntax`; not on CRAN, not tested [9] | Yes, CRAN [10] | Packages on CRAN; not tested |
| Effect sizes and assumption checks | Yes | Yes [8] | Effect sizes yes [9] | Not found [10] | Not found [11] |
| Post-hoc comparisons | Yes | Yes, more corrections [8] | Yes [9] | Pairwise t-tests, Bonferroni [10] | Not found |
| Time series | Decomposition, anomalies, forecasting, changepoints | None in `jmv`; add-ons not surveyed | ARIMA, stationarity, spectral, state space; Prophet with changepoints [9] | Not found | Decomposition and forecasting [11] |
| Works without a server | Yes, browser mode | Yes, desktop | Yes, desktop | Yes, local R | Yes, desktop |

## Where other tools are better

- **Cleaning as code:** D-Tale, Mito, Radiant and iNZight write code for data changes. EDALens
  did not in 0.5.9; it does since 0.6.0 (see the updates below).
- **Range of statistics:** jamovi has repeated measures, ANCOVA, MANOVA, regression, factor
  analysis and reliability; JASP adds Bayesian analyses. EDALens has none of these.
- **Free chart building:** PyGWalker's drag and drop.
- **A quick overview with no choices:** ydata-profiling and Sweetviz.
- **Survey designs:** iNZight.
- **Maturity:** all are older than EDALens, which is marked Alpha.

## Evidence

1. `results/edalens.json`; the code each page shows is run and compared in `tests/test_apicode.py`.
2. `results/dtale.json`: the exported code for a new column and a filter gives the same table; the
   answer for STL has no code. Its routes include no group test. Source: `dtale/views.py`, `dtale/timeseries_analysis.py`.
3. `results/pygwalker.json`; <https://github.com/Kanaries/pygwalker> (README and `__version__` on `main`).
4. `results/mito.json`: filling missing values and filtering, then the code gives the same table; list of all its steps.
5. `results/lux.json`; <https://github.com/lux-org/lux>.
6. Source: search of each installed package for the names of common tests and models. Not finding a
   name is weaker evidence than a documented absence.
7. `results/ydata.json`; <https://docs.profiling.ydata.ai/latest/features/time_series_datasets/>.
8. `results/jmv.txt`; <https://jamovi.readthedocs.io/en/latest/usermanual/um_6_jamovi_and_R/>.
9. <https://jasp-stats.org/?p=9266> (generated ANOVA call with effect sizes and Tukey);
   <https://github.com/jasp-stats/jaspTimeSeries>, <https://github.com/jasp-stats/jaspProphet>;
   `runWrappedAnalysis` in <https://github.com/jasp-stats/jaspBase>.
10. `results/radiant.txt`; <https://radiant-rstats.github.io/docs/programming.html>;
    `transform_ui.R` in <https://github.com/radiant-rstats/radiant.data>.
11. <https://inzight.nz/>; <https://github.com/iNZightVIT/iNZight> (1363efc), `Lite` (70e3be1), `inzight-time-series-mod`.

## Notes on fairness

- Lux needs Python 3.10 with pandas 1.4; it fails with current pandas. AutoViz needs pandas 2 and IPython.
  ydata-profiling and AutoViz need `setuptools<81`. The versions used are in `results/versions.txt`.
- Sweetviz failed when a column was named `value`; the shared data uses `score` instead.
- ydata-profiling has a successor on PyPI, `fg-data-profiling` 4.20.0 (2026-09-11), not tested.
- Agreement seen in passing: jamovi and EDALens give the same ANOVA (F = 47.02, η² = 0.284) and pairwise
  differences. Levene's test differs (1.435 and 1.410)
  because jamovi centres on the mean and EDALens on the median (Brown-Forsythe); scipy gives both values.

## Update of 25 December 2026 (for Table 2 of the article)

- **EDALens 0.6.0** exports the cleaning steps as code (`eda.clean`) and compares two paired measurements (`eda.stats.paired`).
- **PyGWalker** 0.5.0.5 is still the newest version on PyPI; its wheel has no `to_code`. It reads databases (`data_parsers/database_parser.py`).
- **Orange** 3.41.0 (wheel read, not run): `orangewidget/io.py` `MatplotlibFormat` saves the drawn points and lines as Matplotlib code;
  `owboxplot.py` has t-tests and ANOVA without effect sizes, and lines that join groups close on the drawing, not a post-hoc test;
  `owsql.py` reads databases. Orange3-Timeseries 0.6.3 has seasonal adjustment, ARIMA and VAR.
- **iNZight:** `iNZightPlots/R/inference.R` (295d172) prints pairwise differences with adjusted intervals and p-values. No effect sizes found.
- **Radiant:** `radiant.basics/R/compare_means.R` (aa8ac24) has `samples = "paired"` and Bonferroni; no effect sizes and no time series found in basics, model, multivariate and data.
- **JASP:** seasonal parts through Prophet and state space models (`jaspProphet`, `jaspTimeSeries`), counted as "in part" for decomposition.
- **jamovi, JASP:** no code for data cleaning found in what was read. "Not found" is weaker than a documented absence.

## Update of 29 December 2026

- **EDALens 0.6.1, 0.6.2, 0.6.4 and 0.6.5:** the probe was run again on each (`results/edalens.json`); the EDALens column of Table 2 does not change. The other tools were not checked again.
