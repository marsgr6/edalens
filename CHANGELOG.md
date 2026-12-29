# Changelog

Built from the version tags and the commit history. Dates are those of the tags. Until
1.0, minor versions (0.x) may change the API.

## 0.6.5 (2026-12-29)

- The app opens quickly when the first column is an ID or a date. Bars start on the first column with
  up to 50 categories, an ID shows its 50 largest bars (change it in Plot Configuration, or use
  `eda.viz.bars(..., top=50)`), and more than 400 dates start grouped by week, month, quarter or year.
- Pairplots of more than 1,000 rows are drawn with WebGL, as the scatter plots already were.
- The Load data page writes the CSV to download only when its button is pressed, not on every click.
- Fixed: the daily calendar left out years whose values add up to less than 1, such as negative
  values, and stopped with an error when no year was left.
- Bar labels write values from 10,000 in full (49,990 instead of 4.999e+4), and start hidden with
  more than 100 bars.
- Columns with more than 200 values no longer show a Custom Order list, which froze the browser.

## 0.6.4 (2026-12-28)

- Bars, boxes and violins are vertical or horizontal depending on what X and Y hold, as in seaborn:
  a category in X and a number in Y draws them vertically, and the other way round horizontally,
  with the first category at the top.
  Both menus now offer None, categories and numbers.
- None on one side: a category alone counts its rows, and a number alone draws one bar, box or
  violin (or one per color), vertical from Y and horizontal from X. `eda.viz.bars` no longer needs `x`.
- Clearer messages when X and Y cannot be drawn together.

## 0.6.3 (2026-12-27)

- Fixed: in the overlapping ridges of a `value`, the row labels sat below their lines when the
  curves dip instead of peaking, e.g. humidity by hour. Each label is now where its line
  starts, and lines that start hidden behind another have no label.

## 0.6.2 (2026-12-26)

- Fixed: the seasonal decomposition and its ACF and PACF ignored the summarization frequency and
  always used the values as recorded. With "Monthly" they now use the monthly values, in the app and
  in `eda.ts.decompose`.
- Fixed: the Prophet decomposition of daily or coarser data put part of the level of the series in
  a constant "daily" or "weekly" seasonality, so its trend was too high or too low. It now fits only
  the seasonalities the data can show, and a note says which ones are left out.
- The decomposition says when there are empty periods or too few values, instead of stopping.
- Fixed: fitting distributions to counts showed no curves until they were chosen in "Show in the plots".
  The best three now follow the data until you choose others.
- The two reset buttons of the sidebar are on one row: "↺ Reset plot" and "↺ Reset shared".

## 0.6.1 (2026-12-26)

- New ridge style, "Overlapping lines" (`eda.viz.ridges(..., style="overlap")`): the rows sit close
  together in one panel and hide the ones behind them, like the plot of the pulsar CP 1919. Each row
  is a density or, with `value`, the mean of a column along X.
- Fixed: the ridge plot in separate panels stopped with an error with 27 to 100 rows.
- Forecasting and Changepoint Analysis keep their last result: a click that changes neither the data
  nor the options no longer fits the model again (about 20 seconds with years of hourly data).

## 0.6.0 (2026-12-25)

Python code from the app:

- **The code starts from the raw data** and repeats the cleaning steps, with the new
  `eda.clean(data, steps)`. Before, it read the downloaded CSV, which does not keep types: after
  making numbers categorical, recoding a label to "NA" or "None", ordering categories, binning or
  parsing dates, the code could draw another chart or stop. The Plotly code still reads the
  downloaded CSV, now with its types written in.

Paired comparisons:

- New: `eda.stats.paired` compares two related measurements (before and after, for the same
  patient), or the weekdays and weekends of each week, for one or several columns. The interval is
  that of the paired t-test, or a block bootstrap for differences that follow each other in time.
  In the app: Statistics, Compare groups, "Paired measurements" and "Weekdays and weekends".

Comparing groups:

- **Changed default**: three or more groups are compared with Welch's ANOVA and Games-Howell, which
  do not assume equal variances, as two groups already were. `equal_var=True` ("Assume equal
  variances" in the app) gives the classic one-way ANOVA with Tukey, or Student's t-test for two
  groups, and a note appears if Levene's test disagrees.
- A test that cannot be computed (infinite values, no variation) says so and why. Before, it read
  "no significant difference". `values["significant"]` is then `None`.
- Pairwise comparisons: "Significant" follows the adjusted p-value. Before, the rank-based method
  used its wider interval, so the two could disagree.
- The rank-biserial correlation has the sign of Cohen's d: positive when the first group is higher.
  The result names the higher group.
- Comparing more than 40 groups no longer stops with an error.
- A negative ε² is "negligible", not "medium".

Time series:

- `eda.ts.trend` returns a note when the values around the line are correlated, because the slope's
  p-value is then too small. Before, only the app mentioned it.
- Decomposing long series is much faster: the autocorrelation chart no longer computes lags that it
  does not show.

Charts:

- Columns can have any name. Before, `size` stopped the scatter plot; `value` (the name that Melt
  gives) stopped bars and lines, as did `mean`, `std` and `count` for lines; and `error`, `lower`,
  `upper` and `value` could draw a wrong chart in bars, lines and step histograms.

## 0.5.13 (2026-12-24)

Charts that did not read well, mostly once saved as PDF:

- Violins with a color end at the smallest and largest value of their own group. Before, each one
  was stretched to those of the whole color. Boxes and violins name their axes.
- PDFs and saved HTML reports made in the app have the colors of the screen. Before, lines without a
  color of their own came out black, such as "Observed" and "Forecast". Those two now have fixed,
  different colors in the forecast and changepoint charts.
- PDFs: the title of Trend Analysis no longer covers its legend, a legend under the plot no longer
  covers the axis title, long titles are made smaller instead of cut off, and larger text shows
  fewer axis labels.
- The heatmap of observations no longer cuts off its axis title.

## 0.5.12 (2026-12-24)

- New: "↺ Reset this plot" in the sidebar puts a plot's own options back to their defaults (every
  plot, statistics section and time series section); the other plots keep theirs. "↺ Reset shared
  controls" does the same for the controls plots have in common (variables, color, frequency...).
- Candlestick and waterfall each keep their own "Day First" choice.
- Calendar Heatmap: the variable can be changed again when "Use multiple variables" is ticked. Before,
  the dropdown went back to the first chosen variable.

## 0.5.11 (2026-12-24)

- **Results that change:** the report's Python script prepares a series again when another item
  changed it. Before, a later item could be recomputed with the wrong summarization (for example
  hourly instead of daily values) without a warning.
- The missing-data matrix of a long table (over 5,000 rows) shows the share present in blocks of
  rows. Before, it came out blank for tables of about 76,000 rows.

## 0.5.10 (2026-12-24)

- Docs corrected against the code; added `CITATION.cff`, `CONTRIBUTING.md` and this file.
- CI runs the tests on Python 3.10 to 3.13 and measures coverage.

Fixed, found by comparing EDALens with R and by running the code of every page:

- **Results that change:** the PCA loadings table and heatmap without standardizing now hold
  the variable–component correlations their titles promise. Standardized PCA is unchanged.
- **Results that change:** a distribution fit with a spike on one value (often 0) gets no AIC or
  BIC, with a warning, instead of ranking first.
- **Results that change:** Prophet's prediction bands are the same on every run.
- Catplot draws a Size column, on one scale for the whole chart, and a faceted swarm names its categories.
- The missing-data heatmap and dendrogram work with pandas 3.
- A rolling window of 1 means no smoothing instead of an error.
- Forecasting and Changepoint Analysis explain when there are too few periods.
- The hourly calendar draws series longer than 68 months.
- The Plotly code of a scatter works when the Size column has missing or negative values.

## 0.5.9 (2026-12-23)

- Time Series code shows `freq` only where it is used; options that do nothing in a
  section are greyed.
- `ts.profiles` and `ts.heatmap_profiles` add a note when `prepare` options do not apply.

## 0.5.8 (2026-12-23)

- Colour maps for the daily calendar and for Heatmap Profiles, in the app and the API.
- An unknown colour scale gives a clear error. The heatmap's menu name is `corr / heatmap`.

## 0.5.7 (2026-12-19)

- Python code under charts and tables on the Statistics and Time Series pages.
- The report downloads as a Python script that rebuilds it.

## 0.5.6 (2026-12-17)

- The heatmap opens on the correlation matrix, and its menu name says so.

## 0.5.5 (2026-12-17)

- One heatmap for values, correlations, distances and categories, with dendrograms and a
  colour scale choice. `viz.correlation` and `viz.clustermap` stay as shortcuts.

## 0.5.4 (2026-12-17)

- Density margins for scatter, and better-balanced margin panels.

## 0.5.3 (2026-12-17)

- Controls keep their choices across pages; chart code downloads as `.py`.
- PDF export: titles, notes and legends no longer overlap.

## 0.5.2 (2026-12-13)

- Trend Analysis can remove seasonality before fitting (`ts.trend(seasonality=...)`).

## 0.5.1 (2026-12-13)

- Temporal Profiles: choice of spread and style. LOWESS trend.
- Fixed: changepoints and the Prophet decomposition use each variable's own dates, with no
  gap filling.
- Series hidden in a legend stay hidden when a control changes.

## 0.5.0 (2026-12-12)

- Scatter in layers: points, densities, fits and margins. `density2d` and `regression`
  become shortcuts for it.
- Data loaded on the Time Series page is kept when visiting other pages.
- Errors in the app show a short message instead of a traceback.

## 0.4.2 (2026-12-08)

- Fixed: browser mode did not ship the analysis modules, so three pages failed.
- Fixed: PDF export of some subplot figures. Added `docs/EXAMPLES.md`.

## 0.4.1 (2026-12-08)

- `edalens[pdf]` installs a Plotly version that works with kaleido 1.x.

## 0.4.0 (2026-12-06)

- **The analysis API:** every analysis as a Python function in `edalens.viz`,
  `edalens.stats` and `edalens.ts`, returning a `Result`. The app calls the same functions.
- `edalens.tools` (registry) and `edalens.interact` (notebook controls).
- Modules can open one plot family or one plot.

## 0.3.4 (2026-12-06)

- The app can open as one module: time series, visualization or statistics.

## 0.3.3 (2026-12-06)

- ±1 SD bands for every Time Series variable.

## 0.3.2 (2026-12-06)

- One "Show as" control (tabs, panels, one chart) across the Time Series sections.

## 0.3.1 (2026-12-05)

- Fixed: anomaly detection flagged the ends of trending series; trends now fit against
  time, so gaps count.

## 0.3.0 (2026-12-02)

- Post-hoc comparisons, assumption checks, PCA, distribution fitting and a probability
  calculator.

## 0.2.2 (2026-11-26)

- Time Series starts from the Load data dataset. Facet overlays, faceted regression, and
  browser mode in its own tab.

## 0.2.1 (2026-11-26)

- A NumPy version of Prophet's model for browser mode. Row index options.

## 0.2.0 (2026-11-25)

- Statistics page, cleaning tools, session files, more imputation methods and Python code
  under the main charts.

## 0.1.10 (2026-11-25)

- Lineplot aggregation and date axis; candlestick weekend gaps. Fixed a crash in
  Changepoint Analysis with several variables.

## 0.1.9 (2026-11-23)

- Fixed the histogram's dodge, layer, stack and step modes.

## 0.1.8 (2026-11-23)

- Clearer bars: counts or an aggregated Y, percentages, error bars and date grouping.

## 0.1.7 (2026-11-05)

- Fixed: box plots with a colour follow the custom category order.

## 0.1.6 (2026-11-05)

- Fixed: plot mappings and category orders are kept across plot types.

## 0.1.5 (2026-11-03)

- Reports: saved charts as an HTML page, a PDF, a link or an `edalens.Report`.

## 0.1.4 (2026-11-03)

- Candlestick and waterfall plots, PDF export, and fixes for year-first dates.

## 0.1.3 (2026-11-01)

- ETS and SARIMA forecasts, with anomalies found on the residuals.

## 0.1.2 (2026-11-01)

- Fixed: Time Series in browser mode and with pandas 3.

## 0.1.1 (2026-10-30)

- Fixed: Load data selections follow new data.

## 0.1.0 (2026-10-29)

- First version on PyPI, as `edalens` (earlier name: EDAViz). Development started in April
  2025 as a Streamlit app.
