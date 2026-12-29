# Feature Guide

A page-by-page guide to what EDALens can do. The in-app **About** page has the
same manual with screenshots.

Every control keeps its choice while you are on another page: going to the Report (or any
other page) and back finds the variables, sections and options as you left them. A choice
that no longer fits (a column the newly loaded data does not have) goes back to its default.

To start over, use the sidebar's **↺ Reset plot**: the options of the plot (or Statistics or
Time Series section) shown go back to their defaults, and every other plot keeps its own. **↺ Reset
shared**, beside it, does it for the controls the page's plots have in common: X, Y, Color, facets, Size
and custom orders on Visualization; the variables, frequency, aggregation, rolling window and layout on
Time Series. Neither changes the data or the report.

## 1. Home — load and prepare data

**Loading**
- *Upload CSV* from your computer, or
- *Load from GitHub*: paste a `.csv` link. `github.com/.../blob/...` links are
  converted to `raw.githubusercontent.com` automatically.
- *The first column is the row index*: for files saved with their index (such as
  pandas' `to_csv()`). An unnamed first column becomes `index`; a column with
  repeated or missing labels stays a column. The processed CSV download keeps a
  named index.

**Operation tracking (undo).** Every step is recorded. The checkbox *Enable
Operation Tracking for Undo* shows the history and an *Undo Last Operation*
button, and rebuilds the data by replaying every step from the raw data after
each change, so it is slower on large files. Undoing the only step returns to
the original data. *Reset All* clears the session.

**Errors.** If a step cannot be applied (for example a melt with no value
columns, a date column where nothing parses, or removing rows would leave no
data), the page shows an error and keeps the previous data and history.

**Preprocessing steps** (each has its own *Apply* button):

| Step | What it does |
|---|---|
| Column Selection | Keep only the chosen columns, in their current order |
| Assign Variable Types | Mark columns numeric (non-numbers become NaN) or categorical (cast to text; missing values stay missing) |
| Random Subsampling | Keep 1–100 % of rows (fixed seed 42, reproducible, original row order kept) |
| Melt Data | Reshape wide → long; chosen ID columns stay, the rest become `variable` / `value` |
| Date Feature Engineering | Parse a date column (day-first optional) and add `Year`, `Month`, `Day`, `DayOfWeek`, `Hour`; unparseable dates become missing |

### Data cleaning

Each tool is a step in the operation history, so **Undo** and saved sessions replay it.

| Tool | What it does |
|---|---|
| Rename or index a column | New name (refused if it would duplicate another column); or use the column as the row index (unique, no missing labels), and move the index back to a column |
| Order category labels | Fix the order of a text column's labels: current, A → Z / Z → A (numbers inside labels sort as numbers: item 2 before item 10), most/least frequent, or calendar (months, weekdays), then adjust by hand. Plots start from this order; each plot's Custom Order can still change it |
| Parse a column as dates | Turn date text into a date column (day-first optional); values that are not dates become missing, and the page shows how many |
| Filter rows | Keep a range of a numeric column, a date range, or chosen values of a text column |
| Bin a numeric column | New categorical column of equal-width or quantile bins, ordered from low to high |
| Recode values | Edit a table of labels to fix typos or merge labels (give several the same new value); in browser mode, pick the labels and type their new value |

Then *Preview* the result and *Download Processed Data as CSV*.

## 2. Missing Data Imputation

- Table of missing count and % per column.
- **Remove Rows with Any Missing Values.** Refused if every row has a missing value.
- **Drop mostly-empty columns** above a chosen % of missing values.
- **Impute** the chosen columns. Numeric: KNN (`KNNImputer`, k neighbours,
  default 5, using every numeric column to find similar rows), mean, median,
  zero, interpolation (row order, e.g. time series) or leave missing. Text,
  categorical and boolean: the most frequent value, a "Missing" label, or leave
  missing. All columns are kept in their order. Integer columns that receive
  imputed values become decimal columns. Date and completely empty columns are
  not imputed; the page lists any columns that still have missing values.

## 3. Statistics

| Section | What you get |
|---|---|
| Summary | One row per column: type, missing count and %, unique values; for numbers mean, median, SD, min, max, skew and the outlier count (IQR or z-score); the most common label for text. Duplicate rows are counted, listed and can be removed. **➕ Add table to report** |
| Compare groups | A numeric column across the groups of a categorical one: Welch's t-test (2 groups) or Welch's ANOVA, which do not assume equal variances (**Assume equal variances** gives Student's t-test and the classic one-way ANOVA), or rank-based Mann-Whitney U / Kruskal-Wallis; effect sizes (Cohen's d, rank-biserial r, η², ε²) with small/medium/large labels; with two groups, a positive effect means that the first one is higher, and the result names it. ε² is (H − k + 1)/(n − k). When a test cannot be computed (infinite values, no variation) the result says why; group table and box plot. **Pairwise comparisons** (post-hoc): every pair's difference with simultaneous 90/95/99 % intervals in a forest plot with a zero line and a table; significance follows the adjusted p-value — Games-Howell (means, unequal variances; the default), Tukey HSD (means, equal variances) or Mann-Whitney with Holm-adjusted p-values and Hodges-Lehmann shifts (rank-based). **Assumption checks**: Shapiro-Wilk per group, Levene's test with advice, and a normal QQ plot per group. Two categorical columns: chi-square test of independence with Cramér's V and the contingency table, a heatmap of adjusted residuals (which cells depart from independence), expected counts, and Fisher's exact test for 2 × 2 tables. **Paired measurements**: two conditions of the same patient, student or date; the mean difference with its interval (paired t-test, or a block bootstrap for pairs that follow each other in time) and effect size dz. **Weekdays and weekends**: from a date column, one difference per week (daily means first; at least 4 weekdays and both weekend days), with a bootstrap over blocks of 4 weeks. Both take several columns and draw their intervals and every difference |
| Correlations | Pearson, Spearman or Kendall matrix of chosen numeric columns, the strongest pairs with p-values, and Cramér's V between categorical columns |
| Outliers | Flag values by IQR (k × IQR beyond the quartiles) or z-score (k SD from the mean) in chosen columns; counts per column, flagged rows with the outlying values highlighted, and **Exclude these rows** (a step in the history, so it applies to every page) |
| PCA | Principal components of chosen numeric columns (standardized or only centred; ID-like columns left out by default): scree plot with cumulative variance and the eigenvalue-1 line, variance table with a suggested number of components, biplot of any two PCs (rows colored by a category, variable arrows), variable–component correlation heatmap, and **Add PC1–PCk as columns** (a step in the history, so PCs can be plotted on every page) |
| Distributions | Fit a numeric column (all rows or one group) to distributions you choose. Continuous (maximum likelihood): normal, log-normal, gamma, Weibull, exponential, exponentially modified normal, skew-normal, logistic, Student's t, Laplace, Gumbel, log-logistic, inverse Gaussian, Rayleigh, Pareto, beta, uniform; optionally starting positive ones at 0. Discrete (counts, detected automatically): Poisson, binomial (n adjustable), negative binomial, geometric, discrete uniform, Bernoulli. A ranking by KS statistic, KS p-value, MSE, AIC, BIC or (counts) chi-square goodness-of-fit p-value; plots of the histogram with PDFs (or observed frequencies with PMFs), the empirical vs fitted CDF, and a QQ plot. **Probability calculator**: P(X ≤ a), P(X ≥ a), P(a ≤ X ≤ b) or a quantile under a fitted distribution or one with typed parameters, next to the share of the data, with the area shaded |

## 4. Visualization

Choose a plot type, then map columns to **X, Y, Color, Facet Col, Facet Row, Size**.
By default only sensible column types are offered; tick **Risk It All** in the
sidebar to allow any column in any role.

| Plot | Use it for | Notable options |
|---|---|---|
| bars | A category in X draws vertical bars and in Y horizontal ones. Other side None: its rows are counted (a count plot). Other side numeric: its total, mean, median, min, max or count per category (e.g. monthly kWh). A number alone: one bar, or one per color | Show as counts/values or percent of total, within X or within color; grouped or stacked; value labels; error bars (SD or 95 % CI) for means; dates (datetime or date text) on a time axis, grouped by week, month, quarter or year; the largest bars only (50 at first, for columns with more categories); bars or heatmap |
| boxes | Distribution per group. The number in Y draws vertical boxes and in X horizontal ones; the other side is a category or None (one box, or one per color) | Box or violin, swarm overlay, mean ± CI (68/95/99 %): a point with its error bar on each box (the default with a color or facets) or a line and band across the categories (the default otherwise), colored like and centred on each color's boxes; swarm and mean ± CI also in every facet panel |
| lineplot | Trends across an ordered X (categories, dates or numbers) | Mean/Median/Sum/Min/Max per X step or raw values; date X on a time axis (grouped by week/month/quarter/year); CI or SD as a band or error bars; line style/width by column |
| histogram | One numeric distribution | layer/dodge/stack, count/probability/percent/density, bars/step; **Common Norm** normalizes all colors of a panel together (each color's area is its share) instead of each on its own |
| density 1 | Smoothed 1-D distribution (KDE) | layer/stack, cumulative, Common Norm (each curve's area is its share of the panel), rug (per color, in every facet panel) |
| scatter | Two numerics in layers, or three in 3D | **Shortcuts**: Points, Density (the former density 2) and Trend (the former regression) set the layers in one click. **Points**: symbol by category, size by numeric (min-max enhance), opacity, fade where sparse; can be turned off. **Density** (every row): 2-D histogram (density or counts, all colours together) or contours / filled contours per colour. **Fit** (every row): Polynomial (order 1–3, CI 68/90/95/99 % or no band) and/or LOWESS (smoothing fraction), per colour or one for all rows; a table gives the OLS fit of each panel and colour (n, intercept, slope (SE), r, R², p-value; polynomials: coefficients, R², adjusted R², F-test p-value) and can be added to the report. **Margins**: rug, histogram, density (a smoothed curve per colour), box or violin (the Y marginal defaults to the X choice; the right panel is narrower than the top one is tall, so both read alike on a wide page); with facets, rug ticks in every panel instead. **3D Scatter** adds a Z variable (rotatable; points only; facets are not available in 3D) with optional projections onto the walls |
| catplot | Numeric vs category, every point | strip or swarm |
| missingno | Missing-data structure | matrix, bars, heatmap (nullity correlation), dendrogram |
| pairplot | Scatter matrix with KDE diagonals | — |
| corr / heatmap | A matrix as colours; opens on the correlation matrix (correlation and clustermap open it as shortcuts) | **Shortcuts**: Correlation, Clustered (the former clustermap) and Values. **Show**: Values (observations × variables: pick columns, scale each one, None / Z-score / Min-max, hover shows the original value; variables on Y or X), Correlation (variables × variables, Pearson / Spearman / Kendall), Distance (Euclidean, between variables or between observations; up to 1,000 observations, sampled beyond) or By category (a numeric Y per category of X and observation). **Clusters**: observations in original order, sorted by a column, or clustered (up to 5,000); variables sorted into clusters by Euclidean distance, 1 − r or 1 − |r|; linkage average / complete / single / ward; a dendrogram beside each clustered axis (can be hidden). Any colour scale (Auto: diverging around 0 for correlations and z-scores, Viridis otherwise); numbers in the cells up to 20 variables |
| ridges | Stacked densities by category or column | **Style**: separate panels, or overlapping lines (one panel, each row hides the ones behind it, like the plot of the pulsar CP 1919; up to 400 rows). Overlapping lines can also show the **mean of a column** along X, on one scale for all rows; peak height, space between rows, light lines on black. Falls back to numeric ridges with > 100 categories (400 overlapping) |
| candlestick | Open/high/low/close per X step (prices, or the range of any measure per day, week, month…) | Candles from **one value column** (first, highest, lowest and last value of each step) or from existing Open/High/Low/Close columns; range slider. X text that parses as dates is plotted in date order (Day First option for 05/01/2023-style dates) |
| waterfall | How changes per step add up to a total | Sum or mean of Y per X step, in custom order or date order; optional total bar |

Under every chart, **📄 Prepare PDF** renders that chart as a vector PDF and
offers it for download (needs `kaleido`, see the README). **PDF text and line
size** in the sidebar (**📷 Chart export**) works like seaborn's contexts: paper
(0.8x), notebook (1x), talk (1.5x) and poster (2x) scale axis text, titles,
legends, lines and markers, and the larger ones widen the gaps between panels. The camera icon in a
chart's toolbar saves it as PNG, SVG, JPEG or WebP: pick the format in the
sidebar under **📷 Chart export**. In browser mode only the camera icon is
available.

Series hidden by clicking a chart's legend stay hidden when a control changes and the
chart is redrawn (on Visualization, Statistics and Time Series, per chart, for the
browser tab's session); click the legend entry again to bring one back.

Under the main plot types (bars, boxes, lineplot, histogram, scatter, catplot,
correlation) **🐍 Python code** has an EDALens tab (see below) and a Plotly tab: pandas and
plotly express code that recreates the chart from the processed CSV, with the same columns,
types, settings and category orders; finishing touches EDALens adds (bar labels, step outlines, mean
markers) are noted in comments.

The Statistics and Time Series pages show **🐍 Python code** too, under their
charts and main tables: the `eda.stats` or `eda.ts` call with the options set on
the page (only those that differ from the defaults), with a `.py` download. Time
Series code prepares the series with `eda.ts.prepare`
(date column, day/month order, frequency, aggregation, smoothing). Temporal Profiles
and Heatmap Profiles use the original rows, so those sidebar options are greyed there
and left out of the code.

EDALens code starts **from the raw data**: `df = eda.clean("cars.csv", [...])` reads the file
(or the GitHub link) as the app did and repeats every step of the Load data, Missing Data and
Statistics pages, in order. Put the script next to your file. For data opened from a notebook
the code starts from `raw`, the DataFrame you passed to `edalens.walk` or `edalens.show`. If the
app does not know the file (a session saved by an old version), the code reads the processed CSV.

Catplot and pairplot draw a random sample of 50,000 rows when the data is
larger, so the browser stays responsive, and scatter draws that many points (its
densities and fits use every row); tick **Use all rows** in the sidebar to draw
every row.

Facet Col and Facet Row apply to bars, boxes, lineplot, histogram, both
densities, scatter (2D) and catplot; other plots say so when a facet is set.

Many plots support **custom category order** for X, color and facets — useful for
months, weekdays or ordinal scales. A warning appears when a color/facet column has
more than 50 categories.

Your choices carry over when you switch plot types. X, Y and Color stay when the
new plot accepts them. X and Y that a plot cannot use (for example a text X on a
scatter) come back when you return to a plot that can, instead of being reset.
A custom order belongs to its column, not to a plot: reordering `day` (or leaving
a category out) applies to every plot and role where `day` appears, until new
data is loaded. Lines, bars, boxes and facet panels are drawn in that order.

## 5. Time Series

The page starts from the **Load data page's dataset**, cleaning steps included:
it finds the date column and the date order on its own, and follows later changes
made there. If that dataset has no date column, a message says so and how to add
one (Data Cleaning → *Parse a column as dates*). Sidebar → *Load Data* can also
upload a file or load a GitHub link just for this page.

Only columns whose values read as dates are offered. The date format (DD/MM vs
MM/DD) is preselected from the data: the order that reads more dates and, when
both read all of them, gives evenly spaced dates. It only decides ambiguous dates
such as 05/01/2023; year-first dates (2023-01-05) are read the same either way.
Rows with unparseable dates are dropped (with a hint when the other format would
parse more of them); data is sorted and indexed by date, and repeated dates are
pointed out (combine them with a summarization frequency).

**Sidebar options used by all sections**
- Variable to analyse, or *Use multiple variables* for multi-series views. With several variables, every section that draws them (Visualization, Anomaly Detection, Forecasting, Changepoint Analysis, Trend Analysis) has the same **Show as** choice: tabs (one full chart per variable), one panel per variable (with an optional shared Y axis) or one chart; each variable keeps its color, the choice carries over from section to section, and Decomposition shows each variable in its own tab. Calendar Heatmap draws one variable: there the multiple-variables box is greyed out and the first chosen variable is picked, and the selection comes back on the other sections. Charts run from the first to the last value of the chosen variables (the longest one when several), and each analysis uses only its variable's own dates: a station that stops reporting is not carried forward with its last value.
- Summarization frequency: None, Hourly, Daily, Weekly, Monthly, Quarterly, Yearly — with Mean or Sum.
- Rolling window (0 = no smoothing).

| Section | What you get |
|---|---|
| Time Series Visualization | Line chart(s) in the chosen layout; each variable has a ±1 rolling SD band (of the unsmoothed values) shown by default; one checkbox shows or hides them all, and each has its own legend entry |
| Decomposition & ACF/PACF | Trend/seasonal/residual (statsmodels, adjustable period) or Prophet components; ACF and PACF plots |
| Anomaly Detection | Isolation Forest with adjustable contamination, on the unsmoothed values; by default each point is judged against its local level (a centred rolling median), so the first and last values of a trending series are not flagged. With several variables: each on its own or **jointly** (dates whose combination of values is unusual), one panel per variable or one chart, and a table of the flagged dates |
| Temporal Profiles | Box or line plot by hour, weekday, month, quarter or year; lines show each period's mean (or median, sum…) with its spread: ±1 SD (default) or the average min and max (each day's min and max, averaged; each week's for hour of day on hourly data), as dashed lines or a shaded band, or none |
| Calendar Heatmap | GitHub-style daily calendar, or hourly month grid, each with a choice of colour map |
| Heatmap Profiles | Month×year, hour, weekday, week-of-year heatmaps with mean/median/sum/min/max/std and a choice of colour map |
| Forecasting | Prophet, Holt-Winters (ETS) or SARIMA forecast with a prediction-interval band; anomalies flagged by Isolation Forest on the model's residuals; horizon slider adapts to the frequency |
| Changepoint Analysis | Prophet changepoints, selected by importance percentile (Auto) or a fixed count |

In browser mode, Prophet is a numpy version of its model (`edalens/utils/prophet_lite.py`): same trend, changepoint prior and seasonality, results close to Prophet's.
| Trend Analysis | Any of linear, quadratic and LOWESS trends (a selector; LOWESS with an adjustable span) fitted against time (gaps in the dates count), optionally after **removing seasonality** (month, day of week and/or hour: each value minus its cycle's average, plus the overall average; the chart then shows the adjusted series, and a cycle the data cannot show is skipped with a note), with a table per variable: slope per day and per year, % change over the period, the slope's p-value and R² of each trend. With several variables: one panel per variable or one chart |

## 6. Report

Click **➕ Add to report** under any chart on Visualization or Time Series (or
under a table on Statistics) to save it. The **Report** page collects them in order:

- Edit each chart's title and an optional note; move it up or down, or remove it.
- **📝 Add a text block**: a heading and a paragraph across the page, to split the
  report into sections. Tables (summary statistics, test results) show as tables.
- The HTML page starts with a clickable table of contents; the PDF's first page
  lists the contents. Tables longer than 30 rows show their first 30 in the PDF.
- Choose a 1- or 2-column dashboard and preview it on the page.
- **🌐 Build HTML** downloads a single static page with interactive charts
  (plotly.js embedded for offline use, or loaded from the CDN).
- **📄 Build PDF** writes a contents page and one page per chart (title and note
  on top), scaled by the sidebar's PDF text and line size.
- **🔗 Publish link** serves the page from the app at `?report=<id>`. Published
  pages are saved in `~/.edalens/published` (or `EDALENS_PUBLISH_DIR`) and keep
  working after restarts; the newest 100 are kept.
- **🐍 Python script** downloads a `.py` file that rebuilds the report: each
  chart and table added from the app keeps the edalens call that made it, so the
  script recomputes it from the data; text blocks, titles and notes are written
  in, and the script ends by saving the HTML page. Items without a call (from
  older sessions) are written in as they are. Works in browser mode too.
- **💾 Send to Python** saves the report for `app.report()` when the app was
  started with `edalens.walk(df)` or `edalens.show()`.

The report lives in the browser session: reloading the page starts a new, empty
one. To keep it, save the session (below).

### Saving a session

**💾 Session** in the sidebar (every page) saves one JSON file with the data
(optional), every step from Load data, Missing Data and Statistics, the
Visualization page's plot and mappings, custom category orders and the report.
**Open a session** replays the steps and brings everything back. A session saved
without its data opens after loading the same data.

## 7. Example datasets

From [marsgr6/r-scripts › data/viz_data](https://github.com/marsgr6/r-scripts/tree/master/data/viz_data):

| Dataset | Good for |
|---|---|
| `Tips.csv` | bars, boxes, ridges, histograms, densities, scatter, catplot |
| `Penguins.csv` | missingno, heatmap (clustered correlations), pairplot, scatter with fits |
| `ts_data_precipitation.csv` | time-series bars/lines (keep `FECHA`), numeric ridges and heatmaps, the Time Series page |
