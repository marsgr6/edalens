# EDALens examples

Complete examples you can copy into a notebook or a script. They use two
public datasets from
[marsgr6/r-scripts › data/viz_data](https://github.com/marsgr6/r-scripts/tree/master/data/viz_data):

- **Penguins.csv**: 344 penguins, with species, island and sex (text), bill,
  flipper and body-mass measurements (numbers), and some missing values.
- **ts_data_precipitation.csv**: monthly river flows and precipitation from
  1980 on, with dates like `01-02-1980` (day first) in a `FECHA` column.

Contents:

1. [Install](#1-install)
2. [Load data](#2-load-data)
3. [Open the app on your data](#3-open-the-app-on-your-data)
4. [Charts as Python functions (`eda.viz`)](#4-charts-as-python-functions-edaviz)
5. [Statistics (`eda.stats`)](#5-statistics-edastats)
6. [Time series (`eda.ts`)](#6-time-series-edats)
7. [Working with a `Result`](#7-working-with-a-result)
8. [Reports: HTML and PDF](#8-reports-html-and-pdf)
9. [Notebook controls](#9-notebook-controls)
10. [From the terminal](#10-from-the-terminal)

---

## 1. Install

```bash
pip install edalens
```

Optional extras:

```bash
pip install 'edalens[pdf]'       # PDF export of charts and reports
pip install 'edalens[widgets]'   # notebook controls (eda.interact)
```

`edalens[pdf]` installs kaleido 1.x and plotly 6.1.1 or newer (kaleido 1.x does
not work with plotly 5). kaleido 1.x also needs Google Chrome or Chromium. On a
machine without one (Colab, a server), download a copy once:

```bash
python -c "import kaleido; kaleido.get_chrome_sync()"
```

## 2. Load data

Any pandas DataFrame works. Read a CSV from a file or a URL:

```python
import pandas as pd
import edalens as eda

df = pd.read_csv(
    "https://raw.githubusercontent.com/marsgr6/r-scripts/refs/heads/master/data/viz_data/Penguins.csv"
)
df.head()
```

|   | species | island    | bill_length_mm | bill_depth_mm | flipper_length_mm | body_mass_g | sex    |
|---|---------|-----------|---------------:|--------------:|------------------:|------------:|--------|
| 0 | Adelie  | Torgersen | 39.1           | 18.7          | 181.0             | 3750.0      | Male   |
| 1 | Adelie  | Torgersen | 39.5           | 17.4          | 186.0             | 3800.0      | Female |
| 2 | Adelie  | Torgersen | 40.3           | 18.0          | 195.0             | 3250.0      | Female |

A local file works the same way: `pd.read_csv("my_data.csv")`. Text columns
(here `species`, `island`, `sex`) are used as categories, and number columns as
numbers.

## 3. Open the app on your data

Every call below opens the app with `df` already loaded, so you skip the upload
step.

```python
eda.walk(df)                     # the app inside the notebook cell
eda.show(df)                     # the app in its own browser tab
```

**Only one part of the app** (`module=`). The app opens straight on that page:

```python
eda.walk(df, module="viz")                    # Visualization (plus Load data, Missing data, Report)
eda.walk(df, module="stats")                  # Statistics
eda.walk(df, module="viz.distributions")      # Visualization, distribution plots only
eda.walk(df, module="viz.scatter")            # one plot, with no Plot dropdown
eda.walk(df, module="viz.scatter,histogram")  # a few plots
```

| `module=` | What opens |
|---|---|
| `"viz"` or `"visualization"` | Visualization, with every plot |
| `"stats"` or `"statistics"` | Statistics |
| `"ts"` or `"timeseries"` | The Time Series sections |
| `"viz.comparisons"`, `"viz.distributions"`, `"viz.relationships"`, `"viz.time"`, `"viz.missing"` | One family of plots |
| `"viz.<plot>"`, for example `"viz.histogram"` | One plot (or a comma-separated list) |

**With no server** (`mode="browser"`): Python runs inside the browser (Pyodide).
Use it in Google Colab, JupyterHub or any remote kernel where a local server
cannot be reached. The first start downloads the packages and takes a minute.

```python
eda.walk(df, module="viz", mode="browser")
eda.show(df, module="stats", mode="browser")
```

**Save a standalone page** that anyone can open, with the data inside it:

```python
eda.walk(df, module="viz", mode="browser", display=False).save("penguins_app.html")
```

Open it through a web server, not by double-clicking the file:

```bash
python -m http.server 8611   # then open http://localhost:8611/penguins_app.html
```

**Stop a server** started by `walk()` or `show()` in server mode:

```python
app = eda.walk(df, module="viz")
# ... use the app ...
app.stop()
```

In Google Colab, `eda.run_colab(df)` opens the app through a public tunnel link
(see the README).

## 4. Charts as Python functions (`eda.viz`)

Each plot of the Visualization page is a function: data first, then the same
roles as in the app (`x`, `y`, `color`, `facet_col`, `facet_row`, `size`).
It returns a `Result`; `.figure()` gives the Plotly figure.

```python
import pandas as pd
import edalens as eda

df = pd.read_csv(
    "https://raw.githubusercontent.com/marsgr6/r-scripts/refs/heads/master/data/viz_data/Penguins.csv"
)

# Where are the gaps? (missingno-style matrix)
eda.viz.missing(df).figure().show()

# Counts per species, split by sex
eda.viz.bars(df, x="species", color="sex").figure().show()

# Mean body mass per island and species
eda.viz.bars(df, x="island", y="body_mass_g", agg="mean", color="species").figure().show()

# Flipper length per species and sex, as violins
eda.viz.boxes(df, x="species", y="flipper_length_mm", color="sex", kind="violin").figure().show()

# Only the 10 categories with the most rows
eda.viz.bars(df, x="species", top=10).figure().show()

# Horizontal: put the category in y, and the number (or nothing, to count) in x
eda.viz.bars(df, y="species").figure().show()
eda.viz.boxes(df, x="flipper_length_mm", y="species").figure().show()

# One box of all the values: vertical with y, horizontal with x
eda.viz.boxes(df, x="flipper_length_mm").figure().show()

# Distribution of flipper length per species
eda.viz.histogram(df, x="flipper_length_mm", color="species", stat="density").figure().show()

# Bill length against depth, bubble size by body mass
eda.viz.scatter(
    df, x="bill_length_mm", y="bill_depth_mm", color="species", size="body_mass_g"
).figure().show()

# Every pair of numeric columns
eda.viz.pairplot(df, color="species").figure().show()

# Correlations, with similar variables together and their dendrograms
eda.viz.clustermap(df).figure().show()

# Observations x variables, both axes clustered, with dendrograms
eda.viz.heatmap(df, row_order="cluster", cluster_columns=True).figure().show()

# Euclidean distances between observations, clustered
eda.viz.heatmap(
    df, show="distance", between="observations", row_order="cluster"
).figure().show()
```

**Scatter in layers.** `scatter` draws points, a density, fitted lines and
marginal plots, in any mix. A quadratic fit per species with a 95% confidence
band, over contours, with histograms on the margins:

```python
r = eda.viz.scatter(
    df, x="bill_length_mm", y="bill_depth_mm", color="species",
    density="contours",                    # or "filled", "hist" (a 2D histogram)
    fit="polynomial", order=2, ci=0.95,    # or "lowess", or ("polynomial", "lowess")
    marginal_x="histogram",                # also "rug", "box", "violin"; Y copies X
)
r.figure().show()
r.table("summary")      # n, coefficients, R², adjusted R² and p-value per species
```

Turn the points off for a pure density (`points=False, density="hist"`), fade
them where they are sparse (`fade=True`), or draw one fit for every row with
`per_color=False`. Densities and fits always use every row; only the points are
sampled. `eda.viz.density2d` and `eda.viz.regression` remain as shortcuts for
the same layers:

```python
eda.viz.regression(df, x="bill_length_mm", y="bill_depth_mm", color="species", order=2)
# is scatter(..., fit=("polynomial",), order=2)
eda.viz.density2d(df, x="bill_length_mm", y="bill_depth_mm", kind="kde", scatter=True)
# is scatter(..., density="contours", fade=True)
```

**Order the categories** with `orders=`. Levels you leave out are dropped from
the chart:

```python
eda.viz.boxes(
    df, x="species", y="body_mass_g",
    orders={"species": ["Gentoo", "Chinstrap", "Adelie"]},
).figure().show()
```

**Large data**: plots with one point per row (scatter's points, pairplot,
catplot) draw a random sample of 50,000 rows. Pass `max_rows=None` to use every
row, or `seed=` for a different sample.

All the plots: `bars`, `boxes`, `catplot`, `histogram`, `density`, `ridges`,
`scatter` (with the `density2d` and `regression` shortcuts), `pairplot`,
`correlation`, `clustermap`, `heatmap`, `lineplot`, `candlestick`, `waterfall`
and `missing`. Each one's
docstring lists its options: `help(eda.viz.histogram)`.

**From the app to code.** Under every chart in the app, **🐍 Python code** shows
the `eda.viz` call that recreates it, plus plain Plotly code where there is
some; the Statistics and Time Series pages show their `eda.stats` and `eda.ts`
calls the same way. The code starts from your raw file and repeats your cleaning steps:

```python
df = eda.clean("cars.csv", [
    {"type": "cast_types", "numeric_cols": [], "categorical_cols": ["cylinders"]},
    {"type": "filter_rows", "column": "origin", "values": ["usa", "japan"]},
])
```

Every `Result` from `eda.viz` carries the same call:

```python
r = eda.viz.scatter(df, x="bill_length_mm", y="bill_depth_mm", color="species")
print(r.values["code"])
```

## 5. Statistics (`eda.stats`)

```python
import pandas as pd
import edalens as eda

df = pd.read_csv(
    "https://raw.githubusercontent.com/marsgr6/r-scripts/refs/heads/master/data/viz_data/Penguins.csv"
)

# One row per column: type, missing, unique, mean, median, SD, skew, outliers
eda.stats.summary(df).table("summary")
```

**Do the groups differ?** `compare` picks the test (Welch's ANOVA here, with three
groups), runs post-hoc comparisons and checks the assumptions:

```python
r = eda.stats.compare(df, value="body_mass_g", group="species")
print(r.values["sentence"])
# Welch's ANOVA: statistic = 318, p < 0.001 → a significant difference at α = 0.05.
# Effect size η² = 0.67 (large).

r.table("pairwise")         # Games-Howell comparisons between every pair of species
r.table("assumptions")      # normality (Shapiro-Wilk) and equal variances (Levene)
r.figure("pairwise").show() # confidence intervals of the differences
```

These tests do not assume equal variances; `equal_var=True` gives Student's t-test, the
classic one-way ANOVA and Tukey. Use `test="rank"` for Mann-Whitney or Kruskal-Wallis.

**The same patients, twice?** `paired` compares each one with itself. `levels` sets the order,
first minus second:

```python
r = eda.stats.paired(trial, "score", group="when", pair="patient", levels=("after", "before"))
r.table("summary")          # mean difference, interval, effect size
```

**Weekdays against weekends?** Hourly values depend on each other, so a t-test on the rows would
be far too sure. Give `date` instead: each week becomes one difference, and the interval comes from
resampling blocks of 4 weeks. It takes several columns:

```python
r = eda.stats.paired(air, ["north", "south"], date="time", min_per_day=18)
r.figure("intervals").show()
```

`time` must hold dates (`pd.to_datetime`), and `min_per_day` leaves out days with few values.

**Are two categories related?** A chi-square test, with the residuals showing
which cells drive it:

```python
r = eda.stats.association(df, "species", "island")
print(r.values["sentence"])
r.table("observed")
r.figure("residuals").show()
```

**Correlations, outliers, PCA and distribution fitting:**

```python
r = eda.stats.correlations(df, method="spearman")
r.table("top_pairs")              # the strongest pairs, with p-values

r = eda.stats.outliers(df, method="iqr")
r.table("counts")                 # outliers per column
clean = df[~r.values["mask"]]     # the rows that are not flagged

r = eda.stats.pca(df, color="species")
r.figure("biplot").show()
r.table("variance")               # variance explained per component

r = eda.stats.fit_distribution(df, "flipper_length_mm")
r.table("ranking")                # candidate distributions, best fit first
r.figure("density").show()
```

## 6. Time series (`eda.ts`)

`eda.ts.prepare` reads the dates, sets the frequency and aggregates. Every
other function takes the prepared series, or the raw DataFrame with the same
arguments.

```python
import pandas as pd
import edalens as eda

rain = pd.read_csv(
    "https://raw.githubusercontent.com/marsgr6/r-scripts/master/data/viz_data/ts_data_precipitation.csv"
)

s = eda.ts.prepare(rain, date="FECHA", variables=["PM0141", "PM0501"], freq="monthly", dayfirst=True)

eda.ts.plot(s).figure().show()                              # the series, with ±1 SD bands
eda.ts.decompose(s, period=12, variable="PM0141").figure("decomposition").show()
eda.ts.anomalies(s, contamination=0.03).table("flagged")    # the unusual months
eda.ts.trend(s).table("summary")                            # trend per variable
eda.ts.trend(s, trends=["linear", "lowess"], lowess_frac=0.3)  # a LOWESS curve too
eda.ts.trend(s, seasonality="month")                       # the yearly cycle taken out first
eda.ts.forecast(s, method="sarima", horizon=24).figure().show()

# Without prepare: the same arguments, in one call
eda.ts.plot(rain, date="FECHA", variables="PM0141", freq="monthly", dayfirst=True)
```

**What `freq` does.** It gives one value per period: `freq="weekly"` turns hourly
data into one mean per week (`agg="sum"` for the sum), labelled with the week's
last day. Leave it out to keep the data as recorded. Not every function uses it:

| Functions | Data they use |
|---|---|
| `plot`, `decompose`, `anomalies`, `forecast`, `changepoints`, `trend` | The prepared series: `freq` and `agg` apply. In `forecast`, `freq` is also the step, so `horizon=12` with `freq="weekly"` is 12 weeks |
| `profiles`, `heatmap_profiles` | The original rows: `freq`, `agg` and `smooth` of `prepare` change nothing (a note says so). Their own `agg` sets the statistic per hour, weekday, month… |
| `calendar` | The original rows, grouped by day or hour (`kind`). For sums, set `freq` to match: `prepare(..., freq="daily", agg="sum")` |

So a monthly profile needs no `freq`; `unit="month"` does the grouping:

```python
s = eda.ts.prepare(rain, date="FECHA", variables="PM0141", dayfirst=True)
eda.ts.profiles(s, unit="month", kind="line").figure().show()   # January to December, all years together
```

Also available: `profiles` (by hour, weekday, month…), `calendar` (calendar
heatmap), `heatmap_profiles` and `changepoints`. `forecast` also offers
`method="prophet"`.

**Long data: one row per series and date.** Quito's hourly PM2.5 file has a
`Station` column, a `Date_time` column and one value column. Pivot it so each
station becomes a variable, then compare the stations' daily cycles:

```python
pm25 = pd.read_csv(
    "https://raw.githubusercontent.com/marsgr6/r-scripts/master/data/csv_quito/03pm25ugm3.csv"
)
wide = pm25.pivot_table(index="Date_time", columns="Station", values="pm25ugm3").reset_index()

stations = eda.ts.prepare(
    wide, date="Date_time", variables=["BELISARIO", "CENTRO", "COTOCOLLAO"], dayfirst=True
)
eda.ts.profiles(stations, unit="hour", kind="line", layout="overlay").figure().show()  # one chart
eda.ts.profiles(stations, unit="month").figure().show()                                # a panel each
eda.ts.profiles(stations, unit="weekday", variable="CENTRO")                           # one station
```

`layout` works as in the other functions: `"separate"` (a figure per
variable), `"panels"` (stacked, sharing the axis) or `"overlay"` (one chart).
In the app, save the pivoted table with `wide.to_csv(...)` and load it, or
start the app on it: `eda.walk(wide, module="ts")`. Then tick **🔢 Use multiple
variables**.

## 7. Working with a `Result`

Every function returns a `Result`:

| Part | What it holds |
|---|---|
| `r.figures` | Named Plotly figures; `r.figure()` is the first, `r.figure("biplot")` a named one |
| `r.tables` | Named DataFrames; `r.table()` is the first, `r.table("summary")` a named one |
| `r.values` | Numbers and other values (`p_value`, `sentence`, `code`…) |
| `r.notes` | Remarks, such as "rows with missing values were dropped" |

```python
r = eda.stats.pca(df, color="species")
list(r.figures), list(r.tables)    # (['scree', 'biplot', 'loadings'], ['variance', 'loadings', 'scores'])

r                                  # in a notebook, shows everything
r.save_html("pca.html")            # one page with every figure and table
r.figure("biplot").write_image("biplot.png")   # needs edalens[pdf]
```

Wrong column names or types raise `eda.EDALensError` with a plain message. In
the app, an unexpected error shows a one-line summary of what failed, with the
full traceback folded under **Technical details** for bug reports. In a
notebook, `%xmode Minimal` shortens Python's tracebacks to the last line.

```python
try:
    eda.viz.scatter(df, x="species", y="bill_depth_mm")
except eda.EDALensError as err:
    print(err)
```

## 8. Reports: HTML and PDF

Collect results in a `Report` and export one HTML dashboard or a PDF:

```python
report = eda.Report("Penguins EDA")
eda.viz.bars(df, x="species", color="sex").to_report(report)
eda.stats.compare(df, value="body_mass_g", group="species").to_report(report)
report.add(eda.viz.pairplot(df, color="species").figure(), note="Every pair of measurements.")

report.save_html("penguins_report.html")
report.save_pdf("penguins_report.pdf", context="talk")    # needs edalens[pdf]
```

**From the app:** under each chart, **➕ Add to report**. Then, on the Report
page, **🐍 Python script** downloads a `.py` file that rebuilds the whole report
from the data, one edalens call per chart or table:

```python
report = eda.Report("EDALens report", columns=1)

# 1. Body mass by species
table = eda.stats.compare(df, value="body_mass_g", group="species").table("groups")
report.add_table(table, "Body mass by species")

report.save_html("EDALens_report.html")
```

Or **💾 Send to Python** hands the report itself to your notebook (server mode only):

```python
app = eda.walk(df, module="viz")
# ... add charts in the app, then Report → 💾 Send to Python
report = app.report()
report.save_html("from_the_app.html")
```

## 9. Notebook controls

`eda.interact` builds dropdowns and sliders from a function's options. The chart
redraws when you change them. It needs `pip install 'edalens[widgets]'`.

```python
eda.interact("viz.scatter", df)                    # pick x, y, color, size…
eda.interact("viz.histogram", df, x="body_mass_g") # fix some options, vary the rest
eda.interact("stats.compare", df)
```

`eda.tools.list_tools()` lists every function and its options.

## 10. From the terminal

```bash
edalens                                   # the whole app, upload a CSV in it
edalens --module viz --data https://raw.githubusercontent.com/marsgr6/r-scripts/refs/heads/master/data/viz_data/Penguins.csv
edalens --module viz.scatter --data penguins.csv
edalens --help
```
