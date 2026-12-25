# EDALens — Interactive Exploratory Data Analysis with Streamlit + Plotly

EDALens is a browser-based tool for **exploring a CSV dataset without writing code**.
You upload a file (or paste a GitHub link), clean and reshape it, inspect and fill
missing values, then build interactive Plotly charts — from simple bar charts to
pair plots, cluster maps, ridge plots and regressions with confidence bands.
A separate **Time Series** module adds decomposition, anomaly detection,
Prophet forecasting, changepoint detection, calendar heatmaps and trend analysis.

It is aimed at EDA, data-quality checks, teaching statistics/data science, and
quick visualization prototyping.

```bash
pip install edalens
```

A complete example, from reading the data to charts and a test:

```python
import pandas as pd
import edalens as eda

df = pd.read_csv(
    "https://raw.githubusercontent.com/marsgr6/r-scripts/refs/heads/master/data/viz_data/Penguins.csv"
)

eda.walk(df, module="viz")                     # the Visualization app in the notebook, df loaded
eda.walk(df, module="viz", mode="browser")     # the same with no server (Colab, JupyterHub)

eda.viz.scatter(df, x="bill_length_mm", y="bill_depth_mm", color="species").figure().show()
print(eda.stats.compare(df, value="body_mass_g", group="species").values["sentence"])
```

**[docs/EXAMPLES.md](docs/EXAMPLES.md)** walks through every feature with this
dataset: opening the app or one part of it, each chart and test as a Python
function, time series, reports (HTML and PDF) and notebook controls.

Ways to open the app:

```python
import edalens

edalens.walk(df)                    # the app inside your notebook, df preloaded
edalens.walk(df, mode="browser")    # same, with no server at all (Colab, JupyterHub)
edalens.show(df)                    # the app in its own browser tab, df preloaded
edalens.show(df, mode="browser")    # same tab, with Python running in the browser
edalens.show(df, module="timeseries")  # only one part of the app (see Modules below)
```

> **Status:** under active development. Some combinations (heavy faceting, very
> high-cardinality categories) may behave unexpectedly — reload the page and
> re-upload the data if the app gets into a bad state.

---

## Features at a glance

| Section (sidebar) | What you can do |
|---|---|
| **Load data** | Upload a CSV or load one from GitHub · keep/drop columns · set numeric vs categorical types · rename columns · order category labels (A → Z, by frequency, calendar or by hand; plots start from it) · parse dates · filter rows · bin numbers · recode/merge labels · random subsample · melt (wide → long) · extract date features (Year, Month, Day, DayOfWeek, Hour) · optional undo history · download the processed CSV |
| **Missing Data Imputation** | Per-column missing counts/percentages · drop rows with any NaN or mostly-empty columns · impute chosen columns: KNN (choose k), mean, median, zero or interpolation for numbers; most frequent value or a "Missing" label for text |
| **Statistics** | Summary table (type, missing, unique, mean/median/SD, skew, outliers) and duplicate rows · group comparisons (Welch's t-test/ANOVA or Mann-Whitney/Kruskal-Wallis with effect sizes; chi-square with Cramér's V) · paired comparisons, and weekdays against weekends with a block bootstrap · Pearson/Spearman/Kendall correlations with p-values and top pairs · outlier view (IQR or z-score) with an option to exclude the rows · post-hoc pairwise comparisons (Tukey, Games-Howell, Mann-Whitney/Holm) with CI forest plots and assumption checks (Shapiro-Wilk, Levene, QQ plots) · chi-square residual heatmap and Fisher's exact test · PCA (scree plot, biplot, loadings; PCs as new columns) · distribution fitting (continuous and discrete; KS, MSE, AIC, chi-square; PDF/PMF, CDF and QQ plots) with a probability calculator |
| **Visualization** | 13 plot types: bars (counts with Y = None, or a numeric Y summed/averaged per category or per week/month/year of a date X, as values or percentages), boxes (box/violin), lineplot (mean/median/sum per X step or raw values, date X on a time axis, CI band), histogram, density 1 (1-D KDE), scatter in layers (points, 2-D histogram or contours, polynomial order 1–3 + CI and/or LOWESS fits, marginal rug/histogram/density/box/violin; or 3-D), catplot (strip/swarm), missingno-style plots, pairplot, corr / heatmap (correlations, observations × variables or Euclidean distances, or a numeric Y per category; rows and columns sorted into clusters with dendrograms, any colour scale), ridges, candlestick (OHLC per step, optional hidden weekend gaps), waterfall. Every chart downloads as PDF; the main ones show **Python code** that recreates them (also on the Statistics and Time Series pages). Large data is sampled for point-heavy plots. Shared X / Y / Color / Facet-col / Facet-row / Size mapping, custom category order, high-cardinality warnings |
| **Time Series** | Uses the Load data dataset (date column and day/month order detected) or its own upload · resampling (hourly → yearly, mean/sum) and rolling smoothing · multi-variable mode · decomposition (statsmodels or Prophet) + ACF/PACF · Isolation-Forest anomaly detection · temporal profiles · calendar heatmaps · profile heatmaps · forecasting (Prophet, ETS, SARIMA) with residual anomalies · Prophet changepoint analysis · linear, quadratic and LOWESS trends |
| **Report** | Charts and tables saved with ➕ Add to report, plus text blocks: rename, annotate and reorder them, then export a static HTML dashboard (with contents) or a PDF, publish it as a link served by the app, download it as a **Python script** that rebuilds it, or send it to Python (`app.report()`) |
| **💾 Session** (sidebar) | Save the data, all steps, plot settings, category orders and report to one file; open it later to continue |
| **About** | Built-in user manual with screenshots and example datasets |

See [docs/FEATURES.md](docs/FEATURES.md) for a full walkthrough.

---

## Quick start

Requirements: **Python 3.10 or newer** (CI tests 3.10 to 3.13; the pinned
lock files are for 3.10). Prophet and scikit-learn are fairly heavy;
a virtual environment is strongly recommended.

```bash
git clone https://github.com/marsgr6/edalens.git
cd edalens

python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate

pip install -r requirements.txt
streamlit run my_viz_plotly.py
```

Streamlit opens the app at <http://localhost:8501>.

### Install and launch as a package

EDALens installs as the `edalens` package. The launcher runs the installed app
on `127.0.0.1` only, so it works from any directory:

```bash
pip install edalens                                         # from PyPI
# or, from a checkout with the exact pinned dependencies:
pip install --require-hashes -r requirements-runtime.lock
pip install --no-deps .
```

**Terminal** — starts the server, prints the URL, opens a browser tab, and
blocks until you press Ctrl+C:

```bash
edalens                      # first free port from 8501
edalens --port 8600          # fail instead of switching if 8600 is taken
edalens --no-browser         # only print the URL
edalens --data sales.csv     # preload a CSV (a path or a URL)
edalens --browser            # browser mode, in its own tab (see below)
edalens --module timeseries  # only the Time Series module (see Modules below)
python -m edalens --help     # same launcher without the console script
```

`--browser` serves the in-browser app (the same page as `walk(df, mode="browser")`)
on 127.0.0.1 and opens it in a tab. Python runs inside the tab with stlite, so
no Streamlit process is started; the first start downloads Python packages
(20–60 s, then cached by the browser), and Prophet sections use a numpy version
of Prophet's model. It is a quick way to check what browser mode, Colab's
`mode="browser"` or a saved page will do. It is the same as these two steps:

```bash
python -c "import edalens; edalens.walk(None, mode='browser', display=False).save('edalens.html')"
python -m http.server 8611   # then open http://localhost:8611/edalens.html
```

**Modules** — open only the part of the app a task needs. `--module`
(terminal) and `module=` (`show()`, `walk()`, `run_colab()`) work in server and
browser mode:

| Module | Sidebar menu |
|---|---|
| `timeseries` (or `ts`) | The Time Series sections themselves (Load Data, Visualization, Decomposition, Anomalies, … Trend Analysis), then Report |
| `visualization` (or `viz`) | Load data · Missing Data Imputation · Visualization · Report |
| `statistics` (or `stats`) | Load data · Missing Data Imputation · Statistics · Report |
| `viz.<family>` | Visualization with one family's plots: `comparisons`, `distributions`, `relationships`, `time`, `missing` |
| `viz.<plot>` (or a list, `viz.scatter,histogram`) | Visualization with those plots only; one plot has no Plot dropdown |

With data preloaded (`show(df, module="visualization")`, `--data`), the app
opens straight on the module's page. A `?module=stats` URL parameter overrides
the choice; leaving it out (or `all`) opens the whole app.

```bash
edalens --module timeseries --data https://raw.githubusercontent.com/jbrownlee/Datasets/master/daily-min-temperatures.csv
```

```python
edalens.walk(df, module="statistics")
edalens.show(df, module="viz", mode="browser")
```

**Python / Jupyter** — `show()` returns once the server answers its health
check, so the notebook stays usable while the app runs:

```python
import edalens

app = edalens.show()              # open_browser=False to only get the URL
app.url                          # e.g. http://127.0.0.1:8501/edalens-3f9c.../
app.stop()                       # stops only this server; safe to call twice

app = edalens.show(df)                    # df preloaded on the Load data page
app = edalens.show(df, mode="browser")    # browser mode in its own tab; .stop() too

with edalens.show(open_browser=False) as app:   # stopped when the block ends
    print(app.url)
```

Use the printed URL as-is: each server gets a random path prefix so the
launcher can tell its own server from anything else on the port. In a plain
script, call `app.wait()` to keep the server running; servers still running
when Python exits are stopped automatically. Startup failures and timeouts
raise `edalens.LaunchError` with the end of the server log.

**Inside a Jupyter notebook** (like pygwalker) — `walk()` starts the app with
your DataFrame already loaded and shows it in the cell output:

```python
import edalens

app = edalens.walk(df)            # df (or a Series) is preloaded; walk() alone opens the upload page
app = edalens.walk(df, height=1100)
app.display()                    # show the same app again in another cell
app.stop()                       # stops the server and deletes the temporary data file
```

The app is embedded with an iframe pointing at `127.0.0.1`, so it works in
local Jupyter Notebook, JupyterLab and VS Code. In Google Colab, `walk()`
embeds the app through Colab's own port proxy instead (and installs the
requirements once, like `run_colab()`); there Streamlit's CORS and XSRF checks
are turned off, because the proxied iframe is cross-site, and the server still
listens on the VM's loopback only. If the frame stays blank or stuck on
*Connecting…*, use `run_colab()` below. It does not work on JupyterHub or other
remote kernels. The DataFrame is pickled to a private temporary file, and
every browser session of that app starts from it; "Reset All" or a new upload
replaces it for that session. Each `walk()` call starts its own server.

**Inside a notebook with no server at all** (exactly like pygwalker) —
`mode="browser"` runs the same app in the notebook's browser with
[stlite](https://github.com/whitphx/stlite) (Streamlit on WebAssembly). Nothing
listens on a port and nothing is tunnelled, so it works in Colab, on
JupyterHub and remote kernels as well as locally:

```python
app = edalens.walk(df, mode="browser")
app.save("edalens.html")          # optional: a standalone page that opens in any browser
```

The app's code and the DataFrame are embedded in the cell output; the browser
downloads Pyodide and the packages from jsDelivr on first use (20–60 s, then
cached). Differences from the server mode: Prophet's Stan engine cannot run in
WebAssembly, so the Prophet sections (forecasting, decomposition, changepoints)
use a numpy version of Prophet's model — piecewise-linear trend with sparse
changepoints, Fourier seasonality and Prophet's simulated intervals — whose
results are close to Prophet's but not identical (set `EDALENS_PROPHET=lite` to
use it in server mode and compare); the sidebar uses a plain radio menu (stlite
cannot load custom components); the "Download Processed Data" button does not
work; and a large DataFrame makes the output, and a saved notebook, large
(sample it first). Changes made in the app do not flow back to the kernel.

**Google Colab**: open
[`notebooks/colab_edalens.ipynb`](notebooks/colab_edalens.ipynb) in Colab, or run:

```python
!git clone -q --depth 1 https://github.com/marsgr6/edalens.git /content/edalens
%cd /content/edalens

import edalens
app = edalens.run_colab()   # installs requirements once, starts the app, opens a localtunnel link
app                        # shows the link and the tunnel password
app.stop()                 # closes the link and stops the app
```

Colab can't open `127.0.0.1` in your browser, so `run_colab()` exposes the app
through [localtunnel](https://github.com/localtunnel/localtunnel) (Node.js
is preinstalled in Colab). On the first visit localtunnel asks for a *tunnel
password*: it's the runtime's public IP, which `run_colab()` prints. Anyone
with the link and password can use the app while it runs.

### PDF export

Each chart has a **📄 Prepare PDF** button that renders it with
[kaleido](https://github.com/plotly/Kaleido). Install it with the app:

```bash
pip install 'edalens[pdf]'
```

This also upgrades plotly to 6.1.1 or newer: kaleido 1.x does not work with
plotly 5, where `fig.write_image()` then fails with "requires the kaleido
package" even though kaleido is installed. If you must stay on plotly 5, use
`pip install "kaleido==0.2.1"` instead (EDALens supports both).

kaleido 1.x drives an installed Google Chrome or Chromium. On a machine without
one (Colab, servers), download a copy once with
`python -c "import kaleido; kaleido.get_chrome_sync()"`. Without kaleido, the
camera icon in each chart's toolbar still saves PNG or SVG (choose the format in
the sidebar under **📷 Chart export**).

### Reports and dashboards

Under every chart (Visualization and Time Series), **➕ Add to report** saves
that chart as it is on screen. The **Report** page lists the saved charts: rename
them, add a note, reorder or remove them, and choose a one- or two-column
dashboard. Then:

- **🌐 Build HTML**: one static page with interactive charts, which opens in
  any browser and can be hosted anywhere. Embedding plotly.js (the default) adds
  about 4.5 MB and works offline; without it the page loads plotly.js from the CDN.
- **📄 Build PDF**: a contents page, then one page per chart with its title and
  note, at the **PDF text and line size** chosen in the sidebar (paper, notebook,
  talk, poster). Needs `pip install 'edalens[pdf]'` (kaleido and pypdf).
- **🔗 Publish link**: serves the HTML page from the app itself at `?report=<id>`.
  The link works while the app's server runs; download the HTML to keep it.
  (Behind Colab's port proxy, a new tab may not be allowed in.)
- **🐍 Python script**: downloads a `.py` file that rebuilds the report with
  edalens: each chart and table is recomputed from the data with the call that
  made it, text blocks and notes are kept, and the script saves the HTML page.
  Run it next to the data it reads (the Load data page's **Download Processed
  Data as CSV**, or the link the Time Series page loaded).
- **💾 Send to Python** (apps started with `edalens.walk(df)` or `edalens.show()`):
  hands the report to the notebook or script:

```python
app = edalens.walk(df)
# ... add charts in the app, then Report → 💾 Send to Python
report = app.report()            # an edalens.Report; app.reports() lists every one sent
report.save_html("eda.html")
report.save_pdf("eda.pdf", context="talk")
```

`edalens.Report` also works on its own: `Report("Title").add(fig, note="...")`
takes Plotly and matplotlib figures, and `report.save("r.json")` /
`Report.load("r.json")` keep it for later. In browser mode
(`mode="browser"`), Build HTML downloads through a plain link and the report
cannot reach Python; PDF and Publish need the server mode.

### Library: every analysis as a Python function

The analyses behind the pages are plain functions, with no server or Streamlit
involved. Each takes the data first and returns a `Result`, which holds named
figures, tables, values and notes. A `Result` displays itself in a notebook and
offers `to_html()`, `save_html()` and `to_report()`. Complete, runnable examples
for every module are in [docs/EXAMPLES.md](docs/EXAMPLES.md).

```python
import edalens as eda

r = eda.viz.histogram(df, x="flipper_length_mm", color="species", stat="density")
r.figure().show()

eda.viz.scatter(df, x="bill_length_mm", y="bill_depth_mm", color="species", fit="polynomial", order=2).table("summary")
eda.stats.compare(df, value="body_mass_g", group="species").values["sentence"]
eda.ts.anomalies(daily, date="date", variables=["kwh"], freq="daily", contamination=0.02)
```

| Module | Functions |
|---|---|
| `eda.viz` | `bars`, `boxes`, `catplot`, `histogram`, `density`, `ridges`, `scatter` (with `density2d` and `regression` as shortcuts), `pairplot`, `heatmap` (with `correlation` and `clustermap` as shortcuts), `lineplot`, `candlestick`, `waterfall`, `missing` |
| `eda.stats` | `summary`, `compare`, `association`, `correlations`, `cramers_v`, `outliers`, `pca`, `fit_distribution`, `probability` |
| `eda.ts` | `prepare` (dates, frequency, aggregation, smoothing), then `plot`, `decompose`, `anomalies`, `profiles`, `calendar`, `heatmap_profiles`, `forecast`, `changepoints`, `trend` |

Plots take roles (`x`, `y`, `color`, `facet_col`, `facet_row`, `size`) and
options named as in the app. `orders={"day": ["Thu", "Fri"]}` sets the order of
a column's levels, and leaves out any level it does not name. Plots with one
point per row draw a random sample of 50,000 rows unless you pass `max_rows=None`.
Under each chart, the app's **🐍 Python code** shows the `eda.viz` call that
recreates it, and plotly-express code where it has some. The Statistics and Time
Series pages do the same with `eda.stats` and `eda.ts` (Time Series code loads
the data and calls `eda.ts.prepare` first), and each block downloads as a `.py`.

**Notebook controls**: `eda.interact("viz.scatter", df)` builds sliders and
dropdowns from a tool's options, and the chart follows them. It needs
`pip install 'edalens[widgets]'` (ipywidgets). `eda.tools.list_tools()` lists
every tool and its options.

### Try it with sample data

Example CSVs live in
[marsgr6/r-scripts › data/viz_data](https://github.com/marsgr6/r-scripts/tree/master/data/viz_data).
Paste a link into **Load data → Load from GitHub**, for example:

- `Tips.csv` — bars, boxes, histograms, densities, scatter, catplot
- `Penguins.csv` — missing data, clustered heatmaps, pairplot, scatter with fits
- `ts_data_precipitation.csv` — time-series bars/lines, ridges, heatmaps, and the Time Series module

### CSV requirements

- Comma-separated, `.` as decimal separator, no thousands separators.
- These strings are read as missing: `'' NA N/A na n/a NaN nan NULL null missing - --`.
- Excel often rewrites CSVs (`;` separators, locale decimals) — re-export as plain CSV if columns look wrong.

---

## Typical workflow

1. **Load data** — load data, choose columns, fix variable types, optionally subsample / melt / derive date features. Check the preview after each step and download the result if you want to keep it.
2. **Missing Data Imputation** — drop or impute missing values (optional).
3. **Visualization** — pick a plot type and map variables to X / Y / Color / Facets / Size.
4. **Time Series** — load a dataset with a date column (it starts from the Load data dataset, or loads its own file) and pick an analysis section.

The app recommends: *load → apply one operation → check preview → download → repeat.*

---

## Project structure

```
edalens/                  The pip package
  app.py                  Streamlit entry point: page config + sidebar router (whole app or one module)
  launcher.py             Local launcher: `edalens` command and edalens.show()
  notebook.py             edalens.walk(df): the app inside a notebook cell
  browser.py              edalens.walk(df, mode="browser"): the app in the browser via stlite
  colab.py                Google Colab: edalens.run_colab() (installs requirements, opens a localtunnel link)
  utils/modules.py        Module names (timeseries, visualization, statistics, viz.<family|plot>) and their pages
  viz.py, stats.py, ts.py The analyses as functions returning a Result (no Streamlit)
  result.py               Result: named figures, tables, values and notes
  tools.py, widgets.py    The tool registry (options of every analysis) and notebook controls
  views/
    home.py               Data upload & preprocessing
    missing_data.py       Missing-value overview, drop / impute
    visualization.py      The Visualization page: controls that call edalens.viz
    statistics.py         The Statistics page: controls that call edalens.stats
    time_series.py        The Time Series page: controls that call edalens.ts
    report.py             Report page: saved charts, HTML/PDF export, published links
    about.py              In-app manual and examples
  utils/
    data_processing.py    Shared transformations, replay, and atomic undo/history updates
    apicode.py            The Python code shown under charts and tables
    plot_utils.py         Streamlit-free figure builders (regression, numeric heatmap)
    export.py             PDF export of single charts, with paper/notebook/talk/poster contexts
    report.py             edalens.Report: saved charts as HTML dashboards, PDF and JSON
my_viz_plotly.py          Thin wrapper for `streamlit run` and Azure; runs edalens.app
notebooks/                Colab and test notebooks
.github/workflows/        Validation and tests on pull requests and main; publishing to PyPI
requirements.txt
```

Architecture details (state flow, session keys, operation log): [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Deployment

This repository does not deploy automatically; pushes only run the validation
and test workflows. To host the app (for example on Azure App Service), build the
allowlisted archive with `python scripts/build_deployment.py`
(`dist/release.zip`: `my_viz_plotly.py`, the `edalens` package and hashed
requirements) and set the start command on the host, typically:

```bash
python -m streamlit run my_viz_plotly.py --server.port 8000 --server.address 0.0.0.0
```

---

## Releasing to PyPI

Releases are published by `.github/workflows/publish.yml` through PyPI
[Trusted Publishing](https://docs.pypi.org/trusted-publishers/), so no API token
is stored anywhere. Bump `version` in `pyproject.toml`, commit, then push a
matching tag:

```bash
git tag v0.1.1
git push edalens v0.1.1
```

The workflow checks that the tag matches the version, builds and checks the
sdist and wheel, smoke-tests the wheel in a clean environment and uploads it.
A version can only be published once.

---

## Tech stack

Streamlit · streamlit-option-menu · pandas · NumPy · Plotly · SciPy ·
scikit-learn (KNN imputation, Isolation Forest, trend fits) · statsmodels
(decomposition, ACF/PACF, ETS and SARIMA) · Prophet (forecasting, changepoints) ·
plotly-calheatmap · matplotlib (exporting matplotlib figures added to a report).

---

## Known limitations

- **Size:** data is held in memory. Plots with one point per row draw a random sample of
  50,000 rows by default (`max_rows=None` in the API draws them all), and distances
  between observations use up to 1,000.
- **Speed:** forecasts, changepoints and Prophet decompositions are fitted again when a
  control changes; nothing is cached.
- **Browser mode:** Prophet is replaced by a NumPy version of its model. Its results are
  close to Prophet's, not identical.
- **Input:** CSV files only, comma-separated and in UTF-8.
- **Cleaning steps** (rename, filter, impute…) can be replayed inside the app and saved in
  a session file, but the generated Python code starts from the processed CSV: it does not
  repeat the cleaning.

Older review notes are in [docs/IMPROVEMENTS.md](docs/IMPROVEMENTS.md); changes by version
are in [CHANGELOG.md](CHANGELOG.md).

---

## Citing EDALens

See [CITATION.cff](CITATION.cff), or use **Cite this repository** on GitHub.

---

## Contributing

Issues and pull requests are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md).
