# EDALens 0.4.0: the analysis library under the app

Status: **draft for discussion**. No code has been written for it yet.

## 1. Goal

Every analysis EDALens offers becomes **a plain Python function** that:

- takes data plus keyword options;
- returns a **result object** holding figures, tables, values and notes;
- runs with **no server, no browser app and no Streamlit**.

The Streamlit app, a light notebook-widget layer and plain scripts all become ways of calling the same functions.

```python
import edalens as eda

s = eda.ts.prepare(df, date="Month", freq="monthly", agg="mean")
eda.ts.plot(s, layout="panels")                     # shows the figure in a notebook
r = eda.ts.anomalies(s, contamination=0.05)
r.table("flagged")                                  # a DataFrame of the flagged dates
eda.stats.pca(df, columns=["a", "b", "c"]).figure("biplot").show()

eda.interact(eda.stats.pca, df)                     # optional: controls built from the options
```

### Out of scope for 0.4.0

- **Visualization page tools.** It is the largest page (about 2,000 inline lines). It moves in 0.4.x, after the pattern is proven on Time Series and Statistics.
- **Removing Streamlit from the default install.** It becomes an extra later (see §8).
- **Changing what the app shows.** The app must look and behave the same, and existing tests must keep passing.

## 2. Layers

```text
┌───────────────────────────── front-ends ───────────────────────────────┐
│  views/*.py (Streamlit)     edalens.widgets (ipywidgets)    scripts     │
│  hand-made layout, labels   controls generated from specs   plain calls │
└──────────────┬────────────────────────┬───────────────────────┬─────────┘
               │ call                   │ call                  │ call
┌──────────────▼────────────────────────▼───────────────────────▼─────────┐
│  public tools:  edalens.ts · edalens.stats · (edalens.viz later)          │
│  validate inputs → call core → package a Result. No Streamlit, ever.      │
│  + edalens.tools registry: name → function + option specs                 │
└──────────────┬────────────────────────────────────────────────────────────┘
               │
┌──────────────▼──────────────────────────────────────────────────────────┐
│  core: edalens/utils/ (forecasting, stats, fitting, pca, plot_utils…)     │
│  numeric work and figure builders; already mostly Streamlit-free          │
└───────────────────────────────────────────────────────────────────────────┘
```

**Rules**

1. Tools and core never import `streamlit`. A test enforces this (§9.1).
2. Tools never print, warn through Streamlit or stop the script:
   - recoverable problems become `Result.notes`;
   - unusable input raises `EDALensError`.
3. Views keep their own layout, wording and session state. Computation moves to the tool, and the view renders the `Result`. Any figure or table logic still in a view moves to core.
4. Options are keyword-only, with the app's defaults. In the API, choices are short lowercase identifiers, such as `"panels"` and `"rank"`. Each choice keeps its app label in the option spec.

## 3. New modules

| File | Contents |
|---|---|
| `edalens/result.py` | `Result`, `EDALensError`, `Note` |
| `edalens/ts.py` | `TimeSeries`, `prepare()` and the Time Series tools |
| `edalens/stats.py` | Statistics tools (wrapping `utils/stats.py`, `fitting.py`, `pca.py`) |
| `edalens/tools.py` | `Option`, `Tool`, the registry, `get()` and `list_tools()` |
| `edalens/widgets.py` | `interact()`; imports ipywidgets lazily |
| `edalens/__init__.py` | adds `ts`, `stats`, `interact` and `Result` lazily, so `import edalens` stays light |

Some section logic now inside views moves into core:

- `_series_figure`, `_anomaly_figure` and `_trend_figure` move from `views/time_series.py` to `utils/ts_figures.py`.
- `pairwise_figure` moves from `views/statistics.py` to `utils/stats.py`.

## 4. The result object

```python
@dataclass
class Note:
    level: Literal["info", "warning"]
    text: str

@dataclass
class Result:
    tool: str                                   # "ts.anomalies"
    title: str                                  # "Anomalies of sales (Isolation Forest)"
    params: dict                                # the options actually used, after defaults
    figures: dict[str, go.Figure] = {}          # ordered; the first is the main one
    tables: dict[str, pd.DataFrame] = {}
    values: dict[str, Any] = {}                 # scalars and small objects: p-values, counts, fitted models
    notes: list[Note] = []

    def figure(self, name: str | None = None) -> go.Figure      # first figure if name is None; KeyError lists names
    def table(self, name: str | None = None) -> pd.DataFrame
    def show(self) -> None                                      # every figure via fig.show(), then tables and notes
    def to_html(self, embed_plotly: bool = True) -> str         # self-contained page
    def save_html(self, path) -> Path
    def to_report(self, report: Report | None = None) -> Report # adds figures and tables in order
    def _repr_html_(self) -> str                                # notebooks: title, notes, figures, tables
```

**Design choices**

- **Named dicts, not attributes.** A single generic class serves every tool. Front-ends can loop over the dict without knowing the tool, and widgets need nothing per tool.
- **Per-variable figures.** When the app shows "Tabs", the tool returns one figure per variable, named by the variable (`figures["sales"]`). "Panels" and "One chart" return one figure, `figures["chart"]`. The view decides on tabs; the tool decides only on figure shape.
- **`values` keeps raw objects**, such as fitted `Fit` lists and `PCAResult`. Follow-up calls like the probability calculator can then reuse them without refitting.
- **Notes replace `st.warning`/`st.info`.** The view renders them with `render_notes(result)`, a small helper in `views/`.

## 5. Time Series

### 5.1 The prepared series (the shared step)

Today every Time Series section depends on one inline block. It parses dates, drops bad rows, picks variables, resamples, aggregates and smooths. That block becomes one function and one object:

```python
@dataclass(frozen=True)
class TimeSeries:
    raw: pd.DataFrame          # date-indexed, sorted, numeric columns only (all of them)
    data: pd.DataFrame         # selected variables, resampled + aggregated, NOT smoothed
    smoothed: pd.DataFrame     # data.rolling(smooth).mean() or data itself when smooth == 0
    variables: tuple[str, ...]
    freq: str | None           # "hourly" | "daily" | "weekly" | "monthly" | "quarterly" | "yearly" | None
    agg: str                   # "mean" | "sum" | "raw"
    smooth: int
    notes: tuple[Note, ...]    # invalid dates dropped, duplicate dates, more dates parse the other way

    def select(self, *variables) -> "TimeSeries"            # re-derive with other variables
    def with_options(self, **changes) -> "TimeSeries"       # freq/agg/smooth changed, same raw

def prepare(
    data: pd.DataFrame | pd.Series,
    date: str | None = None,          # None: a DatetimeIndex, else the first date column (date_columns())
    variables: Sequence[str] | str | None = None,   # None: the first numeric column
    *,
    freq: str | None = None,
    agg: Literal["mean", "sum"] = "mean",
    smooth: int = 0,                  # rolling window, 0..60 in the app
    dayfirst: bool | None = None,     # None: guess_dayfirst()
) -> TimeSeries
```

**Logic** (the order matters):

1. Normalise the input:
   - a Series becomes a one-column frame;
   - a frame with a DatetimeIndex uses it as the date;
   - otherwise use `date`, or the first column found by `date_columns()`.
   - With no date at all, raise `EDALensError` (same wording as `_NO_DATES`).
2. Parse dates with `parse_dates(…, dayfirst)`, then drop rows with no date. Add a warning note with the count; if the other day order parses more rows, add an info note.
3. Sort and set the index. If dates repeat, add an info note (today's text, minus "in the sidebar").
4. Select `variables`. They must be numeric, or `EDALensError` names the bad ones.
5. Build `data`: resample with the frequency map from `views/time_series.py` (`FREQ` moves to `ts.py`) and aggregate with `agg`. With no `freq`, `data` is the selection and `agg` is "raw".
6. Build `smoothed` with `rolling(smooth).mean()`.

Every Time Series tool accepts either a `TimeSeries` or a DataFrame. A DataFrame goes through `prepare(df, **prepare_kwargs)` first: tools take `**prepare_kwargs` for `date`, `variables`, `freq`, `agg`, `smooth` and `dayfirst`. One-liners like `eda.ts.plot(df, date="Month")` therefore work.

The view calls `prepare()` once per rerun with the sidebar's values. That removes the inline block and `_prepare`.

### 5.2 Tools

All take `series: TimeSeries | DataFrame` first and return `Result`. `layout` is `"separate" | "panels" | "overlay"` (the app's Tabs, One panel per variable and One chart). `same_y: bool = False` applies only to `"panels"`.

| Tool | Options (defaults = the app's) | Figures | Tables / values |
|---|---|---|---|
| `plot` | `layout`, `same_y`, `bands=True` (±1 SD; window = smooth or 7) | per variable, or `chart` | — |
| `decompose` | `method="statsmodels" \| "prophet"`, `period=12`, `lags=None` | `decomposition`, `acf_pacf` per variable | `components` (trend, seasonal, residual) |
| `anomalies` | `contamination=0.05`, `joint=False`, `local=True`, `window=15`, `layout`, `same_y` | per variable, or `chart` | `flagged` (dates, values, "Anomalous in"); `values["counts"]` |
| `profiles` | `unit="hour" \| "weekday" \| "month" \| "quarter"`, `kind="box" \| "line"` | `profile` | `summary` |
| `calendar` | `kind="daily" \| "monthly"`, `variable=None` (first) | `calendar` | — |
| `heatmap_profiles` | `profile="monthly" \| "hourly" \| "yearly" \| "weekday" \| "week"`, `agg` | `heatmap` | `matrix` |
| `forecast` | `method="prophet" \| "ets" \| "sarima"`, `horizon=None` (by granularity), `ci=0.95`, `anomalies=False` | `forecast` (or per variable) | `forecast` frame; `values["model"]` |
| `changepoints` | `mode="auto" \| "manual"`, `n=…`, `scale=…`, `dates=()` | `changepoints` | `changepoints`, `segments` |
| `trend` | `layout`, `same_y` | per variable, or `chart` | `summary` (slope/day, slope/year, p, R² lin, R² quad) |

**Matplotlib.** Decomposition and ACF/PACF are drawn with matplotlib today. The tool returns Plotly versions, so results are consistent and the core needs no matplotlib.
- *Option A (recommended):* the app switches to the Plotly figures too.
- *Option B:* the tool also returns the matplotlib figure in `values["mpl"]` and the app keeps it.

**Prophet.** The tool picks the class through `prophet_lite.prophet_class()`, as now. When the full prophet is missing, it adds an info note instead of `_prophet_note()`.

The changepoint section is about 340 inline lines. Its options list is fixed when that code is read closely in phase 1. The table above shows the intended shape.

## 6. Statistics

`utils/stats.py`, `fitting.py` and `pca.py` already hold the computation. The `edalens.stats` tools validate input, call them and package a `Result`.

| Tool | Signature | Figures | Tables / values |
|---|---|---|---|
| `summary` | `summary(df, *, outliers="iqr")` | — | `summary`, `duplicates`; `values["n_duplicates"]` |
| `compare` | `compare(df, value, group, *, test="parametric" \| "rank", posthoc=None \| "tukey" \| "games-howell" \| "rank-pairs", confidence=0.95, assumptions=True)` | `groups`, `pairwise`, `qq` | `test`, `pairwise`, `assumptions`; `values["result"]` (`TestResult`) |
| `association` | `association(df, a, b)` (two categoricals: chi-square plus Cramér's V) | `contingency` | `observed`, `expected`, `residuals` |
| `correlations` | `correlations(df, columns=None, *, method="pearson", categorical=False, top=10)` | `matrix`, `cramers_v` | `r`, `p`, `top_pairs` |
| `outliers` | `outliers(df, columns=None, *, method="iqr" \| "zscore", threshold=None)` | `boxes` | `flagged`, `counts` |
| `pca` | `pca(df, columns=None, *, standardize=True, color=None, components=4)` | `scree`, `biplot`, `loadings` | `explained`, `loadings`, `scores`; `values["pca"]` |
| `fit_distribution` | `fit_distribution(df, column, *, candidates=None, metric="aic", discrete=None, binomial_n=None, fix_loc=False)` | `density`, `cdf`, `qq` (best fit) | `ranking`; `values["fits"]` |
| `probability` | `probability(fit_or_result, kind="le" \| "ge" \| "between" \| "quantile", a, b=None)` | `probability` | `values["p"]`, `values["empirical"]` |

`columns=None` means every numeric column, minus columns that look like IDs (`_looks_like_id`, which moves to core).

## 7. Registry and option specs

One place describes each tool's options. Widgets generate controls from it, the app reads labels and help text from it, and the docs list it.

```python
@dataclass(frozen=True)
class Option:
    name: str                              # the keyword argument
    kind: Literal["choice", "int", "float", "bool", "column", "columns", "text"]
    default: Any
    choices: tuple = ()                    # API identifiers
    labels: dict[str, str] = {}            # identifier -> app label ("panels" -> "One panel per variable")
    range: tuple | None = None             # (min, max, step) for int/float
    numeric_only: bool = False             # for column/columns
    help: str = ""
    when: Callable[[dict], bool] | None = None   # shown only if… e.g. same_y when layout == "panels"

@dataclass(frozen=True)
class Tool:
    name: str                  # "ts.anomalies"
    module: str                # "timeseries" | "statistics" | "visualization"
    title: str                 # "Anomaly Detection" — the app's section name
    func: Callable[..., Result]
    data: Literal["frame", "series"]   # what the first argument is
    options: tuple[Option, ...]

def register(tool: Tool) -> Tool
def get(name: str) -> Tool              # also accepts aliases: "anomalies" when unique
def list_tools(module: str | None = None) -> list[Tool]
```

**Consistency.** A test checks that every `Option` matches the function signature: same names and same defaults. The spec and the code cannot drift apart.

**`modules.py`.** The Time Series module menu (and later finer modules such as `--module stats.pca`) can be derived from `list_tools(module)`. That is phase 3; 0.4.0 keeps `MODULES` as is.

## 8. Widgets and installation

```python
def interact(tool: str | Callable | Tool, data, **fixed) -> "ipywidgets.VBox"
```

- Looks the tool up in the registry and builds one control per `Option` not in `fixed`:

  | Option kind | Control |
  |---|---|
  | `choice` | Dropdown, or ToggleButtons when there are ≤ 3 choices |
  | `int` / `float` | IntSlider / FloatSlider over `range` |
  | `bool` | Checkbox |
  | `column` | Dropdown of `data`'s columns, numeric only if asked |
  | `columns` | SelectMultiple |

- `when` hides or disables controls, the way the app disables Same Y-axis.
- On change, it calls the tool and redraws the `Result` in an Output widget. Calls are debounced, with `continuous_update=False` on sliders.
- With a `TimeSeries` it also exposes `freq`, `agg` and `smooth`, reusing `raw` without re-parsing.
- Missing ipywidgets raises `ImportError("pip install edalens[widgets]")`.
- `interact(...).result` holds the last `Result`.

**Installation in 0.4.0.** Non-breaking:

- `dependencies` stay as they are;
- add a `widgets = ["ipywidgets>=8"]` extra.

**Later (0.5.0, a breaking change; to decide):** split into a lean core and extras.

- Core: numpy, pandas, scipy, plotly, statsmodels, scikit-learn.
- Extras: `app`, `prophet`, `widgets`, `pdf`, `all`.
- The `edalens` command would then explain itself when Streamlit is missing.

The rule from §2, that tools never import Streamlit, prepares for that split.

## 9. Tests

### 9.1 Contract tests (parametrized over `list_tools()`)

| Test | Checks |
|---|---|
| `test_tool_returns_result` | Each tool, on a small fixture with defaults, returns a `Result` whose `tool` equals the registry name and whose `params` contains every option. |
| `test_result_renders` | `_repr_html_()` and `to_html()` are non-empty and contain each figure's div. `to_report()` adds `len(figures) + len(tables)` items. |
| `test_options_match_signature` | Every `Option` has a keyword-only parameter of the same name and default; no parameter lacks an Option (except data and `**prepare_kwargs`). |
| `test_choices_are_identifiers` | Choices are lowercase, without spaces; every choice has a label. |
| `test_no_streamlit` | In a subprocess, `import edalens.ts, edalens.stats` and run one tool. `"streamlit" not in sys.modules`. Same check for `matplotlib` under Option A. |
| `test_bad_column_message` | A missing column raises `EDALensError` whose message names the column and lists valid ones. |
| `test_deterministic` | Two calls with the same input give equal tables (seeded Isolation Forest, sampling). |

### 9.2 `prepare()`

- A date column, a DatetimeIndex, and a Series all give the same `TimeSeries`.
- Unparseable dates are dropped, with a warning note giving the count.
- Day-first text such as "13/01/2020" is guessed; forcing the other order adds the "more dates parse" note.
- Duplicate dates add an info note. With `freq` set, they aggregate (`sum` versus `mean` values checked).
- `smooth=3` changes `smoothed` but not `data`.
- A non-numeric variable raises an error; `variables=None` picks the first numeric column.
- `with_options(freq="monthly")` keeps `raw` and does not re-parse (spy on `parse_dates`).
- No date column raises `EDALensError`.

### 9.3 Behaviour per tool (examples)

- **`ts.plot`**:
  - `layout="separate"` gives one figure per variable;
  - `"panels"` with `same_y=True` gives matching y ranges;
  - `bands=False` makes every band trace `visible="legendonly"`.

  These are today's band tests, moved to the API.
- **`ts.anomalies`**:
  - a planted spike is flagged;
  - with `local=True`, a linear ramp's ends are not flagged;
  - with `joint=True`, a date unusual only jointly is flagged;
  - `flagged` gets the "Anomalous in" column only when several variables are analysed separately.
- **`ts.trend`**: a known slope of 2 per day comes back in `summary`; a series too short gives a note and skips the variable, not an error.
- **`ts.forecast`**: the horizon defaults by granularity; the CI columns are present; Prophet without the package uses the lite model and adds a note.
- **`stats.compare`**:
  - two groups give a t-test, three give ANOVA;
  - `test="rank"` gives Mann-Whitney / Kruskal-Wallis;
  - Tukey pairs match statsmodels on a fixture.
- **`stats.pca`**: explained variance sums to 1; `standardize=False` matches sklearn on raw data.
- **`stats.fit_distribution`**: normal data ranks "Normal" first by AIC; a count column is detected as discrete.

### 9.4 The app is unchanged (parity)

- All of today's AppTest suites (`test_time_series.py`, `test_statistics.py`, `test_modules.py`, …) pass unchanged. That is the main guard.
- New parity tests: for one section per tool, drive the app with AppTest, take the chart's figure JSON, and compare it with `tool(...).figure()` using the same options. Traces and data must match; uids and template are ignored.

### 9.5 Widgets (skipped without ipywidgets)

- `interact("stats.pca", df)` builds a SelectMultiple for `columns` (numeric only) and a Checkbox for `standardize`.
- Changing a control calls the tool once, and `.result` updates.
- A `when` rule disables `same_y` unless the layout is "panels".
- A fixed option has no control.
- With no ipywidgets installed, the error message names the extra.

## 10. Phases and order of work

| Phase | Work | Done when |
|---|---|---|
| **1. Base + Time Series** | `result.py`; `ts.prepare`; figure builders moved to `utils/ts_figures.py`; the 9 Time Series tools; `views/time_series.py` calls them | §9.1, §9.2, §9.3 (Time Series) and all existing tests pass; the app looks the same |
| **2. Statistics** | `edalens.stats` tools; `views/statistics.py` calls them | §9.3 (Statistics) and the existing tests pass |
| **3. Registry + widgets** | `tools.py` specs for phases 1–2; `widgets.interact`; the `widgets` extra; README "Library" section | §9.1 contract tests and §9.5 pass |
| **0.4.x** | `edalens.viz` tools, one plot type at a time; finer modules from the registry | — |

Each phase can ship on its own (0.4.0 = phases 1–3, or release after each phase as 0.4.0a1, …).

## 11. Decisions (agreed 2026-12-06)

1. **Order:** Time Series, then Statistics, then the registry and widgets, then Visualization.
2. **Widgets:** in 0.4.0, as an optional `widgets` extra.
3. **Matplotlib:** decomposition, ACF/PACF (and the missing-data plots) are redrawn in Plotly; the app uses them too.
4. **Names:** Pythonic (`ts.plot`, `stats.compare`, `layout="separate" | "panels" | "overlay"`, `r.figure("name")`).
5. **Install:** no dependency change in 0.4.0; a lean core is reconsidered for 0.5.0.
6. **Release:** one 0.4.0 at the end, when asked.
