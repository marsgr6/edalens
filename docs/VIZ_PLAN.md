# EDALens Visualization: from one page to small parts

Status: **draft for discussion**. Nothing in it has been implemented. It builds on [API_PLAN_0.4.0.md](API_PLAN_0.4.0.md), using its `Result`, `EDALensError`, option specs and registry.

## 1. Where it stands

`views/visualization.py` has one function, `visualization()`, of about 1,850 lines. It handles 17 plot types: bars, boxes, lineplot, histogram, density 1, density 2, scatter, catplot, missingno, correlation, clustermap, pairplot, regression, heatmap, ridges, candlestick and waterfall.

Inside that one function, four kinds of work are mixed together:

| Kind of work | Example | Where it should live |
|---|---|---|
| **App state** | the X/Y memory when switching plots, `viz_state`, the saved "Custom Order" per column, "Risk It All" | stays in the view |
| **Role rules** | `role_options()`: which columns may be X or Y for each plot | data: a plot spec (§4) |
| **Data steps** | sampling to 50,000 rows, grouping dates, bar and line summaries, KDE, histogram weights, OHLC frames | `utils/` (part of it is already there: `bar_summary`, `line_summary`, `ohlc_frame`, …) |
| **Drawing** | traces, facets, rugs, marginals, CI bands, value labels | figure builders and shared layers (§5) |

Parts are already separate: `plot_utils.py` (about 1,100 lines) holds the summaries and several figure builders, and `codegen.py` writes plotly-express code for some charts. The rest lives inside `if plot_type == …` blocks.

## 2. Levels of breakup

From coarse to fine, each level is useful by itself:

```text
L4  module / family     eda --module viz.distributions     (a menu of a few plots)
L3  plot tool           eda.viz.histogram(df, x="age", color="sex", stat="density")  → Result
L2  figure builder      histogram_figure(frame, mapping, style)                     → go.Figure
L1  data step           histogram_frame(df, x, color, stat, bins)                   → DataFrame
L0  shared parts        Mapping, Style, roles, facets, rug, marginals, CI band, labels, palette
```

- **L3 is the public API.** It is what the app, widgets, scripts and generated code call.
- **L1 is public too.** It gives the numbers behind a chart (`r.table("summary")`), and people can reuse them in their own plots.
- **L2 and L0 stay internal** in 0.4.x, so they can change. They are the building blocks that keep each plot short.

## 3. Shared vocabulary (L0)

### 3.1 Mapping: the roles

The app's seven dropdowns (X, Y, Color, Facet Col, Facet Row, Size, and Style or Z) become one object. The tools also accept each role as a keyword argument.

```python
@dataclass(frozen=True)
class Mapping:
    x: str | None = None
    y: str | None = None
    color: str | None = None
    facet_col: str | None = None
    facet_row: str | None = None
    size: str | None = None
    style: str | None = None      # symbol (scatter) or dash (lineplot)
    z: str | None = None          # 3D scatter
    columns: tuple[str, ...] = () # pairplot, heatmap, correlation, ridges, missingno

    def used(self) -> list[str]   # every column named, for validation and sampling
```

### 3.2 Style: what every plot shares

```python
@dataclass(frozen=True)
class Style:
    palette: Sequence[str] = px.colors.qualitative.Set2
    orders: Mapping[str, Sequence] = {}   # category order per column (the "Custom Order"); levels left out are dropped
    title: str | None = None              # None: an automatic title, as today
    height: int | None = None             # None: the app's sizing rules (MAIN_PLOT_PX, facet growth)
    opacity: float | None = None
    dayfirst: bool = True                 # when a role holds date text
```

**Category orders.** A column with a pandas `category` dtype uses its categories as the order when `orders` doesn't name it. That keeps the app's rule that the order set on the Load data page is where Custom Order starts.

### 3.3 Sampling

```python
max_rows: int | None = 50_000   # point-per-row plots only (scatter, catplot, pairplot, regression, density 2)
seed: int = 0
```

When a tool samples, it adds a note: "Showing a random sample of 50,000 of N rows". `max_rows=None` uses every row, the same as the app's "Use all rows" checkbox.

### 3.4 Column kinds

Roles accept column kinds: `numeric`, `categorical` or `datetime`.

- **Default:** a column's kind is inferred (`stats.column_kind`, plus `date_values()` for date text).
- **`kinds={"zip": "categorical"}`** overrides it. The app passes its own column types from the Load data page this way.
- **`strict=False`** skips the kind check. It is the API version of "Risk It All".

## 4. Plot specs: the rules as data

`role_options()`, `FACET_PLOTS`, `SAMPLED_PLOTS` and the `'None'` options are rules written as `if` branches. They become one table that the view, the tools, the widgets and the tests all read:

```python
@dataclass(frozen=True)
class Role:
    name: str                       # "x", "y", "color", …
    kinds: frozenset[str]           # accepted column kinds
    required: bool = False

@dataclass(frozen=True)
class PlotSpec:
    name: str                       # "histogram"
    family: str                     # see §6
    roles: tuple[Role, ...]
    facets: bool                    # accepts facet_col / facet_row
    sampled: bool                   # point-per-row: max_rows applies
    tool: Callable[..., Result]     # eda.viz.histogram
    options: tuple[Option, ...]     # its own options (from API_PLAN §7)

def allowed_columns(spec, role, df, kinds=None, strict=True) -> list[str]   # replaces role_options()
def check_mapping(spec, mapping, df, kinds=None, strict=True) -> None        # EDALensError naming role and column
```

The app's "keep the previous X/Y when switching plots" logic stays in the view, but it asks `allowed_columns()` which choices are still valid.

## 5. Shared drawing parts (L0 and L2)

Several plots repeat the same pieces, often in slightly different copies:

| Part | Used by | Function |
|---|---|---|
| Facet grid (levels, panel titles, matching axes) | bars, boxes, lineplot, histogram, density 1/2, scatter, catplot, regression | `facet_panels()` (exists) and a new `apply_facets(fig, …)` |
| Rug ticks | density 1/2, scatter, regression | `rug_trace()` and `add_panel_rugs()` (the latter moves out of the view) |
| Marginals | regression (scatter in px) | `_marginal_traces()` (exists) |
| Mean ± CI as band or error bars | boxes, lineplot, bars | `add_interval(fig, summary, style="band" \| "bars")`, new and merging three copies |
| Value labels on bars | bars | `_bar_labels()` (exists) |
| Jitter and swarm points | boxes, catplot | `jittered_values()` (moves out of the view) |
| Date grouping on X | bars, lineplot | `date_values()`, `group_dates()`, `date_labels()` (exist) |
| Palette and category orders | all | `Style` |

**Rule:** a plot tool runs one data step, one figure builder and a few layers, and adds no traces by itself. That keeps every tool short and the plots consistent.

## 6. Plot tools (L3)

Every tool:

- takes `data` first, then its roles, then keyword-only options;
- accepts the shared `style=`, `orders=`, `palette=`, `title=`, `height=`, `max_rows=`, `kinds=` and `strict=`;
- returns a `Result` with `figures["chart"]`, the data step's frame as `tables["summary"]` (when there is one), and `values["code"]` (§8).

Families group the plots for finer modules and for the menu.

### Comparisons (categorical X)

| Tool | Roles | Options (defaults = the app's) | Table |
|---|---|---|---|
| `bars` | x (cat/date), y? (num), color, facets | `kind="bars" \| "heatmap"`, `agg="sum" \| "mean" \| "median" \| "min" \| "max" \| "count"`, `scale="values" \| "total" \| "within_x" \| "within_color"`, `error="none" \| "sd" \| "ci95"`, `stacked=False`, `labels=True`, `date_group=None` | `bar_summary` |
| `boxes` | x? (cat), y (num), color, facets | `kind="box" \| "violin"`, `points=False` (swarm), `interval=None \| 0.68 \| 0.95 \| 0.99`, `interval_style="points" \| "band"` | per-group stats |
| `catplot` | x (cat), y (num), color, facets | `kind="strip" \| "swarm"`, `marker_size=10` | — |

### Distributions

| Tool | Roles | Options | Table |
|---|---|---|---|
| `histogram` | x (num), color, facets | `multiple="layer" \| "dodge" \| "stack"`, `stat="count" \| "probability" \| "percent" \| "density"`, `element="bars" \| "step"`, `fill=0.3`, `opacity=None`, `common_norm=True`, `cumulative=False`, `bins="auto"` | bin counts |
| `density` | x (num), color, facets | `multiple="layer" \| "stack"`, `common_norm=True`, `cumulative=False`, `rug=False`, `bandwidth="scott"` | the curves on a grid |
| `ridges` | y (cat) or `columns` (num), x (num), color? | `row_height=200` | — |

### Relationships

| Tool | Roles | Options | Table |
|---|---|---|---|
| `scatter` | x, y (num), color, size, style, facets, z? | `opacity=0.8`, `size_max=10`, `size_scale="none" \| "minmax"`, `rug=False`, `projections=False` (3D) | — |
| `density2d` | x, y (num), color, facets | `kind="hist" \| "kde"`, `counts=False`, `rug=False`, `scatter=False`, `gradient=False` | grid |
| `regression` | x, y (num), color, facets | `methods=("polynomial",)`, `order=1`, `ci=0.95`, `lowess_frac=0.66`, `rug=False`, `marginal_x=None`, `marginal_y="same"`, `per_color=True` | `regression_stats` |
| `pairplot` | `columns` (num), color | `diagonal="histogram" \| "density"`, … (fixed when that code is read) | — |
| `correlation` | `columns` (num) | `method="pearson"` | matrix |
| `clustermap` | `columns` (num) | `method="average"` (see the note under the tables) | ordered matrix |
| `heatmap` | x? (cat), `columns` (num) | `colormap="viridis"`, `scaling="none" \| "zscore" \| "minmax"`, `order="original" \| "sort" \| "cluster"`, `sort_by=None`, `descending=False`, `cluster_columns=False`, `variables_on="y" \| "x"` | scaled matrix |

### Time and steps

| Tool | Roles | Options | Table |
|---|---|---|---|
| `lineplot` | x (cat/date/num), y (num), color, style, size (width), facets | `agg="mean" \| … \| "raw"`, `interval=None \| "ci95" \| "ci68" \| "ci99" \| "sd"`, `interval_style="band" \| "bars"`, `markers=True`, `date_group=None` | `line_summary` |
| `candlestick` | x (date/order), y or open/high/low/close | `source="value" \| "ohlc"`, `ohlc=None`, `range_slider=False`, `hide_weekends=None` (auto) | `ohlc_frame` |
| `waterfall` | x, y | `agg="sum" \| "mean"`, `total=True` | `waterfall_frame` |

### Missing data

| Tool | Roles | Options | Table |
|---|---|---|---|
| `missing` | `columns` | `kind="matrix" \| "bars" \| "heatmap" \| "dendrogram"`, `hide_complete=False` | missing counts |

`missing` draws with matplotlib (through missingno) today. To keep the core free of matplotlib, as the 0.4.0 plan proposes, it would get Plotly versions. Matrix, bars and heatmap are simple to redraw; the dendrogram can use scipy plus Plotly. That is decision 3 in §11.

**Clustermap note.** The current Z-score and Standard Scale options rescale each column before correlating. Correlation does not change when a column is rescaled, so those options have no effect today. The plan drops them and adds a `method` option for the linkage instead. That is decision 4 in §11.

## 7. Finer modules (L4)

Today's `--module visualization` stays. Finer choices come from the specs:

```text
edalens --module viz                    every plot (as now)
edalens --module viz.distributions      histogram, density, ridges, boxes
edalens --module viz.comparisons        bars, boxes, catplot
edalens --module viz.relationships      scatter, density2d, regression, pairplot, correlation, clustermap, heatmap
edalens --module viz.time               lineplot, candlestick, waterfall
edalens --module viz.missing            missing
edalens --module viz.histogram          one plot: the Plot dropdown is hidden
edalens --module viz.scatter,regression a list
```

- `modules.py` resolves these through the registry: a family name, a plot name, or a comma list.
- The view gets `plots: Sequence[str]` instead of the fixed `PLOT_TYPES`, and hides the Plot dropdown when there is one.
- The view always keeps the Load data and missing-data pages.

## 8. Code export

`codegen.py` writes plotly-express code today. That code can't reproduce EDALens's finishing touches (bar labels, step outlines, mean markers, facet sizing), and some plots have no code at all.

With tools in place, the "Code" button can emit the call itself:

```python
import pandas as pd
import edalens as eda

df = pd.read_csv("processed_dataset.csv")
eda.viz.histogram(df, x="age", color="sex", stat="density", multiple="stack").figure().show()
```

- The code is produced from `Result.params`, keeping only the non-default options, so it is exact and short for every plot.
- Keep `codegen` as a second "plotly only" choice for people who don't want an edalens dependency? That is decision 5 in §11.

## 9. Tests

### 9.1 Specs and roles (no drawing)

- **`allowed_columns` parity:** for every plot and role, on fixtures with numeric, categorical, date and boolean columns, the result equals today's `role_options()`. The old function is kept in the test file as the reference, then deleted.
- **`check_mapping` errors:**
  - a missing required role, a wrong kind, or an unknown column raises `EDALensError`;
  - the message names the plot, the role and the allowed kinds;
  - `strict=False` accepts any column.
- **Facets:** a plot whose spec has `facets=False` and that receives `facet_col` raises an error in the API (the app keeps its info message).
- **Sampling:** a sampled plot with 60,000 rows draws 50,000 and adds a note; `max_rows=None` draws all; the same seed gives the same sample; non-sampled plots never sample.
- **Orders:** a category dtype gives the order; `orders=` overrides it; levels left out of `orders` are dropped from the figure.

### 9.2 Contract tests (parametrized over every `PlotSpec`)

- Each tool on a mixed fixture with minimal roles returns a `Result` with `figures["chart"]`, and `params` lists every option.
- `values["code"]`, when executed, returns a figure whose traces equal the original's.
- No Streamlit is imported (subprocess check, as in API_PLAN §9.1).
- Every tool accepts `style=` and the shorthand keywords, and gives the same figure either way.
- Every option spec matches the function signature.

### 9.3 Behaviour (examples, many moved from current tests)

Many current tests already cover this behaviour through the app: `test_bars.py`, `test_histogram.py`, `test_lineplot.py`, `test_facets.py`, `test_scatter_3d.py` and `test_visualization_plots.py`. Each moves to call the tool directly, keeping one AppTest smoke test per plot.

- **`bars`:**
  - `scale="within_x"` gives 100% per X;
  - `error="sd"` only with `agg="mean"`;
  - `stacked` only with a color;
  - with dates and `date_group="month"`, one bar per month in date order.
- **`histogram`:**
  - with `stat="density"`, each group's area is 1 when `common_norm=False`;
  - `element="step"` draws outline traces;
  - `cumulative` ends at the total.
- **`lineplot`:** with `interval="ci95"`, the band contains the mean; a numeric X stays in numeric order.
- **`regression`:**
  - `order=2` returns the quadratic coefficients in `summary`;
  - LOWESS with too few points gives a note, not an error.
- **`heatmap`:** `scaling="zscore"` gives columns with mean 0 and SD 1; `order="cluster"` above `MAX_CLUSTER_ROWS` gives a note.
- **`missing`:** the counts table matches `df.isna().sum()`.

### 9.4 The app is unchanged

- All existing Visualization tests pass.
- One parity test per plot drives AppTest with fixed controls, takes the figure JSON, and compares it with the tool's figure. Data and trace types must match; uids are ignored.
- `--module viz.histogram` hides the Plot dropdown; `viz.distributions` shows only its four plots; an unknown name lists the valid families and plots.

## 10. Order of work

Each step leaves the app working and can ship as a 0.4.x release:

| Step | Work |
|---|---|
| 1 | L0: `Mapping`, `Style`, column kinds, `PlotSpec` for all 17 plots, `allowed_columns()` replacing `role_options()` (parity test first) |
| 2 | Shared layers: `apply_facets`, `add_interval`, rugs, jitter moved out of the view |
| 3 | Tools for plots that are already mostly in `plot_utils`: **bars, lineplot, histogram, regression, heatmap, candlestick, waterfall** |
| 4 | **boxes, catplot, scatter (with 3D), density, density2d, ridges** (most inline code today) |
| 5 | **correlation, clustermap, pairplot, missing** (missing: the Plotly versions) |
| 6 | Finer modules (`viz.<family>`, `viz.<plot>`, lists) and code export as tool calls |

`views/visualization.py` shrinks with each step. At the end it holds only app state and the layout of controls, an estimated 400–500 lines.

## 11. Decisions (agreed 2026-12-06)

1. **Names:** `density`, `density2d`, `missing`.
2. **Roles:** `color`.
3. **Missing-data plots:** redrawn in Plotly.
4. **Clustermap:** Z-score and Standard Scale are dropped; a linkage method choice is added.
5. **Code export:** both: the `eda.viz.*` call first, the plotly-only code second.
6. **Families:** as in §6 (boxes in both Comparisons and Distributions).
