"""Visualization as plain functions: no server, no Streamlit.

>>> import edalens as eda
>>> eda.viz.bars(df, x="species", y="body_mass_g", agg="mean", error="ci95")
>>> eda.viz.histogram(df, x="flipper_length_mm", color="species", stat="density", multiple="stack")
>>> eda.viz.regression(df, x="bill_length_mm", y="bill_depth_mm", color="species", order=2)

Every function takes the data first, then its roles (``x``, ``y``, ``color``,
``facet_col``, ``facet_row``, ``size``...), then keyword options, and returns a
:class:`~edalens.result.Result` whose main figure is ``figure("chart")``.

Shared options: ``orders`` ({column: [levels in order]}; levels left out are
dropped; text columns default to their category order, else calendar or
sorted order), ``palette`` (a list of colours) and, for point-per-row plots,
``max_rows`` (a random sample of 50,000 rows by default; None for all) with
``seed``. ``strict=False`` lets any column take any role (the app's "Risk It All").
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import gaussian_kde

from edalens.result import EDALensError, Result
from edalens.utils import stats as core
from edalens.utils.categories import (
    PALETTE,
    add_panel_rugs,
    default_order,
    is_text_like,
    jittered_values,
    levels,
    ordered_categories,
    plain_frame,
    text_columns,
)
from edalens.utils.data_processing import parse_dates
from edalens.utils.plot_utils import (
    ADDITIVE_AGGREGATIONS,
    BAR_AGGREGATIONS,
    BAR_ERRORS,
    BAR_SCALES,
    CANDLE_SOURCES,
    DATE_GROUPS,
    FIT_METHODS,
    HEATMAP_ROW_ORDERS,
    HEATMAP_SCALINGS,
    LINE_AGGREGATIONS,
    LINE_INTERVALS,
    MARGINAL_KINDS,
    density_curve,
    RAW_VALUES,
    _rgba,
    bar_figure,
    bar_summary,
    candlestick_figure,
    date_labels,
    date_values,
    facet_levels,
    facet_panels,
    _fit_traces,
    fill_steps,
    group_dates,
    largest_bars,
    has_weekend_dates,
    histogram_bars,
    histogram_weights,
    line_summary,
    line_widths,
    MAX_CLUSTER_ROWS,
    add_dendrograms,
    cluster_tree,
    leaf_order,
    numeric_heatmap_figure,
    scale_columns,
    ohlc_frame,
    regression_stats,
    rug_trace,
    step_histogram_frame,
    waterfall_figure,
    waterfall_frame,
    free_name,
)

__all__ = [
    "bars",
    "boxes",
    "catplot",
    "histogram",
    "density",
    "ridges",
    "scatter",
    "density2d",
    "regression",
    "pairplot",
    "correlation",
    "clustermap",
    "heatmap",
    "lineplot",
    "candlestick",
    "waterfall",
    "missing",
    "PLOTS",
    "allowed_columns",
    "check_mapping",
]

SAMPLE_ROWS = 50_000
WEBGL_ROWS = (
    1_000  # From here on the points are drawn with WebGL, as Plotly Express does.
)
LINEPLOT_ROW_GAP_PX = 110
GROUP_GAP = 0.3
CI_STYLES = ("points", "band")  # The app's "Points and error bars", "Line and band".
DASHES = ("solid", "dash", "dot", "dashdot", "longdash", "longdashdot")


# -- Plot specs: which columns each role takes --------------------------------------------
@dataclass(frozen=True)
class Role:
    name: str
    kinds: tuple  # "numeric", "categorical", "datetime"
    required: bool = False


@dataclass(frozen=True)
class PlotSpec:
    name: str  # The app's plot name ("density 1").
    tool: str  # The function's name ("density").
    family: str
    roles: tuple
    facets: bool
    sampled: bool

    @property
    def func(self) -> Callable:
        return globals()[self.tool]


CAT, NUM, DATE = "categorical", "numeric", "datetime"


def _spec(name, tool, family, roles, facets, sampled=False):
    return PlotSpec(name, tool, family, tuple(Role(*r) for r in roles), facets, sampled)


PLOTS = {
    s.name: s
    for s in (
        _spec(
            "bars",
            "bars",
            "comparisons",
            [("x", (CAT, DATE, NUM)), ("y", (NUM, CAT, DATE)), ("color", (CAT,))],
            True,
        ),
        _spec(
            "boxes",
            "boxes",
            "comparisons",
            [("x", (CAT, NUM)), ("y", (NUM, CAT)), ("color", (CAT,))],
            True,
        ),
        _spec(
            "lineplot",
            "lineplot",
            "time",
            [("x", (CAT, DATE, NUM), True), ("y", (NUM,), True), ("color", (CAT,))],
            True,
        ),
        _spec(
            "histogram",
            "histogram",
            "distributions",
            [("x", (NUM,), True), ("color", (CAT,))],
            True,
        ),
        _spec(
            "density 1",
            "density",
            "distributions",
            [("x", (NUM,), True), ("color", (CAT,))],
            True,
        ),
        _spec(
            "density 2",
            "density2d",
            "relationships",
            [("x", (NUM,), True), ("y", (NUM,), True), ("color", (CAT,))],
            True,
            sampled=True,
        ),
        _spec(
            "scatter",
            "scatter",
            "relationships",
            [
                ("x", (NUM,), True),
                ("y", (NUM,), True),
                ("color", (CAT,)),
                ("size", (NUM,)),
            ],
            True,
            sampled=True,
        ),
        _spec(
            "catplot",
            "catplot",
            "comparisons",
            [
                ("x", (CAT,), True),
                ("y", (NUM,), True),
                ("color", (CAT,)),
                ("size", (NUM,)),
            ],
            True,
            sampled=True,
        ),
        _spec("missingno", "missing", "missing", [], False),
        _spec("correlation", "correlation", "relationships", [], False),
        _spec("clustermap", "clustermap", "relationships", [], False),
        _spec(
            "pairplot",
            "pairplot",
            "relationships",
            [("color", (CAT,))],
            False,
            sampled=True,
        ),
        _spec(
            "regression",
            "regression",
            "relationships",
            [("x", (NUM,), True), ("y", (NUM,), True), ("color", (CAT,))],
            True,
            sampled=True,
        ),
        _spec(
            "heatmap", "heatmap", "relationships", [("x", (CAT,)), ("y", (NUM,))], False
        ),
        _spec(
            "ridges",
            "ridges",
            "distributions",
            [("x", (NUM,)), ("y", (CAT,)), ("color", (CAT,))],
            False,
        ),
        _spec(
            "candlestick",
            "candlestick",
            "time",
            [("x", (CAT,), True), ("y", (NUM,), True)],
            False,
        ),
        _spec(
            "waterfall",
            "waterfall",
            "time",
            [("x", (CAT,), True), ("y", (NUM,), True)],
            False,
        ),
    )
}
FAMILIES = {
    "comparisons": ("bars", "boxes", "catplot"),
    "distributions": ("histogram", "density 1", "ridges", "boxes"),
    "relationships": (
        "scatter",
        "density 2",
        "regression",
        "pairplot",
        "correlation",
        "clustermap",
        "heatmap",
    ),
    "time": ("lineplot", "candlestick", "waterfall"),
    "missing": ("missingno",),
}
SAMPLED_PLOTS = tuple(n for n, s in PLOTS.items() if s.sampled)
FACET_PLOTS = tuple(n for n, s in PLOTS.items() if s.facets)
# Either axis takes the categories or the numbers, and that decides the direction (axis_roles).
_EITHER_WAY = ("bars", "boxes")
_X_CATEGORICAL = (
    "catplot",
    "lineplot",
    "heatmap",
    "waterfall",
    "candlestick",
)


def plot_name(name: str) -> str:
    """The app's plot name for a plot or function name ("density" -> "density 1")."""
    if name in PLOTS:
        return name
    found = [n for n, s in PLOTS.items() if s.tool == name]
    if not found:
        raise EDALensError(
            f"Unknown plot {name!r}; choose one of: {', '.join(s.tool for s in PLOTS.values())}."
        )
    return found[0]


def allowed_columns(
    plot: str,
    role: str,
    frame: pd.DataFrame,
    numeric: Optional[Sequence] = None,
    categorical: Optional[Sequence] = None,
    strict: bool = True,
) -> list:
    """Columns ``role`` ("x" or "y") may take in ``plot``, None where the role is optional.

    ``numeric``/``categorical``: the column types (None: inferred). ``strict=False``:
    every column (the app's "Risk It All").
    """
    plot = plot_name(plot)
    columns = list(frame.columns)
    numeric = core.numeric_columns(frame) if numeric is None else list(numeric)
    categorical = (
        core.categorical_columns(frame) if categorical is None else list(categorical)
    )
    if plot in _EITHER_WAY and role in ("x", "y"):
        groups = categorical[:]
        if (
            plot == "bars"
        ):  # Datetime columns too: they can be grouped by month, year...
            groups += [
                c
                for c in columns
                if pd.api.types.is_datetime64_any_dtype(frame[c]) and c not in groups
            ]
        first, last = (groups, numeric) if role == "x" else (numeric, groups)
        options = first + [c for c in last if c not in first]
        return [None] + (options if strict and options else columns[:])
    if not strict:
        options = columns[:]
    elif role == "x":
        if plot in _X_CATEGORICAL:
            options = categorical[:] if categorical else columns[:]
            if (
                plot == "lineplot"
            ):  # Datetime columns too: dates can be grouped by month, year...
                options += [
                    c
                    for c in columns
                    if pd.api.types.is_datetime64_any_dtype(frame[c])
                    and c not in options
                ]
            if (
                plot == "lineplot"
            ):  # And numbers: one point per value, in numeric order.
                options += [c for c in numeric if c not in options]
        else:
            options = numeric[:] if numeric else columns[:]
    elif plot == "ridges":
        options = categorical[:] if categorical else columns[:]
    else:
        options = numeric[:] if numeric else columns[:]
    options = options or columns[:]
    if role == "x" and plot == "heatmap":
        options = [None] + [c for c in options if c is not None]
    if role == "y" and plot in ("histogram", "density 1"):
        options = [None]
    return options


def axis_roles(plot: str, frame: pd.DataFrame, x, y, strict: bool = True) -> tuple:
    """(category column or None, number column or None, horizontal) of "bars" or "boxes".

    The side that holds the number is the side the bars or boxes extend along: a number in X
    draws them horizontally. A side set to None has no categories (one box, one bar) or, for
    bars of a category, no number (rows are counted).
    """
    plot = plot_name(plot)
    numeric = core.numeric_columns(frame)
    if plot == "boxes":
        if y in numeric:
            return x, y, False
        if x in numeric:
            return y, x, True
        raise EDALensError(
            "Boxes and violins need a number in X or Y. Choose a numeric column for one of them; "
            "the other can be a category or None."
        )
    if x is None and y is None:
        raise EDALensError("Choose X or Y: a category to count its rows, or a number.")

    def is_number(column):
        return column is not None and pd.api.types.is_numeric_dtype(frame[column])

    groups = [
        c for c in allowed_columns("bars", "x", frame) if c not in (None, *numeric)
    ]
    # With "strict=False", or without any category in the data, numbers in X act as categories.
    loose = not strict or not groups
    if y is None:
        horizontal = not (x in groups or loose)
        return (None, x, True) if horizontal and is_number(x) else (x, None, False)
    if x is None:
        return (None, y, False) if is_number(y) and y not in groups else (y, None, True)
    if is_number(y) and (x in groups or loose) and not (y in groups and is_number(x)):
        return x, y, False
    if is_number(x) and (y in groups or loose):
        return y, x, True
    if is_number(x) and is_number(y):
        raise EDALensError(
            f"Bars need a category, or None, in X or Y; {x!r} and {y!r} are both numbers."
        )
    raise EDALensError(
        f"Bars need a number, or None, in X or Y; {x!r} and {y!r} are both categories. "
        "Put one of them in Color to count their combinations."
    )


def check_mapping(plot: str, frame: pd.DataFrame, strict: bool = True, **roles) -> None:
    """EDALensError when a role names a missing column, a required role is empty, or (strict)
    a column of the wrong kind takes a role."""
    spec = PLOTS[plot_name(plot)]
    for name, column in roles.items():
        if column is not None and column not in frame.columns:
            raise EDALensError(
                f"No column {column!r} for {name} in the {spec.tool} plot; columns: "
                f"{', '.join(map(str, frame.columns))}."
            )
    for role in spec.roles:
        column = roles.get(role.name)
        if column is None:
            if role.required:
                raise EDALensError(
                    f"The {spec.tool} plot needs {role.name} ({' or '.join(role.kinds)} column)."
                )
            continue
        if (
            strict
            and role.name in ("x", "y")
            and column not in allowed_columns(plot, role.name, frame)
        ):
            raise EDALensError(
                f"The {spec.tool} plot takes a {' or '.join(role.kinds)} column for {role.name}; "
                f"{column!r} is not one (strict=False allows any column)."
            )
    if not spec.facets and (roles.get("facet_col") or roles.get("facet_row")):
        raise EDALensError(f"The {spec.tool} plot does not use facet_col or facet_row.")


# -- Shared steps --------------------------------------------------------------------------
def _frame(data) -> tuple:
    if not isinstance(data, pd.DataFrame):
        raise EDALensError(f"Expected a DataFrame, not {type(data).__name__}.")
    return plain_frame(data)


def _resolve_orders(frame, start, columns, orders, sort=True) -> dict:
    """The order of every text column among ``columns``: the one given, else the default."""
    resolved = {}
    for col in dict.fromkeys(c for c in columns if c):
        if col in frame.columns and is_text_like(frame[col]):
            given = (orders or {}).get(col)
            resolved[col] = (
                list(given)
                if given is not None
                else default_order(frame[col], start.get(col), sort)
            )
    return resolved


def _apply_orders(frame, resolved, skip_empty=False) -> None:
    for col, order in resolved.items():
        if skip_empty and not order:
            continue
        frame[col] = ordered_categories(frame[col], order)


def _sample(frame, max_rows, seed, result) -> pd.DataFrame:
    if max_rows is not None and len(frame) > max_rows:
        result.note(
            "info",
            f"Showing a random sample of {max_rows:,} of {len(frame):,} rows (max_rows=None for "
            "every row).",
            "sampled",
        )
        return frame.sample(max_rows, random_state=seed).sort_index()
    return frame


def _choice(name, value, choices: dict):
    """An option's value: its identifier (a key of ``choices``) or the app's label (a value)."""
    if value in choices:
        return choices[value]
    if value in choices.values():
        return value
    key = str(value).strip().lower() if isinstance(value, str) else value
    if key in choices:
        return choices[key]
    raise EDALensError(
        f"Unknown {name} {value!r}; choose one of: {', '.join(map(str, choices))}."
    )


def _code(tool: str, params: dict, defaults: dict) -> str:
    """The call that recreates the chart: ``eda.viz.<tool>(df, ...)``, non-default options only."""
    shown = [
        f"{k}={v!r}" for k, v in params.items() if k not in defaults or defaults[k] != v
    ]
    return (
        "import pandas as pd\nimport edalens as eda\n\n"
        'df = pd.read_csv("processed_dataset.csv")  # Load data page → "Download Processed Data as CSV".\n'
        f"eda.viz.{tool}(df{''.join(', ' + s for s in shown)}).figure().show()\n"
    )


def _result(
    tool: str, title: str, fig, params: dict, defaults: dict, table=None
) -> Result:
    result = Result(f"viz.{tool}", title, params=params)
    result.figures["chart"] = fig
    if table is not None:
        result.tables["summary"] = table
    result.values["code"] = _code(tool, params, defaults)
    return result


def _defaults(func) -> dict:
    import inspect

    return {
        k: p.default
        for k, p in inspect.signature(func).parameters.items()
        if p.default is not p.empty
    }


def _palette(palette):
    return list(palette) if palette else list(PALETTE)


DATE_GROUP_IDS = {
    "as-is": "As is",
    "week": "Week",
    "month": "Month",
    "quarter": "Quarter",
    "year": "Year",
}
BAR_AGG_IDS = {a.lower(): a for a in BAR_AGGREGATIONS}
BAR_SCALE_IDS = dict(zip(("values", "total", "within_x", "within_color"), BAR_SCALES))
BAR_ERROR_IDS = dict(zip(("none", "sd", "ci95"), BAR_ERRORS))


def _x_dates(values, dayfirst):
    """Date values of an X column (None when it does not hold dates), read day first or not."""
    dates = date_values(values)
    if (
        dates is not None
        and not pd.api.types.is_datetime64_any_dtype(values)
        and not dayfirst
    ):
        dates = date_values(values, dayfirst=False)
    return dates


# -- Comparisons ---------------------------------------------------------------------------
def bars(
    data,
    x=None,
    y=None,
    *,
    color=None,
    facet_col=None,
    facet_row=None,
    kind="bars",
    agg=None,
    scale="values",
    error="none",
    stacked=False,
    labels=True,
    date_group=None,
    dayfirst=True,
    top=None,
    orders=None,
    palette=None,
    strict=True,
) -> Result:
    """Bars of rows counted per category, or of a number aggregated per category.

    What ``x`` and ``y`` hold decides the direction, as in seaborn: a category in ``x`` draws
    vertical bars and in ``y`` horizontal ones. The other side is None (rows are counted) or
    the number to aggregate. A number alone is one bar, or one per ``color``.

    ``kind``: "bars" or "heatmap" (X crossed with ``color``). ``agg``: "sum" (default),
    "mean", "median", "min", "max" or "count". ``scale``: "values", "total", "within_x"
    or "within_color" (percentages, for sum and count; "within_x": within each category). ``error``: "none", "sd" or "ci95"
    (with mean). A date category is grouped by ``date_group``: "week", "month", "quarter", "year".
    ``top``: only this many categories, those with the largest bars (their values, percentages
    included, still come from all the rows).
    """
    params = dict(
        x=x,
        y=y,
        color=color,
        facet_col=facet_col,
        facet_row=facet_row,
        kind=kind,
        agg=agg,
        scale=scale,
        error=error,
        stacked=stacked,
        labels=labels,
        date_group=date_group,
        dayfirst=dayfirst,
        top=top,
        orders=orders,
        palette=palette,
        strict=strict,
    )
    frame, start = _frame(data)
    check_mapping(
        "bars",
        frame,
        strict,
        x=x,
        y=y,
        color=color,
        facet_col=facet_col,
        facet_row=facet_row,
    )
    # From here on var_x is the category and var_y the number, whichever axis they are on.
    var_x, var_y, horizontal = axis_roles("bars", frame, x, y, strict)
    hue = color
    tplot = _choice("kind", kind, {"bars": "bars", "heatmap": "heatmap"})
    single = var_x is None
    if single:  # One bar: every row is in the same category.
        if tplot == "heatmap":
            raise EDALensError("The heatmap needs a category in X or Y.")
        var_x = free_name("all", list(frame.columns))
        frame = frame.assign(**{var_x: str(var_y)})
    aggregation = (
        "Count" if var_y is None else _choice("agg", agg or "sum", BAR_AGG_IDS)
    )
    scale = (
        _choice("scale", scale, BAR_SCALE_IDS)
        if aggregation in ADDITIVE_AGGREGATIONS
        else "Values"
    )
    if scale == "Percent within color" and not hue:
        raise EDALensError("scale='within_color' needs a color.")
    error = (
        _choice("error", error, BAR_ERROR_IDS)
        if aggregation == "Mean" and tplot == "bars"
        else "None"
    )
    stacked = bool(stacked) if (hue and tplot == "bars") else False
    show_labels = bool(labels) if tplot == "bars" else True
    PALETTE_ = _palette(palette)

    plot_data = frame.copy()
    if hue is not None and hue != var_x:
        plot_data[hue] = plot_data[hue].astype(str)
    # A date X (datetime column, or text that is all dates) is plotted on a time axis in date
    # order, optionally grouped by week, month, quarter or year.
    x_dates = _x_dates(plot_data[var_x], dayfirst)
    group = None
    if x_dates is not None:
        group = _choice("date_group", date_group or "as-is", DATE_GROUP_IDS)
        plot_data[var_x] = group_dates(x_dates, group)
    if top is not None and top < 1:
        raise EDALensError("top must be 1 or more (None for every bar).")
    # The order of an ID with thousands of values is only needed for the bars that are kept.
    order_later = top is not None and x_dates is None and var_x not in (orders or {})
    category_orders = _resolve_orders(
        plot_data,
        start,
        [
            None if x_dates is not None or order_later else var_x,
            hue if hue != var_x or not order_later else None,
            facet_col,
            facet_row,
        ],
        orders,
    )
    _apply_orders(plot_data, category_orders)

    percent = scale != "Values"
    summary = bar_summary(
        plot_data, var_x, var_y, hue, (facet_col, facet_row), aggregation, scale, error
    )
    if summary.empty:
        raise EDALensError("No rows have values for the chosen X, color and facets.")
    levels_all = summary[var_x].nunique()
    if top is not None and levels_all > top:
        summary = largest_bars(
            summary, var_x, top, aggregation, (hue, facet_col, facet_row)
        )
        if var_x in category_orders:
            kept = set(summary[var_x])
            category_orders[var_x] = [c for c in category_orders[var_x] if c in kept]
    if order_later:
        late = _resolve_orders(summary, start, [var_x], orders)
        _apply_orders(summary, late)
        category_orders = {**late, **category_orders}
    if percent:
        scale_name = scale.replace("within X", "within Y") if horizontal else scale
        value_label = f"{scale_name} (%)"
    elif var_y is None:
        value_label = "Count"
    else:
        value_label = f"{aggregation} of {var_y}"
    what = "Rows" if var_y is None else f"{aggregation} of {var_y}"
    by_x = f"{var_x} ({group.lower()})" if group and group != "As is" else var_x
    title = (
        (what if single else f"{what} by {by_x}")
        + (f"{' by' if single else ' and'} {hue}" if hue and hue != var_x else "")
        + (f" · {scale_name}" if percent else "")
    )

    if tplot == "bars":
        fig = bar_figure(
            summary,
            var_x,
            value_label,
            hue=hue,
            facet_col=facet_col,
            facet_row=facet_row,
            category_orders=category_orders,
            stacked=stacked,
            show_labels=show_labels,
            percent=percent,
            title=title,
            palette=PALETTE_,
            date_group=group,
            horizontal=horizontal,
            single=single,
        )
    else:
        if hue is None or hue == var_x:
            raise EDALensError(
                f"Choose a Color (hue) other than {'Y' if horizontal else 'X'}: the heatmap crosses "
                f"{'Y' if horizontal else 'X'} with it."
            )
        if group:  # Readable row labels in date order.
            summary = summary.sort_values(var_x)
            row_labels = date_labels(summary[var_x], group)
            category_orders[var_x] = list(dict.fromkeys(row_labels))
            summary[var_x] = row_labels
        value = free_name("value", [var_x, hue, facet_col, facet_row])
        table = summary.pivot_table(
            index=var_x, columns=hue, values=value, aggfunc="sum", observed=True
        )
        for axis_name, var in (("index", var_x), ("columns", hue)):
            if var in category_orders:
                keep = [
                    c for c in category_orders[var] if c in getattr(table, axis_name)
                ]
                table = table.reindex(**{axis_name: keep})
        fig = px.imshow(
            table,
            text_auto=".1f" if percent else ".4~g",
            color_continuous_scale="Viridis",
            labels=dict(color=value_label),
            title=title,
            width=800,
            height=600,
            aspect="auto",
        )
        fig.update_xaxes(title=hue, type="category")
        fig.update_yaxes(title=var_x, type="category")
    result = _result("bars", title, fig, params, _defaults(bars), summary)
    if top is not None and levels_all > top:
        result.note(
            "info",
            f"Showing the {top:,} largest of {levels_all:,} bars of {var_x} (top=None for all).",
            "top",
        )
    result.values.update(
        category_orders=category_orders,
        value_label=value_label,
        aggregation=aggregation,
        scale=scale,
        error=error,
        stacked=stacked,
        date_group=group,
        x_dates=x_dates is not None,
        category=var_x,
        number=var_y,
        horizontal=horizontal,
        single=single,
    )
    return result


def boxes(
    data,
    x=None,
    y=None,
    *,
    color=None,
    facet_col=None,
    facet_row=None,
    kind="box",
    points=False,
    interval=None,
    interval_style=None,
    orders=None,
    palette=None,
    strict=True,
) -> Result:
    """Boxes (or violins, ``kind="violin"``) of a number per category.

    What ``x`` and ``y`` hold decides the direction, as in seaborn: the number in ``y`` draws
    vertical boxes and in ``x`` horizontal ones. The other side is a category or None (one
    box, or one per ``color``).

    ``points``: overlay every point. ``interval``: mark each group's mean ± a CI
    (0.68, 0.95 or 0.99) as "points" with error bars or a "band" joining the
    categories (default: points with a color or facets, else band).
    """
    params = dict(
        x=x,
        y=y,
        color=color,
        facet_col=facet_col,
        facet_row=facet_row,
        kind=kind,
        points=points,
        interval=interval,
        interval_style=interval_style,
        orders=orders,
        palette=palette,
        strict=strict,
    )
    frame, start = _frame(data)
    check_mapping(
        "boxes",
        frame,
        False,
        x=x,
        y=y,
        color=color,
        facet_col=facet_col,
        facet_row=facet_row,
    )
    data = frame
    PALETTE_ = _palette(palette)
    categorical_cols = core.categorical_columns(frame)
    hue_used, facet_col_used, facet_row_used = color, facet_col, facet_row
    notes = []
    cat_var, num_var, horizontal = axis_roles("boxes", frame, x, y, strict)
    orientation = "h" if horizontal else "v"
    if strict and cat_var is not None and cat_var not in categorical_cols:
        notes.append(
            f"{'Y' if horizontal else 'X'} variable '{cat_var}' is not categorical. "
            "Treating as no grouping (single box)."
        )
        cat_var = None
    tplot = _choice("kind", kind, {"box": "boxplot", "violin": "violin"})
    swarm_points = bool(points)
    band_interval = interval is not None
    ci_level_value = float(interval) if band_interval else 0.95
    # A color equal to X gives each category one box: nothing to place side by side.
    hue_is_x = bool(hue_used) and hue_used == cat_var
    grouped = bool(hue_used) and not hue_is_x
    busy = bool(facet_col_used or facet_row_used or hue_used)
    if band_interval and cat_var:
        style = interval_style or ("points" if busy else "band")
        ci_style = (
            CI_STYLES[0]
            if _choice("interval_style", style, {"points": "points", "band": "band"})
            == "points"
            else CI_STYLES[1]
        )
    else:
        ci_style = CI_STYLES[0]

    plot_data = data.copy()
    if hue_used is not None and hue_used in plot_data.columns:
        plot_data[hue_used] = plot_data[hue_used].astype(str)
    category_orders = _resolve_orders(
        plot_data, start, [cat_var, hue_used, facet_col_used, facet_row_used], orders
    )
    _apply_orders(plot_data, category_orders)
    for axis_var in (
        category_orders
    ):  # Categories left out of a custom order are left out of the plot.
        plot_data = plot_data[plot_data[axis_var].notna()]

    point_mode = "all" if swarm_points else False
    point_kwargs = dict(
        jitter=0.4, pointpos=0, marker=dict(size=5, opacity=0.5, line=dict(width=0))
    )
    if hue_used:
        groups = levels(plot_data[hue_used])
        if hue_used in category_orders:
            groups = [g for g in category_orders[hue_used] if g in groups]
    elif cat_var:
        groups = levels(plot_data[cat_var])
        if cat_var in category_orders:
            groups = [g for g in category_orders[cat_var] if g in groups]
    else:
        groups = [None]

    fig = go.Figure()
    for i, grp in enumerate(groups):
        if hue_used:
            sub = plot_data[plot_data[hue_used] == grp]
            values = sub[num_var]
        elif cat_var:
            sub = plot_data[plot_data[cat_var] == grp]
            values = sub[num_var]
        else:
            sub = plot_data
            values = sub[num_var]
        trace_name = str(grp) if grp is not None else num_var
        color_ = PALETTE_[i % len(PALETTE_)]
        if orientation == "v":
            if hue_used and cat_var:
                tx, ty = sub[cat_var], values
            elif cat_var:
                tx, ty = None, values
            else:
                tx, ty = [0] * len(values), values
        else:
            if hue_used and cat_var:
                tx, ty = values, sub[cat_var]
            elif cat_var:
                tx, ty = values, None
            else:
                tx, ty = values, [0] * len(values)
        common = dict(
            name=trace_name, marker_color=color_, legendgroup=trace_name, **point_kwargs
        )
        if grouped:
            common.update(
                offsetgroup=trace_name, alignmentgroup="True"
            )  # Means align with these.
        if tx is not None:
            common["x"] = tx
        if ty is not None:
            common["y"] = ty
        if orientation == "h":
            common["orientation"] = "h"
        if tplot == "boxplot":
            fig.add_trace(go.Box(**common, boxpoints=point_mode))
        else:
            fig.add_trace(
                go.Violin(
                    **common,
                    points=point_mode,
                    box_visible=True,
                    meanline_visible=True,
                    spanmode="hard",  # Each violin ends at its own smallest and largest value.
                )
            )

    single_var = cat_var is None
    faceted = bool(facet_col_used or facet_row_used)
    SINGLE_SLOT = num_var  # Faceted single boxes sit on this one category.

    def mean_ci_traces(frame_, showlegend=True):
        """Mean ± CI per category (a line and band) or per group (a marker and error bar)."""
        from scipy import stats as _stats

        z = _stats.norm.ppf(1 - (1 - ci_level_value) / 2)
        traces = []
        if cat_var:
            cat_order = category_orders.get(
                cat_var, sorted(plot_data[cat_var].dropna().unique().tolist())
            )
            as_points = ci_style == CI_STYLES[0]
            # Color equal to X: points take each category's color; a line joins all categories.
            split = grouped or (hue_is_x and as_points)
            line_groups = levels(plot_data[hue_used]) if split else [None]
            if split and hue_used in category_orders:
                line_groups = [g for g in category_orders[hue_used] if g in line_groups]
            for li, lgrp in enumerate(line_groups):
                sub_lg = (
                    frame_[frame_[hue_used] == lgrp] if lgrp is not None else frame_
                )
                cats, means, lo, hi = [], [], [], []
                for cat in cat_order:
                    vals = sub_lg.loc[sub_lg[cat_var] == cat, num_var].dropna()
                    if len(vals) < 2:  # No CI: left out, so the band stays one shape.
                        continue
                    m, se = vals.mean(), _stats.sem(vals)
                    cats.append(cat)
                    means.append(m)
                    lo.append(m - z * se)
                    hi.append(m + z * se)
                if not cats:
                    continue
                group_label = str(lgrp) if lgrp is not None else num_var
                color_ = PALETTE_[li % len(PALETTE_)] if lgrp is not None else "black"
                group = (
                    dict(offsetgroup=group_label, alignmentgroup="True")
                    if grouped
                    else {}
                )
                if (
                    grouped and orientation == "h"
                ):  # Side by side along Y, as the boxes.
                    group["orientation"] = "h"
                if as_points:
                    err = [h - m for h, m in zip(hi, means)]
                    bar = dict(
                        type="data", array=err, color=color_, thickness=2, width=6
                    )
                    marker = dict(
                        size=10, color=color_, line=dict(width=1.5, color="white")
                    )
                    axes = (
                        dict(x=cats, y=means, error_y=bar)
                        if orientation == "v"
                        else dict(x=means, y=cats, error_x=bar)
                    )
                    traces.append(
                        go.Scatter(
                            **axes,
                            mode="markers",
                            marker=marker,
                            name=f"{group_label} mean ± CI",
                            legendgroup=group_label,
                            showlegend=showlegend,
                            **group,
                        )
                    )
                    continue
                if orientation == "v":
                    xs_line, ys_line, xs_band, ys_band = (
                        cats,
                        means,
                        cats + cats[::-1],
                        hi + lo[::-1],
                    )
                else:
                    xs_line, ys_line, xs_band, ys_band = (
                        means,
                        cats,
                        hi + lo[::-1],
                        cats + cats[::-1],
                    )
                traces.append(
                    go.Scatter(
                        x=xs_band,
                        y=ys_band,
                        mode="lines",
                        fill="toself",
                        fillcolor=_rgba(color_, 0.15)
                        if lgrp is not None
                        else "rgba(0,0,0,0.15)",
                        line=dict(width=0),
                        hoverinfo="skip",
                        showlegend=False,
                        legendgroup=group_label,
                        **group,
                    )
                )
                traces.append(
                    go.Scatter(
                        x=xs_line,
                        y=ys_line,
                        mode="lines+markers",
                        line=dict(color=color_, width=2),
                        marker=dict(
                            size=8, color=color_, line=dict(width=1, color="white")
                        ),
                        name=f"{group_label} mean",
                        legendgroup=group_label,
                        showlegend=showlegend,
                        **group,
                    )
                )
            return traces
        hue_groups = levels(plot_data[hue_used]) if hue_used else [None]
        if hue_used and hue_used in category_orders:
            hue_groups = [g for g in category_orders[hue_used] if g in hue_groups]
        n_groups = len(hue_groups)
        for hi_, hgrp in enumerate(hue_groups):
            sub_hg = frame_[frame_[hue_used] == hgrp] if hgrp is not None else frame_
            vals = sub_hg[num_var].dropna()
            if len(vals) < 2:
                continue
            m, err = vals.mean(), z * _stats.sem(vals)
            label = str(hgrp) if hgrp is not None else num_var
            marker = dict(
                size=12,
                color="crimson",
                symbol="circle",
                line=dict(width=2, color="white"),
            )
            bar = dict(type="data", array=[err], color="crimson", thickness=3, width=8)
            # Faceted (Plotly Express) boxes share one category; offsetgroup lines markers up with them.
            pos = (
                SINGLE_SLOT
                if faceted
                else (
                    0
                    if n_groups == 1
                    else (hi_ - (n_groups - 1) / 2) * (0.8 / n_groups)
                )
            )
            group = (
                dict(offsetgroup=label, alignmentgroup="True")
                if (faceted and hue_used)
                else {}
            )
            if orientation == "v":
                traces.append(
                    go.Scatter(
                        x=[pos],
                        y=[m],
                        mode="markers",
                        marker=marker,
                        error_y=bar,
                        name=f"{label} mean",
                        legendgroup=label,
                        showlegend=showlegend,
                        **group,
                    )
                )
            else:
                traces.append(
                    go.Scatter(
                        x=[m],
                        y=[pos],
                        mode="markers",
                        marker=marker,
                        error_x=bar,
                        name=f"{label} mean",
                        legendgroup=label,
                        showlegend=showlegend,
                        **group,
                    )
                )
        return traces

    if band_interval and not faceted:
        for trace in mean_ci_traces(plot_data):
            fig.add_trace(trace)
    if band_interval and grouped and (faceted or cat_var):
        fig.update_layout(
            scattermode="group",
            scattergap=GROUP_GAP,
            boxgap=GROUP_GAP,
            violingap=GROUP_GAP,
        )
    fig.update_layout(
        width=400 if (single_var and orientation == "v") else 800,
        height=300 if (single_var and orientation == "h") else 600,
        boxmode="group" if grouped else "overlay",
        violinmode="group" if grouped else "overlay",
    )
    value_axis, category_axis = (
        (fig.update_yaxes, fig.update_xaxes)
        if orientation == "v"
        else (fig.update_xaxes, fig.update_yaxes)
    )
    value_axis(title_text=num_var)
    if cat_var:
        category_axis(title_text=cat_var)
    if single_var:
        if orientation == "v":
            fig.update_xaxes(showticklabels=False, title_text="", range=[-0.5, 0.5])
        else:
            fig.update_yaxes(showticklabels=False, title_text="", range=[-0.5, 0.5])
    elif cat_var in category_orders:
        # With a hue, each trace carries its own categories and Plotly would order the axis by
        # first appearance; pin it to the custom order.
        axis = dict(
            categoryorder="array",
            categoryarray=[
                c for c in category_orders[cat_var] if c in levels(plot_data[cat_var])
            ],
        )
        if orientation == "v":
            fig.update_xaxes(**axis)
        else:
            fig.update_yaxes(**axis)

    if faceted:
        facet_data = plot_data.copy()
        # Facet panels in a fixed order, so the overlays find their panel (see facet_panels).
        facet_orders = dict(category_orders)
        for facet in (facet_col_used, facet_row_used):
            if facet and facet not in facet_orders:
                facet_orders[facet] = facet_levels(facet_data, facet)
        slot = "__edalens_slot__"
        if single_var:  # One category per panel, so markers can line up with the boxes.
            facet_data[slot] = SINGLE_SLOT
        num_axis, cat_axis = ("y", "x") if orientation == "v" else ("x", "y")
        plot_kwargs = dict(
            data_frame=facet_data,
            color_discrete_sequence=PALETTE_,
            width=800,
            height=600,
            category_orders=facet_orders,
            labels={slot: ""} if single_var else None,
        )
        plot_kwargs[num_axis] = num_var
        plot_kwargs[cat_axis] = slot if single_var else cat_var
        if hue_used:
            plot_kwargs["color"] = hue_used
        if facet_col_used:
            plot_kwargs["facet_col"] = facet_col_used
        if facet_row_used:
            plot_kwargs["facet_row"] = facet_row_used
        shown = "all" if swarm_points else False
        fig = (
            px.box(**plot_kwargs, points=shown)
            if tplot == "boxplot"
            else px.violin(**plot_kwargs, box=True, points=shown)
        )
        if swarm_points:
            fig.update_traces(**point_kwargs)
        if not grouped:
            # Plotly Express groups the panels' single boxes into slots, which squeezes each box
            # off its category; overlay keeps them centred.
            fig.update_layout(boxmode="overlay", violinmode="overlay")
        if tplot == "violin":
            fig.update_traces(spanmode="hard")
        if band_interval:
            _, _, panels = facet_panels(
                facet_data, facet_col_used, facet_row_used, facet_orders, bottom_up=True
            )
            for i, (row, col, subset, _) in enumerate(panels):
                for trace in mean_ci_traces(subset, showlegend=i == 0):
                    fig.add_trace(trace, row=row, col=col)
            if grouped:
                fig.update_layout(
                    scattermode="group",
                    scattergap=GROUP_GAP,
                    boxgap=GROUP_GAP,
                    violingap=GROUP_GAP,
                )
    if horizontal:  # The first category, or color, at the top.
        fig.update_yaxes(autorange="reversed")
        if cat_var in category_orders:
            present = levels(plot_data[cat_var])
            fig.update_yaxes(
                categoryorder="array",
                categoryarray=[c for c in category_orders[cat_var] if c in present],
            )

    title = f"{'Boxplot' if tplot == 'boxplot' else 'Violin plot'} of {num_var}" + (
        f" by {cat_var}" if cat_var else ""
    )
    result = _result("boxes", title, fig, params, _defaults(boxes))
    for text in notes:
        result.note("warning", text, "x_not_categorical")
    result.values.update(
        category_orders=category_orders,
        single=single_var,
        x_used=num_var if horizontal else cat_var,
        y_used=cat_var if horizontal else num_var,
        horizontal=horizontal,
    )
    return result


def catplot(
    data,
    x,
    y,
    *,
    color=None,
    facet_col=None,
    facet_row=None,
    size=None,
    kind="strip",
    marker_size=10,
    orders=None,
    palette=None,
    max_rows=SAMPLE_ROWS,
    seed=0,
    strict=True,
) -> Result:
    """Every row as a point per category of ``x``: "strip" (Plotly's jitter) or "swarm"
    (wider jitter); ``size`` scales the points by a numeric column, leaving out rows without a
    value in it."""
    params = dict(
        x=x,
        y=y,
        color=color,
        facet_col=facet_col,
        facet_row=facet_row,
        size=size,
        kind=kind,
        marker_size=marker_size,
        orders=orders,
        palette=palette,
        max_rows=max_rows,
        seed=seed,
        strict=strict,
    )
    frame, start = _frame(data)
    check_mapping(
        "catplot",
        frame,
        strict,
        x=x,
        y=y,
        color=color,
        facet_col=facet_col,
        facet_row=facet_row,
        size=size,
    )
    kind = _choice("kind", kind, {"strip": "strip", "swarm": "swarm"})
    PALETTE_ = _palette(palette)
    result = Result("viz.catplot", "Catplot", params=params)
    plot_data = _sample(frame, max_rows, seed, result)
    var_x, var_y = x, y
    hue = color if color else "None"
    col = facet_col if facet_col else "None"
    row = facet_row if facet_row else "None"
    size_var = size if size else "None"
    category_orders = _resolve_orders(
        plot_data, start, [x, y, color, facet_col, facet_row], orders
    )
    category_orders = {k: v for k, v in category_orders.items() if v}
    _apply_orders(plot_data, category_orders)
    for v_name in (
        category_orders
    ):  # Categories left out of a custom order are left out of the plot.
        plot_data = plot_data[plot_data[v_name].notna()]
    sized = size_var != "None" and pd.api.types.is_numeric_dtype(plot_data[size_var])
    rng = np.random.default_rng(seed)
    faceted = col != "None" or row != "None"
    marker = dict(size=marker_size)
    if (
        sized
    ):  # Like scatter: no point without a size, and one scale for the whole chart.
        plot_data = plot_data[plot_data[size_var].notna()]
        largest = plot_data[size_var].abs().max()
        marker = dict(
            sizemode="area",
            sizeref=2.0 * largest / 15.0**2 if largest > 0 else 1,
            sizemin=4,
        )
    # Sized points are drawn as a scatter: Plotly's strip takes a single size.
    jittered = kind == "swarm" or (sized and not faceted)
    ticks = None
    if jittered:
        places = plot_data[var_x]
        if not pd.api.types.is_numeric_dtype(places):
            # From the whole data, so a panel without a category keeps the others in place.
            ticks = levels(places)
            places = places.map({v: i for i, v in enumerate(ticks)}).astype(float)
        place = free_name("_place", plot_data.columns)
        plot_data = plot_data.assign(**{place: jittered_values(places, 0.3, rng)})

    if faceted or sized:
        col_vals = levels(plot_data[col]) if col != "None" else [None]
        row_vals = levels(plot_data[row]) if row != "None" else [None]
        n_cols, n_rows = max(len(col_vals), 1), max(len(row_vals), 1)
        fig = make_subplots(
            rows=n_rows,
            cols=n_cols,
            subplot_titles=[
                f"{row}: {r} | {col}: {c}"
                if row != "None" and col != "None"
                else f"{col}: {c}"
                if col != "None"
                else f"{row}: {r}"
                if row != "None"
                else ""
                for r in row_vals
                for c in col_vals
            ],
            shared_yaxes=True,
            shared_xaxes=True,
            horizontal_spacing=0.1,
            vertical_spacing=0.12,
        )
        hue_values = levels(plot_data[hue]) if hue != "None" else [None]
        color_map = {
            hv: PALETTE_[idx % len(PALETTE_)] for idx, hv in enumerate(hue_values)
        }
        for i_row, row_val in enumerate(row_vals):
            for i_col, col_val in enumerate(col_vals):
                row_idx, col_idx = i_row + 1, i_col + 1
                sub_data = plot_data
                if row != "None":
                    sub_data = sub_data[sub_data[row] == row_val]
                if col != "None":
                    sub_data = sub_data[sub_data[col] == col_val]
                if sub_data.empty:
                    continue
                for hue_val in hue_values:
                    subset = (
                        sub_data
                        if hue_val is None
                        else sub_data[sub_data[hue] == hue_val]
                    )
                    if subset.empty:
                        continue
                    scatter = go.Scatter(
                        x=subset[place] if jittered else subset[var_x],
                        y=subset[var_y],
                        mode="markers",
                        name=str(hue_val) if hue_val else "Points",
                        marker=dict(
                            marker,
                            color=color_map[hue_val],
                            size=subset[size_var].abs() if sized else marker_size,
                        ),
                        showlegend=(row_idx == 1 and col_idx == 1),
                        legendgroup=str(hue_val) if hue_val else None,
                    )
                    fig.add_trace(scatter, row=row_idx, col=col_idx)
        fig.update_layout(
            width=800,
            height=400 * n_rows if faceted else 600,
            title="Catplot with Faceting" if faceted else None,
            showlegend=faceted or hue != "None",
            legend_title=hue if hue != "None" else None,
        )
        if ticks is not None:
            fig.update_xaxes(
                tickvals=list(range(len(ticks))), ticktext=[str(t) for t in ticks]
            )
        if not faceted:
            fig.update_layout(xaxis_title=var_x, yaxis_title=var_y)
    else:
        fig = px.strip(
            plot_data,
            x=var_x,
            y=var_y,
            color=hue if hue != "None" else None,
            color_discrete_sequence=PALETTE_,
            category_orders=category_orders,
            width=800,
            height=600,
        )
        fig.update_traces(marker=marker)
        if kind == "swarm":
            fig.update_traces(jitter=0.3)
    result.figures["chart"] = fig
    result.values.update(
        code=_code("catplot", params, _defaults(catplot)),
        category_orders=category_orders,
    )
    return result


# -- Distributions -------------------------------------------------------------------------
HISTOGRAM_STATS = ("count", "probability", "percent", "density")


def histogram(
    data,
    x,
    *,
    color=None,
    facet_col=None,
    facet_row=None,
    multiple="layer",
    stat="count",
    element="bars",
    fill=0.3,
    opacity=None,
    common_norm=False,
    cumulative=False,
    orders=None,
    palette=None,
    strict=True,
) -> Result:
    """A histogram of numeric ``x``. ``multiple``: "layer", "dodge" or "stack" colors.
    ``stat``: "count", "probability", "percent" or "density". ``element``: "bars" or
    "step" outlines (``fill``: their fill opacity). ``opacity``: of the bars (None: 0.6
    layered, else 1). ``common_norm``: normalize all colors of a panel together."""
    params = dict(
        x=x,
        color=color,
        facet_col=facet_col,
        facet_row=facet_row,
        multiple=multiple,
        stat=stat,
        element=element,
        fill=fill,
        opacity=opacity,
        common_norm=common_norm,
        cumulative=cumulative,
        orders=orders,
        palette=palette,
        strict=strict,
    )
    frame, start = _frame(data)
    check_mapping(
        "histogram",
        frame,
        strict,
        x=x,
        color=color,
        facet_col=facet_col,
        facet_row=facet_row,
    )
    multiple = _choice(
        "multiple", multiple, {m: m for m in ("layer", "dodge", "stack")}
    )
    stat = _choice("stat", stat, {s: s for s in HISTOGRAM_STATS})
    element = _choice("element", element, {"bars": "bars", "step": "step"})
    PALETTE_ = _palette(palette)
    var_x, hue_used = x, color
    fill_alpha = float(fill) if element == "step" else 0.0
    bar_opacity = (
        (opacity if opacity is not None else (0.6 if multiple == "layer" else 1.0))
        if element == "bars"
        else 1.0
    )
    common_norm = bool(common_norm) and stat != "count" and hue_used is not None
    plot_data = frame.copy()
    if hue_used is not None and hue_used in plot_data.columns:
        plot_data[hue_used] = plot_data[hue_used].astype(str)
    category_orders = _resolve_orders(
        plot_data, start, [var_x, hue_used, facet_col, facet_row], orders
    )
    _apply_orders(plot_data, category_orders)
    result = Result("viz.histogram", f"Histogram of {var_x}", params=params)
    if element == "step":
        # Outlines on shared bins, in the palette and color order, with facets.
        steps = step_histogram_frame(
            plot_data,
            var_x,
            hue_used,
            (facet_col, facet_row),
            stat=stat,
            cumulative=cumulative,
            stacked=multiple == "stack",
            common_norm=common_norm,
        )
        height = free_name("value", [var_x, hue_used, facet_col, facet_row])
        fig = px.line(
            steps,
            x=var_x,
            y=height,
            color=hue_used,
            line_shape="hv",
            facet_col=facet_col,
            facet_row=facet_row,
            category_orders=category_orders,
            color_discrete_sequence=PALETTE_,
            width=800,
            height=600,
            labels={height: stat.capitalize()},
            title=f"Step histogram of {var_x}",
        )
        fig.update_traces(line_width=2)
        fill_steps(fig, fill_alpha)
        if multiple == "dodge":
            result.note(
                "note",
                "Step outlines are drawn on top of each other; dodge applies to bars.",
                "dodge_steps",
            )
    elif common_norm:
        # Plotly's histnorm normalizes each color alone; weights normalize per panel instead.
        facets = (facet_col, facet_row)
        weight = free_name("_weight", plot_data.columns)
        plot_data[weight], edges = histogram_weights(
            plot_data, var_x, facets, stat, cumulative
        )
        fig = px.histogram(
            plot_data,
            x=var_x,
            y=weight,
            histfunc="sum",
            color=hue_used,
            facet_col=facets[0],
            facet_row=facets[1],
            cumulative=cumulative,
            category_orders=category_orders,
            color_discrete_sequence=PALETTE_,
            width=800,
            height=600,
            labels={weight: stat.capitalize()},
        )
        if edges is not None:
            fig.update_traces(
                xbins=dict(start=edges[0], end=edges[-1], size=edges[1] - edges[0])
            )
        fig.for_each_yaxis(
            lambda axis: axis.update(title_text=stat.capitalize())
            if axis.title.text
            else None
        )
        histogram_bars(fig, multiple, bar_opacity)
    else:
        fig = px.histogram(
            plot_data,
            x=var_x,
            color=hue_used,
            facet_col=facet_col,
            facet_row=facet_row,
            histnorm=stat if stat != "count" else None,
            cumulative=cumulative,
            category_orders=category_orders,
            color_discrete_sequence=PALETTE_,
            width=800,
            height=600,
        )
        histogram_bars(fig, multiple, bar_opacity)
    result.figures["chart"] = fig
    result.values.update(
        code=_code("histogram", params, _defaults(histogram)),
        category_orders=category_orders,
        bar_opacity=bar_opacity,
        common_norm=common_norm,
    )
    return result


def density(
    data,
    x,
    *,
    color=None,
    facet_col=None,
    facet_row=None,
    multiple="layer",
    common_norm=False,
    cumulative=False,
    rug=False,
    orders=None,
    palette=None,
    strict=True,
) -> Result:
    """Kernel density curves of numeric ``x`` (per color, in facet panels). ``multiple``:
    "layer" or "stack". ``common_norm``: each curve's area is its share of the panel.
    ``rug``: a tick under the curves for each value."""
    params = dict(
        x=x,
        color=color,
        facet_col=facet_col,
        facet_row=facet_row,
        multiple=multiple,
        common_norm=common_norm,
        cumulative=cumulative,
        rug=rug,
        orders=orders,
        palette=palette,
        strict=strict,
    )
    frame, start = _frame(data)
    check_mapping(
        "density 1",
        frame,
        strict,
        x=x,
        color=color,
        facet_col=facet_col,
        facet_row=facet_row,
    )
    multiple = _choice("multiple", multiple, {"layer": "layer", "stack": "stack"})
    PALETTE_ = _palette(palette)
    var_x = x
    hue_var = color if color else "None"
    facet_col = facet_col if facet_col else "None"
    facet_row = facet_row if facet_row else "None"
    common_norm = bool(common_norm) and hue_var != "None"
    plot_data = frame.copy()
    category_orders = _resolve_orders(
        plot_data,
        start,
        [c for c in (var_x, hue_var, facet_col, facet_row) if c != "None"],
        orders,
    )
    _apply_orders(plot_data, category_orders)

    facets = []
    facet_active = (facet_col != "None") or (facet_row != "None")
    if facet_active:
        facets = [col for col in [facet_row, facet_col] if col != "None"]
        filtered_plot_data = plot_data.copy()
        for facet in facets:
            if facet in category_orders and category_orders[facet]:
                filtered_plot_data = filtered_plot_data[
                    filtered_plot_data[facet].isin(category_orders[facet])
                ]
            filtered_plot_data = filtered_plot_data.dropna(subset=[facet])
        if not filtered_plot_data.empty:
            facet_combinations = filtered_plot_data[facets].drop_duplicates()
            for facet in facets:
                if facet in category_orders:
                    facet_combinations[facet] = ordered_categories(
                        facet_combinations[facet], category_orders[facet]
                    )
            facet_combinations = facet_combinations.sort_values(by=facets)
            n_rows = (
                facet_combinations[facet_row].nunique() if facet_row != "None" else 1
            )
            n_cols = (
                facet_combinations[facet_col].nunique() if facet_col != "None" else 1
            )
        else:
            facet_combinations = pd.DataFrame([{}])
            n_rows, n_cols, facet_active = 1, 1, False
    else:
        n_rows, n_cols = 1, 1

    subplot_titles = []
    if facet_active and facets:
        for _, row in facet_combinations.iterrows():
            title = []
            if facet_row != "None":
                title.append(f"{facet_row}: {row[facet_row]}")
            if facet_col != "None":
                title.append(f"{facet_col}: {row[facet_col]}")
            subplot_titles.append(" | ".join(title))
    if facet_active and subplot_titles:
        fig = make_subplots(
            rows=n_rows,
            cols=n_cols,
            subplot_titles=subplot_titles,
            horizontal_spacing=0.08,
            vertical_spacing=0.1,
            shared_xaxes=True,
        )
    else:
        fig = make_subplots(
            rows=1,
            cols=1,
            horizontal_spacing=0.08,
            vertical_spacing=0.1,
            shared_xaxes=True,
        )
        n_rows, n_cols = 1, 1
    values_x = plot_data[var_x].dropna()
    if values_x.empty:
        raise EDALensError(f"{var_x} has no values to draw.")
    x_range = np.linspace(values_x.min(), values_x.max(), 200)
    if (
        facet_active
        and facets
        and not facet_combinations.empty
        and not facet_combinations.equals(pd.DataFrame([{}]))
    ):
        facet_groups = [
            (
                tuple(row[facets]),
                filtered_plot_data[
                    (filtered_plot_data[facets].eq(row[facets]).all(axis=1))
                    if len(facets) > 1
                    else (filtered_plot_data[facets[0]] == row[facets[0]])
                ],
            )
            for _, row in facet_combinations.iterrows()
        ]
    else:
        facet_groups = [((), plot_data)]

    rugs = []  # (row, col, values, color, name): drawn under the curves once their height is known.
    for idx, (facet_vals, group_df) in enumerate(facet_groups):
        if facet_active and facets:
            if group_df.empty:
                continue
            facet_vals = (
                list(facet_vals) if isinstance(facet_vals, tuple) else [facet_vals]
            )
            row_idx = (
                list(facet_combinations[facet_row].unique()).index(facet_vals[0]) + 1
                if facet_row != "None"
                else 1
            )
            col_idx = (
                list(facet_combinations[facet_col].unique()).index(facet_vals[-1]) + 1
                if facet_col != "None"
                else 1
            )
        else:
            row_idx, col_idx = 1, 1
        hue_values = levels(group_df[hue_var]) if hue_var != "None" else [None]
        if hue_var != "None" and hue_var in category_orders:
            hue_values = [v for v in category_orders[hue_var] if v in hue_values]
        offset = 0
        for j, hue_val in enumerate(hue_values):
            subset = (
                group_df[group_df[hue_var] == hue_val]
                if hue_var != "None"
                else group_df
            )
            x_data = subset[var_x].dropna()
            name = f"{hue_val}" if hue_var != "None" else str(var_x)
            if rug and len(x_data):
                rugs.append(
                    (row_idx, col_idx, x_data, PALETTE_[j % len(PALETTE_)], name)
                )
            if len(x_data) < 2:
                continue
            try:
                curve = gaussian_kde(x_data)(x_range)
                if cumulative:
                    curve = np.cumsum(curve)
                    curve = curve / curve[-1]
                if common_norm:  # This color's share of the panel's values.
                    curve = (
                        curve
                        * len(x_data)
                        / group_df.dropna(subset=[hue_var])[var_x].notna().sum()
                    )
                y_values = curve + offset if multiple == "stack" else curve
                fig.add_trace(
                    go.Scatter(
                        x=x_range,
                        y=y_values,
                        mode="lines",
                        fill="tozeroy" if multiple == "stack" else None,
                        name=name,
                        line=dict(color=PALETTE_[j % len(PALETTE_)]),
                        showlegend=(idx == 0),
                    ),
                    row=row_idx,
                    col=col_idx,
                )
                if multiple == "stack":
                    offset += y_values.max()
            except Exception:  # A constant group has no density.
                continue
    if rugs:
        top = max(
            (max(t.y) for t in fig.data if t.y is not None and len(t.y)), default=1.0
        )
        for row_i, col_i, values, color_, name in rugs:
            fig.add_trace(
                rug_trace(values, "x", -0.05 * top, color_, name), row=row_i, col=col_i
            )
    fig.update_layout(
        title=f"Density Plot of {var_x}",
        width=900,
        height=300 * max(n_rows, 1),
        showlegend=True,
    )
    result = _result(
        "density", f"Density Plot of {var_x}", fig, params, _defaults(density)
    )
    result.values["category_orders"] = category_orders
    return result


RIDGE_STYLE_IDS = {"panels": "Separate panels", "overlap": "Overlapping lines"}
MAX_OVERLAP_ROWS = 400
MAX_RIDGE_STEPS = 500  # More distinct x values than this are averaged in bins.


def _ridge_density(values, grid=None) -> tuple:
    """(x, density scaled to a maximum of 1, the density), empty when there is no curve."""
    values = values.dropna()
    if values.nunique() < 2:
        return np.array([]), np.array([]), np.array([])
    if grid is None:
        grid = np.linspace(values.min(), values.max(), 200)
    curve = gaussian_kde(values)(grid)
    return grid, curve / curve.max(), curve


def _ridge_rows(data, x, y, value, hue, y_levels, result) -> list:
    """[(row label, [(hue level, x, height from 0 to 1, original value)])] in row order."""
    data = data.dropna(subset=[x] if value is None else [x, value])
    if data.empty:
        raise EDALensError(
            f"No rows with values in {x}{f' and {value}' if value else ''}."
        )
    groups = [y] if hue is None else [y, hue]
    if value is None:
        if not pd.api.types.is_numeric_dtype(data[x]):
            raise EDALensError(f"The ridge plot needs a numeric x; {x!r} is not one.")
        grid = np.linspace(data[x].min(), data[x].max(), 200)
        curves = {
            key: _ridge_density(part[x], grid)
            for key, part in data.groupby(groups, observed=True)
        }
    else:
        steps = data[x]
        if pd.api.types.is_numeric_dtype(steps) and steps.nunique() > MAX_RIDGE_STEPS:
            edges = np.linspace(steps.min(), steps.max(), 201)
            middles = (edges[:-1] + edges[1:]) / 2
            bins = np.clip(np.searchsorted(edges, steps, side="right") - 1, 0, 199)
            steps = pd.Series(middles[bins], index=data.index)
            result.note(
                "note",
                f"{x} has many distinct values: each point is the mean in one of 200 equal bins.",
                "binned_x",
            )
        means = (
            data[value]
            .groupby([data[g] for g in groups] + [steps.rename("_step")], observed=True)
            .mean()
            .unstack("_step")
            .sort_index(axis=1)
        )
        low, high = np.nanmin(means.to_numpy()), np.nanmax(means.to_numpy())
        heights = (means - low) / ((high - low) or 1)
        curves = {
            key if isinstance(key, tuple) else (key,): (
                means.columns.to_numpy(),
                heights.loc[key].to_numpy(),
                means.loc[key].to_numpy(),
            )
            for key in means.index
        }
    hues = [None] if hue is None else levels(data[hue])
    empty = (np.array([]),) * 3
    return [
        (
            str(level),
            [
                (h, *curves.get((level,) if h is None else (level, h), empty))
                for h in hues
            ],
        )
        for level in y_levels
    ]


def _overlap_figure(
    rows, hues, palette, by_row_color, peak, spacing, dark, value_name, align_labels
) -> go.Figure:
    """The rows in one panel, first at the top; each one covers the rows behind it."""
    ink, paper = ("white", "black") if dark else ("black", "white")
    if peak <= 0 or spacing < 0:
        raise EDALensError("peak must be above 0 and spacing 0 or more.")
    n = len(rows)
    spacing = spacing or min(80, max(6, 600 / (n + peak)))
    fig = go.Figure()
    named = set()
    label_at = {}
    for idx, (label, curves) in enumerate(rows):
        base = n - 1 - idx
        label_at[idx] = base
        curves = [c for c in curves if len(c[1])]
        if not curves:
            continue
        # One shape under the row's highest curve, in the background colour.
        x_values = curves[0][1]
        top = np.max([np.nan_to_num(c[2]) for c in curves], axis=0)
        if align_labels:  # Where the line starts, which is not the base when it dips.
            starts = [c[2][np.isfinite(c[2])][:1] for c in curves]
            label_at[idx] = base + peak * float(np.mean(np.concatenate(starts)))
        fig.add_trace(
            go.Scatter(
                x=np.concatenate([x_values, x_values[::-1]]),
                y=np.concatenate([base + peak * top, np.full(len(top), base)]),
                mode="lines",
                line=dict(width=0),
                fill="toself",
                fillcolor=paper,
                hoverinfo="skip",
                showlegend=False,
            )
        )
        for hue, x_values, height, original in curves:
            if by_row_color:
                color = palette[idx % len(palette)]
            elif hue is not None:
                color = palette[hues.index(hue) % len(palette)]
            else:
                color = ink
            fig.add_trace(
                go.Scatter(
                    x=x_values,
                    y=base + peak * height,
                    customdata=original,
                    mode="lines",
                    line=dict(color=color, width=1.2),
                    name=label if hue is None else str(hue),
                    legendgroup=None if hue is None else str(hue),
                    showlegend=hue is not None and hue not in named,
                    hovertemplate=f"{label}<br>%{{x}}<br>{value_name}: %{{customdata:.4g}}"
                    f"<extra>{'' if hue is None else hue}</extra>",
                )
            )
            named.add(hue)
    if not fig.data:
        raise EDALensError("No row has enough values to draw a curve.")
    # Leave out the labels that would not fit (about 14 pixels each), and those of lines that
    # start hidden behind a row in front.
    shown = []
    for idx, position in label_at.items():
        hidden = any(label_at[i] > position for i in range(idx + 1, n))
        if not hidden and all(
            abs(position - label_at[i]) * spacing >= 13.99 for i in shown
        ):
            shown.append(idx)
    fig.update_layout(
        width=900,
        height=max(300, int(spacing * (n + peak)) + 140),
        paper_bgcolor=paper,
        plot_bgcolor=paper,
        font=dict(color=ink),
        title_font=dict(color=ink),
        legend=dict(font=dict(color=ink)),
        hovermode="closest",
    )
    axis = dict(
        showgrid=False,
        zeroline=False,
        tickfont=dict(color=ink),
        title_font=dict(color=ink),
    )
    fig.update_xaxes(
        showline=True, linecolor=ink, ticks="outside", tickcolor=ink, **axis
    )
    fig.update_yaxes(
        tickvals=[label_at[i] for i in shown],
        ticktext=[rows[i][0] for i in shown],
        range=[-0.5, n - 1 + peak * 1.05],
        automargin=True,
        **axis,
    )
    return fig


def ridges(
    data,
    x=None,
    y=None,
    *,
    color=None,
    columns=None,
    row_height=200,
    by_row_color=False,
    style="panels",
    value=None,
    peak=3,
    spacing=0,
    dark=False,
    orders=None,
    palette=None,
    strict=True,
) -> Result:
    """Ridge lines: density curves of numeric ``x`` per category of ``y`` (one row each,
    coloured by ``color`` unless ``by_row_color``), or of numeric ``columns`` when there is
    no ``y`` (or ``y`` has over 100 levels). ``row_height``: pixels per row.

    ``style="overlap"`` draws the rows close together in one panel, each row hiding the ones
    behind it, like the plot of the pulsar CP 1919 (up to 400 rows). The first level is at the
    top. ``value``: draw the mean of this numeric column along ``x`` instead of a density, on
    one scale for all rows. ``peak``: height of the tallest curve, in rows. ``spacing``: pixels
    between rows (0: chosen from the number of rows). ``dark``: light lines on black."""
    params = dict(
        x=x,
        y=y,
        color=color,
        columns=columns,
        row_height=row_height,
        by_row_color=by_row_color,
        style=style,
        value=value,
        peak=peak,
        spacing=spacing,
        dark=dark,
        orders=orders,
        palette=palette,
        strict=strict,
    )
    frame, start = _frame(data)
    check_mapping("ridges", frame, False, x=x, y=y, color=color)
    overlap = _choice("style", style, RIDGE_STYLE_IDS) == RIDGE_STYLE_IDS["overlap"]
    if value is not None:
        if not overlap:
            raise EDALensError('value needs style="overlap".')
        if y is None:
            raise EDALensError("The ridge plot of a value needs y: one row per level.")
        if value not in frame.columns or not pd.api.types.is_numeric_dtype(
            frame[value]
        ):
            raise EDALensError(f"value must be a numeric column, not {value!r}.")
    PALETTE_ = _palette(palette)
    plot_data = frame.copy()
    result = Result("viz.ridges", "Ridge Plot", params=params)
    var_x, var_y = x, y
    only_numeric = var_y is None or (
        not overlap and len(text_columns(plot_data, include_bool=True)) == 0
    )
    max_rows = MAX_OVERLAP_ROWS if overlap else 100
    global_hue_categories = [None]
    y_values_unique = []
    hue_param = color
    if not only_numeric:
        n_rows = plot_data[var_y].dropna().nunique()
        if n_rows > max_rows and value is not None:
            raise EDALensError(
                f"Too many levels in {var_y} ({n_rows}); the ridge plot draws up to {max_rows}."
            )
        if n_rows > max_rows:
            result.note(
                "warning",
                f"Too many categories in {var_y} ({n_rows}). Plotting numeric columns instead.",
                "too_many_rows",
            )
            only_numeric = True
        else:
            if var_x is None:
                raise EDALensError(
                    "The ridge plot needs a numeric x to draw per row of y."
                )
            hue_param = var_y if by_row_color else color
            resolved = _resolve_orders(plot_data, start, [var_y], orders)
            plot_data[var_y] = (
                ordered_categories(plot_data[var_y], resolved[var_y])
                if var_y in resolved
                else plot_data[var_y]
            )
            y_values_unique = resolved.get(var_y, levels(plot_data[var_y]))
            if overlap and var_y not in resolved:  # Numbers and dates: in order.
                y_values_unique = sorted(y_values_unique)
            if hue_param and hue_param != var_y and hue_param in plot_data.columns:
                hue_order = _resolve_orders(plot_data, start, [hue_param], orders).get(
                    hue_param
                )
                if hue_order is not None:
                    plot_data[hue_param] = ordered_categories(
                        plot_data[hue_param], hue_order
                    )
                    global_hue_categories = hue_order
                else:
                    global_hue_categories = levels(plot_data[hue_param])
    if only_numeric:
        numeric = plot_data.select_dtypes(include=["number"]).columns.tolist()
        selected_columns = (
            numeric if columns is None else [c for c in columns if c in numeric]
        )
        n_rows = len(selected_columns)
        if n_rows == 0:
            raise EDALensError("Please select at least one numeric variable.")
    if overlap:
        if only_numeric:
            title, x_title = "Ridge Plot of Selected Numeric Variables", "Value"
            rows = [
                (str(c), [(None, *_ridge_density(plot_data[c]))])
                for c in selected_columns
            ]
        else:
            title, x_title = f"Ridge Plot Faceted by {var_y}", var_x
            hue = hue_param if hue_param != var_y else None
            if value is not None:
                title = f"Mean {value} along {var_x}, by {var_y}"
            rows = _ridge_rows(
                plot_data, var_x, var_y, value, hue, y_values_unique, result
            )
        fig = _overlap_figure(
            rows,
            [h for h in global_hue_categories if h is not None],
            PALETTE_,
            by_row_color,
            peak,
            spacing,
            dark,
            value or "Density",
            align_labels=value is not None,
        )
        fig.update_layout(title=title)
        fig.update_xaxes(title=x_title)
    elif only_numeric:
        fig = make_subplots(
            rows=n_rows,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=min(0.04, 0.4 / max(1, n_rows - 1)),
            row_titles=[str(c) for c in selected_columns],
        )
        for idx, col in enumerate(selected_columns):
            x_data = plot_data[col].dropna()
            if len(x_data) < 2:
                continue
            x_values = np.linspace(x_data.min(), x_data.max(), 200)
            curve = gaussian_kde(x_data)(x_values)
            fig.add_trace(
                go.Scatter(
                    x=x_values,
                    y=curve / curve.max(),
                    mode="lines",
                    fill="tozeroy",
                    name=col,
                    line=dict(color=PALETTE_[idx % len(PALETTE_)]),
                    showlegend=False,
                ),
                row=idx + 1,
                col=1,
            )
            fig.update_yaxes(title="Density", row=idx + 1, col=1)
        fig.update_layout(
            title="Ridge Plot of Selected Numeric Variables",
            width=900,
            height=max(300, n_rows * row_height),
            showlegend=False,
        )
        fig.update_xaxes(title="Value", row=n_rows, col=1)
    else:
        n_rows = len(y_values_unique)
        fig = make_subplots(
            rows=n_rows,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=min(0.04, 0.4 / max(1, n_rows - 1)),
            row_titles=[str(v) for v in y_values_unique],
        )
        x_values = np.linspace(
            plot_data[var_x].dropna().min(), plot_data[var_x].dropna().max(), 200
        )
        for idx, y_val in enumerate(y_values_unique):
            row_idx = idx + 1
            subset = plot_data[plot_data[var_y] == y_val]
            if subset.empty:
                continue
            hue_values = (
                levels(subset[hue_param])
                if (hue_param and hue_param != var_y and hue_param in subset.columns)
                else [None]
            )
            for hue_val in hue_values:
                hue_subset = (
                    subset[subset[hue_param] == hue_val]
                    if hue_val is not None
                    else subset
                )
                x_data = hue_subset[var_x].dropna()
                if len(x_data) < 2:
                    continue
                curve = gaussian_kde(x_data)(x_values)
                color_idx = (
                    global_hue_categories.index(hue_val)
                    if hue_val in global_hue_categories
                    else 0
                )
                fig.add_trace(
                    go.Scatter(
                        x=x_values,
                        y=curve / curve.max(),
                        mode="lines",
                        fill="tozeroy",
                        name=f"{hue_val}" if hue_val is not None else str(y_val),
                        line=dict(color=PALETTE_[color_idx % len(PALETTE_)]),
                        showlegend=(row_idx == 1),
                    ),
                    row=row_idx,
                    col=1,
                )
            fig.update_yaxes(title="Density", row=row_idx, col=1)
        fig.update_layout(
            title=f"Ridge Plot Faceted by {var_y}",
            width=900,
            height=max(300, n_rows * row_height),
            showlegend=True,
        )
        fig.update_xaxes(title=var_x, row=n_rows, col=1)
    result.figures["chart"] = fig
    result.values.update(
        code=_code("ridges", params, _defaults(ridges)), only_numeric=only_numeric
    )
    return result


# -- Relationships -------------------------------------------------------------------------
DENSITY_IDS = {
    "hist": "2D histogram",
    "contours": "Contours",
    "filled": "Filled contours",
}
FIT_METHOD_IDS = {m.lower(): m for m in FIT_METHODS}
MARGINAL_IDS = {m: m for m in MARGINAL_KINDS}
SIZE_SCALE_IDS = {"none": "None", "minmax": "Min-Max Normalize"}
CI_LEVELS = (None, 0.68, 0.90, 0.95, 0.99)
CONTOUR_POINT_DIM = 0.3  # Under contours, point opacity is scaled by this
CONTOUR_POINT_SHRINK = 0.5  # and point diameter by this.
OVERALL_FIT_COLOR = (
    "#444444"  # One fit for all rows while the points are coloured by group.
)
_NONE = (None, "none", "None", "")


def _fit_methods(fit) -> list:
    """``fit`` as the app's method labels: [] for None, else "Polynomial" and/or "LOWESS"."""
    if fit in _NONE:
        return []
    names = [fit] if isinstance(fit, str) else list(fit)
    return list(
        dict.fromkeys(
            _choice("fit", m, FIT_METHOD_IDS) for m in names if m not in _NONE
        )
    )


def _marginal(name, value):
    return None if value in _NONE else _choice(name, value, MARGINAL_IDS)


# Shares of the figure the marginal panels take: the top one of the height, the right one
# of the width. The figure is wider than tall (and stretches across the page in the app),
# so the right panel takes a smaller share to come out about as thick as the top one.
TOP_MARGIN_SHARE = 0.28
RIGHT_MARGIN_SHARE = 0.15
WIDE_RIGHT_MARGIN_SHARE = 0.22  # Boxes and violins: a box per colour side by side.
MARGIN_GAP = 0.008


def _size_margins(fig, marginal_x, marginal_y) -> None:
    """Resize Plotly Express's marginal panels (it gives each about a quarter of the figure)."""
    layout = fig.layout
    right = (
        WIDE_RIGHT_MARGIN_SHARE
        if marginal_y in ("box", "violin")
        else RIGHT_MARGIN_SHARE
    )
    for name in [n for n in layout if n.startswith(("xaxis", "yaxis"))]:
        axis = layout[name]
        if axis.domain is None or tuple(axis.domain) == (0.0, 1.0):
            continue
        low, high = axis.domain
        if name.startswith("xaxis") and marginal_y:
            axis.domain = (
                (1 - right, 1.0) if low > 0.5 else (0.0, 1 - right - MARGIN_GAP)
            )
        elif name.startswith("yaxis") and marginal_x:
            axis.domain = (
                (1 - TOP_MARGIN_SHARE, 1.0)
                if low > 0.5
                else (0.0, 1 - TOP_MARGIN_SHARE - MARGIN_GAP)
            )


def _density_margins(fig, marginal_x, marginal_y) -> None:
    """Each marginal histogram (one per colour) as a filled density curve where a margin is
    "density"."""
    traces = []
    for trace in fig.data:
        if trace.type != "histogram":
            traces.append(trace)
            continue
        on_top = trace.x is not None and trace.y is None
        if (marginal_x if on_top else marginal_y) != "density":
            traces.append(trace)
            continue
        color = (
            trace.marker.color if isinstance(trace.marker.color, str) else PALETTE[0]
        )
        curve = density_curve(
            trace.x if on_top else trace.y,
            "x" if on_top else "y",
            color,
            name=trace.name,
            legendgroup=trace.legendgroup,
            xaxis=trace.xaxis,
            yaxis=trace.yaxis,
        )
        if curve is not None:
            traces.append(curve)
    fig.data = ()
    fig.add_traces(traces)


def _fade(trace) -> None:
    """Fade a point trace where its points are sparse (opacity from their 2D density)."""
    if trace.x is None or len(trace.x) <= 2:
        return
    xs = np.asarray(trace.x, dtype=float)
    ys = np.asarray(trace.y, dtype=float)
    finite = np.isfinite(xs) & np.isfinite(ys)
    alpha = np.full(len(xs), 0.5)
    try:
        coords = np.vstack([xs[finite], ys[finite]])
        density = gaussian_kde(coords)(coords)
        alpha[finite] = 0.15 + 0.7 * (density - density.min()) / (
            density.max() - density.min() + 1e-9
        )
    except Exception:  # Too few points, or points on a line: no 2D density.
        return trace.update(marker=dict(opacity=0.5))
    trace.update(marker=dict(opacity=alpha))


def _groups(frame, color, category_orders, palette) -> list:
    """``(value, colour)`` of each colour group, in the order px colours the points."""
    if not color:
        return [(None, palette[0])]
    values = facet_levels(frame, color, category_orders)
    return [(v, palette[i % len(palette)]) for i, v in enumerate(values)]


def _layer_panels(frame, facet_col, facet_row, category_orders, margins):
    """Each panel (row, col, rows) to add layers to; with margins, the main panel (1, 1)."""
    if margins:
        return [(1, 1, frame)]
    _, _, panels = facet_panels(
        frame, facet_col, facet_row, category_orders, bottom_up=True
    )
    return [(row, col, subset) for row, col, subset, _ in panels]


def _density_traces(frame, x, y, kind, counts, groups, color, show_legend) -> list:
    pairs = frame.dropna(subset=[x, y])
    if kind == "2D histogram":
        return [
            go.Histogram2d(
                x=pairs[x],
                y=pairs[y],
                histnorm="" if counts else "probability density",
                coloraxis="coloraxis",
                name="Density",
                hovertemplate=None,
            )
        ]
    traces = []
    for value, hue in groups:
        part = pairs[pairs[color] == value] if value is not None else pairs
        if len(part) < 3:
            continue
        label = str(value) if value is not None else "Density"
        filled = kind == "Filled contours"
        traces.append(
            go.Histogram2dContour(
                x=part[x],
                y=part[y],
                name=label,
                legendgroup=label,
                showlegend=show_legend,
                showscale=False,
                ncontours=10,
                contours=dict(coloring="fill" if filled else "none"),
                colorscale=[[0, _rgba(hue, 0.0)], [1, _rgba(hue, 0.55)]]
                if filled
                else None,
                line=dict(color=hue, width=2),
                hoverinfo="skip",
            )
        )
    return traces


def scatter(
    data,
    x,
    y,
    *,
    color=None,
    facet_col=None,
    facet_row=None,
    size=None,
    style=None,
    z=None,
    points=True,
    opacity=0.8,
    size_max=10,
    size_scale="none",
    fade=False,
    projections=False,
    density=None,
    counts=False,
    fit=None,
    order=1,
    ci=0.95,
    lowess_frac=0.66,
    per_color=True,
    marginal_x=None,
    marginal_y="same",
    rug=False,
    orders=None,
    palette=None,
    max_rows=SAMPLE_ROWS,
    seed=0,
    strict=True,
) -> Result:
    """``y`` against ``x`` in layers that combine freely:

    - **Points** (``points``): ``color``, ``size`` (numeric), ``style`` (marker symbol),
      ``opacity``, ``fade`` (faded where sparse). ``size_scale="minmax"`` rescales sizes to
      10-50. With ``z``, a 3D scatter (``projections``: shadows on the walls), points only.
    - **Density** (``density``): "hist" (a 2D histogram of every row; ``counts`` instead of
      density), "contours" or "filled" (a set per colour; the points get smaller and
      fainter so the contours stand out).
    - **Fit** (``fit``): "polynomial" (OLS of ``order`` 1-3 with a ``ci`` band) and/or
      "lowess" (``lowess_frac``: the span); per colour or, ``per_color=False``, one for all
      rows. The OLS results per panel and colour are ``table("summary")``.
    - **Margins** (``marginal_x``, ``marginal_y``): "rug", "histogram", "density" (a
      smoothed curve per colour), "box" or "violin" (``marginal_y="same"`` copies
      ``marginal_x``); not beside facets, where ``rug`` puts ticks in each panel instead.

    Densities and fits use every row; only the points are sampled (``max_rows``)."""
    params = dict(
        x=x,
        y=y,
        color=color,
        facet_col=facet_col,
        facet_row=facet_row,
        size=size,
        style=style,
        z=z,
        points=points,
        opacity=opacity,
        size_max=size_max,
        size_scale=size_scale,
        fade=fade,
        projections=projections,
        density=density,
        counts=counts,
        fit=fit,
        order=order,
        ci=ci,
        lowess_frac=lowess_frac,
        per_color=per_color,
        marginal_x=marginal_x,
        marginal_y=marginal_y,
        rug=rug,
        orders=orders,
        palette=palette,
        max_rows=max_rows,
        seed=seed,
        strict=strict,
    )
    frame, start = _frame(data)
    check_mapping(
        "scatter",
        frame,
        strict,
        x=x,
        y=y,
        color=color,
        facet_col=facet_col,
        facet_row=facet_row,
        size=None,
        z=z,
        style=style,
    )
    size_scale = _choice("size_scale", size_scale, SIZE_SCALE_IDS)
    density = None if density in _NONE else _choice("density", density, DENSITY_IDS)
    methods = _fit_methods(fit)
    if order not in (1, 2, 3):
        raise EDALensError("order must be 1, 2 or 3.")
    ci_level = None if ci in _NONE else (ci * 100 if ci <= 1 else ci)
    marginal_x = _marginal("marginal_x", marginal_x)
    marginal_y = (
        marginal_x if marginal_y == "same" else _marginal("marginal_y", marginal_y)
    )
    faceted = bool(facet_col or facet_row)
    result = Result("viz.scatter", f"{y} against {x}", params=params)
    if z is not None and (density or methods or marginal_x or marginal_y):
        result.note(
            "info",
            "Density, fit and margins are not drawn in 3D; showing the points.",
            "layers_off_in_3d",
        )
        density, methods, marginal_x, marginal_y = None, [], None, None
    if faceted and (marginal_x or marginal_y):
        result.note(
            "info",
            "Marginal plots cannot sit beside facet panels; showing rug ticks in "
            "each panel instead.",
            "margins_need_no_facets",
        )
        marginal_x = marginal_y = None
        rug = True
    if not (points or density or methods):
        raise EDALensError("Nothing to draw: turn on points, a density or a fit.")
    margins = bool(marginal_x or marginal_y)
    PALETTE_ = _palette(palette)

    category_orders = _resolve_orders(
        frame, start, [color, facet_col, facet_row], orders
    )
    category_orders = {k: v for k, v in category_orders.items() if v}
    full = frame.copy()
    _apply_orders(full, category_orders)
    for col in orders or {}:  # Values left out of a custom order are left out.
        if col in full.columns:
            full = full[full[col].notna()]
    plot_data = _sample(full, max_rows, seed, result)
    size_param = None
    if size is not None:
        if size not in plot_data.columns or not pd.api.types.is_numeric_dtype(
            plot_data[size]
        ):
            result.note(
                "warning",
                f"Size column '{size}' is not numeric. Size parameter will be ignored.",
                "size_not_numeric",
            )
        else:
            plot_data = plot_data.dropna(subset=[size]).copy()
            if (plot_data[size] < 0).any():
                plot_data[size] = plot_data[size].abs()
            if size_scale == "Min-Max Normalize":
                low, high = plot_data[size].min(), plot_data[size].max()
                size_param = free_name("size_for_plot", plot_data.columns)
                plot_data[size_param] = (
                    10 + 40 * (plot_data[size] - low) / (high - low)
                    if high > low
                    else 30
                )
            else:
                size_param = size
    kwargs = dict(
        data_frame=plot_data,
        x=x,
        y=y,
        opacity=opacity,
        color_discrete_sequence=PALETTE_,
        width=800,
        height=600,
        category_orders=category_orders,
    )
    if color:
        kwargs["color"] = color
    if style:
        kwargs["symbol"] = style
    if facet_col:
        kwargs["facet_col"] = facet_col
    if facet_row:
        kwargs["facet_row"] = facet_row
    if size_param is None:
        # One size for all. Plotly refuses a list for "size" beside a column of that name.
        one_size = np.full(len(plot_data), 1)
        if "size" in plot_data.columns:
            size_param = free_name("size_for_plot", plot_data.columns)
            kwargs["data_frame"] = plot_data.assign(**{size_param: one_size})
            kwargs["labels"] = {size_param: "size"}
        else:
            size_param = one_size
    kwargs["size"] = size_param
    kwargs["size_max"] = size_max
    # A density margin starts as a histogram (Plotly Express lays out the panels), then
    # each histogram becomes a curve.
    if marginal_x:
        kwargs["marginal_x"] = "histogram" if marginal_x == "density" else marginal_x
    if marginal_y:
        kwargs["marginal_y"] = "histogram" if marginal_y == "density" else marginal_y
    if z is not None:
        ignored = [
            label
            for label, key in (
                ("Facet Column", "facet_col"),
                ("Facet Row", "facet_row"),
            )
            if kwargs.pop(key, None)
        ]
        if ignored:
            result.note(
                "info",
                f"{' and '.join(ignored)} not available in 3D; showing all data in one plot.",
                "facets_3d",
            )
        kwargs.update(z=z, height=700)
        fig = px.scatter_3d(**kwargs)
        if projections:
            fig.update_traces(
                projection=dict(
                    x=dict(show=True, opacity=0.3),
                    y=dict(show=True, opacity=0.3),
                    z=dict(show=True, opacity=0.3),
                )
            )
        fig.update_layout(
            scene=dict(xaxis_title=x, yaxis_title=y, zaxis_title=z),
            margin=dict(l=0, r=0, t=40, b=0),
        )
    else:
        fig = px.scatter(**kwargs)
        point_types = ("scatter", "scattergl")
        if not points:  # Keep the grid (facets, margins), drop the markers.
            fig.data = [t for t in fig.data if t.type not in point_types]
        else:
            # Under contours the points step back so the contours lead.
            dim = (
                CONTOUR_POINT_DIM if density in ("Contours", "Filled contours") else 1.0
            )
            for trace in fig.data:
                if trace.type not in point_types:
                    continue
                if fade:
                    _fade(trace)
                if dim < 1:
                    alpha = trace.marker.opacity
                    alpha = opacity if alpha is None else alpha
                    alpha = np.asarray(alpha) * dim if fade else alpha * dim
                    # Smaller too: px sizes by area, so scale sizeref by the square.
                    sizeref = (trace.marker.sizeref or 1) / CONTOUR_POINT_SHRINK**2
                    trace.update(marker=dict(opacity=alpha, sizeref=sizeref))
        groups = _groups(full, color, category_orders, PALETTE_)
        panels = _layer_panels(full, facet_col, facet_row, category_orders, margins)
        layered = []
        if density:
            if density == "2D histogram" and color:
                result.note(
                    "info",
                    "The 2D histogram counts every row together; the colours apply to "
                    "the points, contours and fits.",
                    "hist_ignores_color",
                )
            legend_done = set()
            for row, col, subset in panels:
                for trace in _density_traces(
                    subset, x, y, density, counts, groups, color, show_legend=not points
                ):
                    trace.showlegend = (
                        trace.showlegend and trace.name not in legend_done
                    )
                    legend_done.add(trace.name)
                    fig.add_trace(trace, row=row, col=col)
                    layered.append(fig.data[-1])
            if density == "2D histogram":
                fig.update_layout(
                    coloraxis=dict(
                        colorscale=px.colors.sequential.Viridis,
                        colorbar=dict(title="count" if counts else "density"),
                    )
                )
        stats_rows = []
        if methods:
            fit_groups = (
                groups
                if (per_color and color)
                else [(None, OVERALL_FIT_COLOR if color else PALETTE_[0])]
            )
            legend_done = set()
            try:
                for row, col, subset in panels:
                    for value, hue in fit_groups:
                        part = (
                            subset[subset[color] == value]
                            if value is not None
                            else subset
                        )
                        pairs = part[[x, y]].dropna()
                        if pairs.empty:
                            continue
                        label = (
                            str(value)
                            if value is not None
                            else ("All rows" if color else "Data")
                        )
                        xs = pairs[x].to_numpy(dtype=float)
                        ys = pairs[y].to_numpy(dtype=float)
                        first = label not in legend_done
                        legend_done.add(label)
                        for trace in _fit_traces(
                            xs,
                            ys,
                            hue,
                            label,
                            methods,
                            order,
                            ci_level or 95,
                            lowess_frac,
                            showlegend=first,
                        ):
                            if ci_level is None and trace.fill == "toself":
                                continue  # No band.
                            fig.add_trace(trace, row=row, col=col)
                        stats = regression_stats(pairs, x, y, order)
                        if stats is not None:
                            keys = {}
                            if facet_row:
                                keys[facet_row] = subset[facet_row].iloc[0]
                            if facet_col:
                                keys[facet_col] = subset[facet_col].iloc[0]
                            if value is not None:
                                keys[color] = value
                            stats_rows.append({**keys, **stats})
            except ValueError as exc:
                raise EDALensError(str(exc)) from exc
            result.tables["summary"] = pd.DataFrame(stats_rows)
        if layered:  # Densities under the points and fits.
            others = [t for t in fig.data if all(t is not d for d in layered)]
            fig.data = tuple(layered) + tuple(others)
        if rug and not margins:
            add_panel_rugs(
                fig,
                plot_data if points else full,
                x,
                y,
                color if (points or density not in (None, "2D histogram")) else None,
                facet_col,
                facet_row,
                category_orders,
                PALETTE_,
            )
        if methods and "Polynomial" in methods and ci_level:
            fig.update_layout(
                title=f"{y} against {x}, with {ci_level:g}% confidence bands"
            )
        if margins:
            fig.update_layout(barmode="overlay")
            _density_margins(fig, marginal_x, marginal_y)
            _size_margins(fig, marginal_x, marginal_y)
    result.figures["chart"] = fig
    layers = {
        "points": bool(points),
        "density": density,
        "fit": tuple(methods),
        "margins": (marginal_x, marginal_y),
    }
    result.values.update(
        code=_code("scatter", params, _defaults(scatter)),
        category_orders=category_orders,
        layers=layers,
        points_drawn=len(plot_data) if points else 0,
    )
    if (
        points
        and not density
        and not methods
        and "density" not in (marginal_x, marginal_y)
    ):
        # Plotly Express draws it in one call.
        shown = {
            k: v
            for k, v in kwargs.items()
            if k not in ("data_frame", "width", "height")
        }
        if not isinstance(shown.get("size"), str):  # No Size column: equal markers.
            shown.pop("size", None)
            shown.pop("size_max", None)
        elif shown["size"] == "size_for_plot":
            shown["size"] = size
        result.values["px_kwargs"] = shown
    return result


_scatter = scatter  # density2d's ``scatter`` option shadows the name.


def density2d(
    data,
    x,
    y,
    *,
    color=None,
    facet_col=None,
    facet_row=None,
    kind="hist",
    counts=False,
    rug=False,
    scatter=False,
    gradient=False,
    orders=None,
    palette=None,
    max_rows=SAMPLE_ROWS,
    seed=0,
    strict=True,
) -> Result:
    """The joint distribution of ``x`` and ``y``: "hist" (a 2D histogram; ``counts`` instead
    of density) or "kde" contours per color (``scatter``: the points, faded where sparse;
    ``gradient``: filled contours). ``rug``: ticks for every value.

    A shortcut for :func:`scatter` with the Density layer on and no points."""
    kind = _choice("kind", kind, {"hist": "hist", "kde": "kde"})
    show_points = bool(scatter) and kind == "kde"
    result = _scatter(
        data,
        x,
        y,
        color=color,
        facet_col=facet_col,
        facet_row=facet_row,
        points=show_points,
        fade=show_points,
        density="hist" if kind == "hist" else ("filled" if gradient else "contours"),
        counts=counts,
        rug=rug,
        orders=orders,
        palette=palette,
        max_rows=max_rows,
        seed=seed,
        strict=strict,
    )
    result.tool, result.title = "viz.density2d", f"Density of {x} and {y}"
    return result


def regression(
    data,
    x,
    y,
    *,
    color=None,
    facet_col=None,
    facet_row=None,
    methods=("polynomial",),
    order=1,
    ci=0.95,
    lowess_frac=0.66,
    rug=False,
    marginal_x=None,
    marginal_y="same",
    per_color=True,
    orders=None,
    palette=None,
    max_rows=SAMPLE_ROWS,
    seed=0,
    strict=True,
) -> Result:
    """``y`` against ``x`` with fitted lines: "polynomial" (OLS of ``order`` 1-3 with a
    ``ci`` band) and/or "lowess" (``lowess_frac``: the smoothing span). ``per_color``: a fit
    per color. Without facets, marginal plots ("rug", "histogram", "density", "box", "violin";
    ``marginal_y="same"`` copies ``marginal_x``); with facets, ``rug`` ticks in each panel.
    The OLS results of each panel and color are ``table("summary")``.

    A shortcut for :func:`scatter` with the Fit layer on."""
    methods = [methods] if isinstance(methods, str) else list(methods or ())
    if not methods:
        raise EDALensError("Choose at least one fit method: polynomial or lowess.")
    result = _scatter(
        data,
        x,
        y,
        color=color,
        facet_col=facet_col,
        facet_row=facet_row,
        fit=tuple(methods),
        order=order,
        ci=ci,
        lowess_frac=lowess_frac,
        per_color=per_color,
        marginal_x=marginal_x,
        marginal_y=marginal_y,
        rug=rug,
        orders=orders,
        palette=palette,
        max_rows=max_rows,
        seed=seed,
        strict=strict,
    )
    result.tool, result.title = "viz.regression", f"Regression of {y} on {x}"
    return result


def _numeric_matrix(frame, columns=None) -> pd.DataFrame:
    """Numeric columns (``columns`` among them), constant ones dropped."""
    frame = frame.drop(frame.columns[frame.nunique() == 1], axis=1)
    numeric = frame.select_dtypes(include=np.number)
    if columns is not None:
        numeric = numeric[[c for c in columns if c in numeric.columns]]
    if numeric.shape[1] < 2:
        raise EDALensError("Needs at least two numeric columns that are not constant.")
    return numeric


def pairplot(
    data,
    *,
    color=None,
    columns=None,
    orders=None,
    palette=None,
    max_rows=SAMPLE_ROWS,
    seed=0,
    strict=True,
) -> Result:
    """Every numeric column (or ``columns``) against every other: scatter plots off the
    diagonal, density curves (scaled to peak 1) on it, per ``color``."""
    params = dict(
        color=color,
        columns=columns,
        orders=orders,
        palette=palette,
        max_rows=max_rows,
        seed=seed,
        strict=strict,
    )
    frame, start = _frame(data)
    check_mapping("pairplot", frame, strict, color=color)
    PALETTE = _palette(palette)
    result = Result("viz.pairplot", "Pairplot", params=params)
    data = _sample(frame, max_rows, seed, result)
    numeric_cols_list = list(data.select_dtypes(include="number").columns)
    if columns is not None:
        numeric_cols_list = [c for c in columns if c in numeric_cols_list]
    if not numeric_cols_list:
        raise EDALensError("No numeric columns available for pairplot.")
    hue_var = color
    if hue_var is not None:
        given = (orders or {}).get(hue_var)
        hue_levels = (
            list(given) if given is not None else list(data[hue_var].dropna().unique())
        )
    n_cols = len(numeric_cols_list)
    points = go.Scattergl if len(data) > WEBGL_ROWS else go.Scatter
    fig = make_subplots(
        rows=n_cols,
        cols=n_cols,
        row_titles=numeric_cols_list,
        column_titles=numeric_cols_list,
        vertical_spacing=0.05,
        horizontal_spacing=0.05,
        shared_xaxes=False,
        shared_yaxes=False,
    )
    for i in range(n_cols):
        col_i = numeric_cols_list[i]
        for j in range(n_cols):
            col_j = numeric_cols_list[j]
            if i == j:
                groups = (
                    [(None, data[col_i].dropna())]
                    if hue_var is None
                    else [
                        (h, data[data[hue_var] == h][col_i].dropna())
                        for h in hue_levels
                    ]
                )
                for k, (hue_val, subset) in enumerate(groups):
                    if len(subset) < 2:
                        continue
                    try:
                        x_values = np.linspace(min(subset), max(subset), 100)
                        curve = gaussian_kde(subset)(x_values)
                    except Exception:  # A constant group has no density.
                        continue
                    fig.add_trace(
                        go.Scatter(
                            x=x_values,
                            y=curve / curve.max(),
                            mode="lines",
                            name=col_i if hue_var is None else str(hue_val),
                            line=dict(color=PALETTE[k % len(PALETTE)]),
                            showlegend=(i == 0 and j == 0),
                        ),
                        row=i + 1,
                        col=j + 1,
                    )
            else:
                groups = (
                    [(None, data[[col_j, col_i]].dropna())]
                    if hue_var is None
                    else [
                        (h, data[data[hue_var] == h][[col_j, col_i]].dropna())
                        for h in hue_levels
                    ]
                )
                for k, (hue_val, subset) in enumerate(groups):
                    if subset.empty:
                        continue
                    fig.add_trace(
                        points(
                            x=subset[col_j],
                            y=subset[col_i],
                            mode="markers",
                            marker=dict(color=PALETTE[k % len(PALETTE)], size=5),
                            name="Data" if hue_var is None else str(hue_val),
                            showlegend=False,
                        ),
                        row=i + 1,
                        col=j + 1,
                    )
    fig.update_layout(
        title="Pairplot (KDE Diagonals, Scatter Off-Diagonals)",
        width=800,
        height=800,
        showlegend=True,
    )
    for i in range(n_cols):
        for j in range(n_cols):
            x_data = data[numeric_cols_list[j]].dropna()
            y_data = data[numeric_cols_list[i]].dropna()
            x_range = [min(x_data), max(x_data)] if not x_data.empty else [0, 1]
            y_range = (
                [0, 1.2]
                if i == j
                else [min(y_data), max(y_data)]
                if not y_data.empty
                else [0, 1]
            )
            x_margin = (x_range[1] - x_range[0]) * 0.05
            y_margin = (y_range[1] - y_range[0]) * 0.05 if i != j else 0.1
            fig.update_xaxes(
                range=[x_range[0] - x_margin, x_range[1] + x_margin],
                row=i + 1,
                col=j + 1,
            )
            fig.update_yaxes(
                range=[y_range[0] - y_margin, y_range[1] + y_margin],
                row=i + 1,
                col=j + 1,
            )
    result.figures["chart"] = fig
    result.values["code"] = _code("pairplot", params, _defaults(pairplot))
    return result


CORRELATION_METHODS = ("pearson", "spearman", "kendall")
LINKAGE_METHODS = ("average", "complete", "single", "ward")


def correlation(data, *, columns=None, method="pearson", colorscale=None) -> Result:
    """The correlation matrix of the numeric columns (or ``columns``), constant ones dropped.
    ``method``: "pearson", "spearman" or "kendall". The matrix is ``table("summary")``.

    A shortcut for :func:`heatmap` with ``show="correlation"``."""
    result = heatmap(
        data, show="correlation", columns=columns, method=method, colorscale=colorscale
    )
    result.tool = "viz.correlation"
    return result


def clustermap(
    data, *, columns=None, method="pearson", linkage="average", colorscale=None
) -> Result:
    """The correlation matrix with similar columns next to each other and their
    dendrograms (hierarchical clustering by 1 - r; ``linkage``: "average", "complete",
    "single" or "ward"). The reordered matrix is ``table("summary")``.

    A shortcut for :func:`heatmap` with ``show="correlation"`` and
    ``cluster_columns=True``."""
    result = heatmap(
        data,
        show="correlation",
        columns=columns,
        method=method,
        cluster_columns=True,
        linkage=linkage,
        colorscale=colorscale,
    )
    result.tool = "viz.clustermap"
    return result


# -- Missing values ------------------------------------------------------------------------
MISSING_KINDS = ("matrix", "bars", "heatmap", "dendrogram")


def _missingness_order(data, what):
    from scipy.cluster.hierarchy import leaves_list, linkage as linkage_
    from scipy.spatial.distance import squareform

    mapped_data = data.notnull().astype(int)
    mapped_data = mapped_data[mapped_data.columns[mapped_data.nunique() > 1]]
    if mapped_data.shape[1] < 2:
        raise EDALensError(f"Not enough variables with missing data to plot a {what}.")
    corr_matrix = mapped_data.corr()
    corr_matrix = (corr_matrix + corr_matrix.T) / 2
    distances = np.array(1 - corr_matrix)  # A copy: pandas 3 arrays are read-only.
    np.fill_diagonal(distances, 0)
    linkage_matrix = linkage_(squareform(distances, checks=False), method="ward")
    ordered_columns = corr_matrix.columns[leaves_list(linkage_matrix)]
    return (
        mapped_data,
        linkage_matrix,
        ordered_columns,
        corr_matrix.loc[ordered_columns, ordered_columns],
    )


MATRIX_ROWS = 5_000  # A longer missing-data matrix is drawn in blocks of rows.


def missing(data, *, kind="matrix", hide_complete=False) -> Result:
    """Where values are missing. ``kind``: "matrix" (present/missing per row and column; over
    5,000 rows, the share present in each block of consecutive rows, as its title says),
    "bars" (non-missing count per column; ``hide_complete`` leaves out full columns),
    "heatmap" (how missingness correlates between columns, clustered) or "dendrogram".
    The count of missing values per column is ``table("summary")``."""
    params = dict(kind=kind, hide_complete=hide_complete)
    data, _ = _frame(data)
    kind = _choice("kind", kind, {k: k for k in MISSING_KINDS})
    table = pd.DataFrame(
        {"missing": data.isna().sum(), "percent": data.isna().mean() * 100}
    )
    if kind == "matrix":
        mapped_data = (~data.isna()).astype(int)
        block = -(-len(mapped_data) // MATRIX_ROWS)
        if (
            block > 1
        ):  # Browsers draw nothing for a heatmap of many tens of thousands of rows.
            first = mapped_data.index[::block]
            mapped_data = mapped_data.groupby(
                np.arange(len(mapped_data)) // block
            ).mean()
            mapped_data.index = first
        fig = px.imshow(
            mapped_data.values,
            labels=dict(x="Columns", y="Rows", color="Present"),
            x=mapped_data.columns,
            y=mapped_data.index,
            color_continuous_scale="viridis",
            range_color=[0, 1],
            aspect="auto",
            width=1000,
            height=600,
        )
        title = "Missing Data Matrix (1 = Present, 0 = Missing)"
        if block > 1:
            title = f"Missing Data Matrix (share present in each {block} rows)"
        fig.update_layout(title=title)
    elif kind == "bars":
        mapped_data = data.notnull().astype(int)
        counts = mapped_data.sum(axis=0)
        if hide_complete:
            counts = counts[counts < mapped_data.shape[0]]
        if counts.empty:
            raise EDALensError("No variables with missing data to plot.")
        counts = counts.sort_values(ascending=False)
        df_missing = pd.DataFrame(
            {"Variable": counts.index, "NonMissingCount": counts.values}
        )
        title = "Non-Missing Data Count per Variable"
        fig = px.bar(
            df_missing,
            x="Variable",
            y="NonMissingCount",
            color="NonMissingCount",
            color_continuous_scale="Viridis",
            text="NonMissingCount",
            title=title,
            width=800,
            height=600,
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(
            xaxis_title="Variables",
            yaxis_title="Count of Non-Missing Values",
            margin=dict(l=80, r=20, t=50, b=150),
            xaxis_tickangle=45,
        )
    elif kind == "heatmap":
        _, _, _, sorted_corr = _missingness_order(data, "heatmap")
        masked = sorted_corr.mask(np.triu(np.ones(sorted_corr.shape, dtype=bool), 1))
        title = "Lower Triangular Missingness Correlation Clustermap"
        fig = px.imshow(
            masked,
            text_auto=".2f",
            color_continuous_scale="Viridis",
            zmin=0,
            zmax=1,
            title=title,
            width=800,
            height=800,
        )
        fig.update_layout(
            xaxis_title="Variables",
            yaxis_title="Variables",
            xaxis_side="bottom",
            yaxis_autorange="reversed",
        )
    else:
        import plotly.figure_factory as ff

        mapped_data, linkage_matrix, ordered_columns, sorted_corr = _missingness_order(
            data, "dendrogram"
        )
        dendro = ff.create_dendrogram(
            mapped_data.T.values,
            orientation="right",
            labels=list(mapped_data.columns),
            linkagefun=lambda _: linkage_matrix,
            color_threshold=None,
        )
        fig = go.Figure()
        for trace in dendro["data"]:
            fig.add_trace(trace)
        for trace in fig["data"]:
            if trace["xaxis"] == "x2":
                trace["xaxis"] = "x1"
            if trace["yaxis"] == "y2":
                trace["yaxis"] = "y1"
        fig.add_trace(
            go.Heatmap(
                z=sorted_corr.values,
                x=ordered_columns,
                y=ordered_columns,
                colorscale="Viridis",
                colorbar=dict(title="Missingness Corr"),
                zmin=0,
                zmax=1,
            )
        )
        title = "Missingness Dendrogram"
        fig.update_layout(
            width=1000,
            height=1000,
            showlegend=False,
            xaxis=dict(
                domain=[0.3, 1],
                tickmode="array",
                tickvals=list(range(len(ordered_columns))),
                ticktext=ordered_columns,
                tickangle=45,
            ),
            yaxis=dict(
                domain=[0, 0.7],
                tickmode="array",
                tickvals=list(range(len(ordered_columns))),
                ticktext=ordered_columns[::-1],
                autorange="reversed",
            ),
            xaxis2=dict(domain=[0, 0.2]),
            yaxis2=dict(domain=[0.7, 1]),
            margin=dict(l=100, t=50, b=100),
        )
    return _result("missing", title, fig, params, _defaults(missing), table)


# -- Heatmap -------------------------------------------------------------------------------
HEATMAP_SCALING_IDS = dict(zip(("none", "zscore", "minmax"), HEATMAP_SCALINGS))
HEATMAP_ROW_ORDER_IDS = dict(zip(("original", "sort", "cluster"), HEATMAP_ROW_ORDERS))
HEATMAP_SHOW_IDS = {
    "values": "Values",
    "correlation": "Correlation",
    "distance": "Distance",
    "category": "By category",
}
DISTANCE_BETWEEN_IDS = {"variables": "Variables", "observations": "Observations"}
VARIABLE_DISTANCE_IDS = {
    "correlation": "1 − r",
    "absolute": "1 − |r|",
    "euclidean": "Euclidean",
}
MAX_DISTANCE_ROWS = (
    1000  # An observations x observations matrix has this squared cells.
)
VALUES_SHOWN_UP_TO = 20  # Variables; more and the numbers in the cells get unreadable.


def _square_figure(
    matrix, tree, *, title, measure, colorscale, zmin, zmax, zmid, show_values, trees
):
    """A square matrix as a heatmap, in the tree's order with its dendrograms."""
    if tree is not None:
        order = leaf_order(tree)
        matrix = matrix.iloc[order, order]
    labels = [str(c) for c in matrix.columns]
    z = matrix.to_numpy(dtype=float)
    n = len(labels)
    show_values = n <= VALUES_SHOWN_UP_TO if show_values is None else show_values
    heat = go.Heatmap(
        z=z,
        x=labels,
        y=labels,
        colorscale=colorscale,
        zmin=zmin,
        zmax=zmax,
        zmid=zmid,
        colorbar=dict(title=measure),
        hovertemplate=f"%{{y}} · %{{x}}<br>{measure}: %{{z:.3f}}<extra></extra>",
        hoverongaps=False,
    )
    if show_values:
        heat.update(text=np.round(z, 2), texttemplate="%{text}", textfont=dict(size=10))
    fig = go.Figure(heat)
    side = int(np.clip(26 * n + 300, 520, 1100))
    fig.update_layout(
        title=title,
        width=side + 180,
        height=side,
        xaxis=dict(type="category", tickangle=-45 if n > 6 else 0),
        yaxis=dict(type="category", autorange="reversed"),
        plot_bgcolor="white",
    )
    if trees and tree is not None:
        add_dendrograms(fig, rows=tree, columns=tree)
    return fig, matrix


def _correlation_view(
    frame, result, *, columns, method, cluster, distance, linkage, **figure
):
    method = _choice("method", method, {m: m for m in CORRELATION_METHODS})
    r = _numeric_matrix(frame, columns).corr(method=method)
    tree = None
    if cluster:
        distance = distance or "correlation"
        if distance not in ("correlation", "absolute"):
            raise EDALensError(
                "Correlations cluster by 1 − r ('correlation') or 1 − |r| ('absolute')."
            )
        if r.isna().any().any():
            raise EDALensError(
                "Some correlations are undefined (too few complete rows), so the "
                "variables can't be clustered."
            )
        if linkage == "ward":
            result.note(
                "info",
                "Ward linkage assumes Euclidean distances; with 1 − r it is an "
                "approximation.",
                "ward_on_correlation",
            )
        gap = 1 - (r.abs() if distance == "absolute" else r)
        tree = cluster_tree(gap.to_numpy(), method=linkage, distance="precomputed")
    title = f"Correlation matrix ({method})"
    if tree is not None:
        title += ", clustered by " + VARIABLE_DISTANCE_IDS[distance]
    return _square_figure(
        r,
        tree,
        title=title,
        measure="r",
        zmin=-1,
        zmax=1,
        zmid=None,
        **{**figure, "colorscale": figure["colorscale"] or "RdBu_r"},
    )


def _distance_view(
    frame, result, *, columns, between, scaling, cluster, linkage, seed, **figure
):
    from scipy.spatial.distance import pdist, squareform

    between = _choice("between", between, DISTANCE_BETWEEN_IDS)
    scaling_ = _choice("scaling", scaling, HEATMAP_SCALING_IDS)
    numeric = _numeric_matrix(frame, columns)
    if between == "Observations" and len(numeric) > MAX_DISTANCE_ROWS:
        numeric = numeric.sample(MAX_DISTANCE_ROWS, random_state=seed)
        result.note(
            "info",
            f"Distances between {MAX_DISTANCE_ROWS} randomly chosen observations "
            f"(of {len(frame)}).",
            "distance_sampled",
        )
    scaled = scale_columns(numeric.astype(float), scaling_)
    if scaled.isna().any().any():
        result.note(
            "info",
            "Missing values count as the column's mean.",
            "distance_filled",
        )
        scaled = scaled.fillna(scaled.mean()).fillna(0)
    items = scaled.T if between == "Variables" else scaled
    labels = (
        [str(c) for c in items.index]
        if items.index.is_unique
        else [f"#{i}" for i in range(len(items))]
    )
    gaps = pd.DataFrame(
        squareform(pdist(items.to_numpy())), index=labels, columns=labels
    )
    tree = None
    if cluster and len(gaps) >= 3:
        tree = cluster_tree(gaps.to_numpy(), method=linkage, distance="precomputed")
    scale_note = "" if scaling_ == "None" else f" of {scaling_.lower()} values"
    title = f"Euclidean distance between {between.lower()}{scale_note}"
    if tree is not None:
        title += ", clustered"
    return _square_figure(
        gaps,
        tree,
        title=title,
        measure="distance",
        zmin=0,
        zmax=None,
        zmid=None,
        **{**figure, "colorscale": figure["colorscale"] or "Viridis"},
    )


def heatmap(
    data,
    x=None,
    y=None,
    *,
    show=None,
    columns=None,
    method="pearson",
    between="variables",
    scaling="zscore",
    row_order="original",
    sort_by=None,
    descending=False,
    cluster_columns=False,
    variable_distance=None,
    linkage="average",
    dendrograms=True,
    show_values=None,
    variables_on="y",
    colorscale=None,
    orders=None,
    seed=0,
    strict=True,
) -> Result:
    """A matrix as colours. ``show``:

    - **"values"** (the default without ``x``): every observation's values of the numeric
      ``columns`` (``scaling`` "none", "zscore" or "minmax" per column; ``row_order``
      "original", "sort" by ``sort_by`` or "cluster"; ``cluster_columns`` groups similar
      variables, by ``variable_distance`` "euclidean", "correlation" (1 - r) or "absolute"
      (1 - |r|); ``variables_on`` "y" or "x").
    - **"correlation"**: variables x variables, r by ``method`` ("pearson", "spearman",
      "kendall"); ``cluster_columns`` groups them by 1 - r (or 1 - |r|).
    - **"distance"**: Euclidean distances (of ``scaling``-ed values) ``between``
      "variables" or "observations" (up to 1000, sampled beyond); ``cluster_columns``
      groups variables, ``row_order="cluster"`` observations.
    - **"category"** (the default with ``x``): numeric ``y`` per category of ``x`` (rows)
      and observation (columns).

    Clustering uses ``linkage`` ("average", "complete", "single", "ward") and
    ``dendrograms`` draws the trees beside the matrix. ``show_values``: the numbers in
    the cells (default: up to 20 variables). ``colorscale``: any Plotly scale; the default
    is diverging around 0 for correlations and z-scores, Viridis otherwise. Correlations
    and distances are ``table("summary")``, in the order drawn."""
    params = dict(
        x=x,
        y=y,
        show=show,
        columns=columns,
        method=method,
        between=between,
        scaling=scaling,
        row_order=row_order,
        sort_by=sort_by,
        descending=descending,
        cluster_columns=cluster_columns,
        variable_distance=variable_distance,
        linkage=linkage,
        dendrograms=dendrograms,
        show_values=show_values,
        variables_on=variables_on,
        colorscale=colorscale,
        orders=orders,
        seed=seed,
        strict=strict,
    )
    plot_data, start = _frame(data)
    show_ = _choice(
        "show", show or ("category" if x is not None else "values"), HEATMAP_SHOW_IDS
    )
    linkage = _choice("linkage", linkage, {m: m for m in LINKAGE_METHODS})
    if variable_distance is not None:
        _choice("variable_distance", variable_distance, VARIABLE_DISTANCE_IDS)
    if show_ in ("Correlation", "Distance"):
        result = Result("viz.heatmap", "", params=params)
        figure = dict(colorscale=colorscale, show_values=show_values, trees=dendrograms)
        if show_ == "Correlation":
            fig, matrix = _correlation_view(
                plot_data,
                result,
                columns=columns,
                method=method,
                cluster=cluster_columns,
                distance=variable_distance,
                linkage=linkage,
                **figure,
            )
        else:
            observations = _choice("between", between, DISTANCE_BETWEEN_IDS)
            fig, matrix = _distance_view(
                plot_data,
                result,
                columns=columns,
                between=between,
                scaling=scaling,
                cluster=(row_order == "cluster")
                if observations == "Observations"
                else cluster_columns,
                linkage=linkage,
                seed=seed,
                **figure,
            )
        result.title = fig.layout.title.text
        result.figures["chart"] = fig
        result.tables["summary"] = matrix
        result.values["code"] = _code("heatmap", params, _defaults(heatmap))
        return result
    check_mapping("heatmap", plot_data, strict, x=x, y=y)
    if show_ == "Values":
        scaling_ = _choice("scaling", scaling, HEATMAP_SCALING_IDS)
        order_ = _choice("row_order", row_order, HEATMAP_ROW_ORDER_IDS)
        if order_ == "Sort by column" and sort_by is None:
            raise EDALensError("row_order='sort' needs sort_by (a column).")
        numeric = [c for c in core.numeric_columns(plot_data) if c in plot_data.columns]
        sampled = None
        if order_ == "Cluster" and len(plot_data) > MAX_CLUSTER_ROWS:
            # A random subset, kept in the data's order before it is clustered.
            sampled = plot_data.sample(MAX_CLUSTER_ROWS, random_state=seed).sort_index()
            note = (
                f"Clustered {MAX_CLUSTER_ROWS} randomly chosen observations "
                f"(of {len(plot_data)})."
            )
            plot_data = sampled
        try:
            fig = numeric_heatmap_figure(
                plot_data,
                columns=numeric if columns is None else list(columns),
                scaling=scaling_,
                row_order=order_,
                sort_by=sort_by,
                descending=descending,
                cluster_columns=cluster_columns,
                variables_on=_choice(
                    "variables_on", variables_on, {"y": "y", "x": "x"}
                ),
                colorscale=colorscale
                or ("RdBu_r" if scaling_ == "Z-score" else "Viridis"),
                linkage=linkage,
                variable_distance=variable_distance or "euclidean",
                dendrograms=dendrograms,
            )
        except ValueError as exc:
            raise EDALensError(str(exc)) from exc
        result = _result(
            "heatmap",
            fig.layout.title.text or "Heatmap",
            fig,
            params,
            _defaults(heatmap),
        )
        if sampled is not None:
            result.note("info", note, "cluster_sampled")
        return result
    cat_var, num_var = x, y
    if cat_var is None:
        raise EDALensError("show='category' needs a categorical x and a numeric y.")
    if num_var is None or not pd.api.types.is_numeric_dtype(plot_data[num_var]):
        raise EDALensError(
            "Please select a valid numerical Y variable for Heatmap mode."
        )
    if not is_text_like(plot_data[cat_var]):
        raise EDALensError(
            f"Selected X variable '{cat_var}' must be categorical or object type."
        )
    category_orders = _resolve_orders(plot_data, start, [cat_var], orders)
    _apply_orders(plot_data, category_orders)
    plot_data["obs_id"] = [f"Obs {i}" for i in range(len(plot_data))]
    heatmap_data = plot_data.pivot(columns="obs_id", values=num_var, index=cat_var)
    x_labels, y_labels = heatmap_data.columns.tolist(), heatmap_data.index.tolist()
    title = f"Heatmap Numerical: {cat_var} vs Observations"
    fig = px.imshow(
        heatmap_data,
        labels=dict(x="Observations", y=cat_var, color="Value"),
        x=x_labels,
        y=y_labels,
        color_continuous_scale=colorscale or "Viridis",
        title=title,
        width=800,
        height=max(600, len(y_labels) * 20),
        aspect="auto",
    )
    fig.update_layout(
        margin=dict(l=50, r=50, t=100, b=50), yaxis=dict(tickfont=dict(size=10))
    )
    result = _result("heatmap", title, fig, params, _defaults(heatmap))
    result.values["category_orders"] = category_orders
    return result


# -- Time ----------------------------------------------------------------------------------
LINE_AGG_IDS = dict(
    zip(("mean", "median", "sum", "min", "max", "raw"), LINE_AGGREGATIONS)
)
LINE_INTERVAL_IDS = dict(zip((None, 0.95, 0.68, 0.99, "sd"), LINE_INTERVALS))


def lineplot(
    data,
    x,
    y,
    *,
    color=None,
    facet_col=None,
    facet_row=None,
    style=None,
    width=None,
    agg="mean",
    interval=None,
    interval_style="band",
    markers=True,
    date_group=None,
    dayfirst=True,
    orders=None,
    palette=None,
    strict=True,
) -> Result:
    """Lines of numeric ``y`` along ``x``, one per ``color`` and ``style`` (dashes) value,
    in facet panels. ``agg``: "mean", "median", "sum", "min", "max" or "raw" (every row).
    With mean, ``interval`` (0.68, 0.95, 0.99 or "sd") as a "band" or "errorbars".
    ``width``: a numeric column; each line's width follows its mean. A date ``x`` is
    grouped by ``date_group`` ("week", "month", "quarter", "year"). The points are
    ``table("summary")``."""
    params = dict(
        x=x,
        y=y,
        color=color,
        facet_col=facet_col,
        facet_row=facet_row,
        style=style,
        width=width,
        agg=agg,
        interval=interval,
        interval_style=interval_style,
        markers=markers,
        date_group=date_group,
        dayfirst=dayfirst,
        orders=orders,
        palette=palette,
        strict=strict,
    )
    frame, start = _frame(data)
    check_mapping(
        "lineplot",
        frame,
        strict,
        x=x,
        y=y,
        color=color,
        facet_col=facet_col,
        facet_row=facet_row,
        style=style,
        width=width,
    )
    PALETTE_ = _palette(palette)
    var_x, var_y = x, y
    hue_used = color if color != var_x else None
    facet_col_used, facet_row_used = facet_col, facet_row
    style_used, width_used = style, width
    aggregation = _choice("agg", agg, LINE_AGG_IDS)
    interval_ = (
        _choice("interval", interval, LINE_INTERVAL_IDS)
        if aggregation == "Mean"
        else "None"
    )
    interval_style = _choice(
        "interval_style", interval_style, {"band": "Band", "errorbars": "Error bars"}
    )
    plot_data = frame.copy()
    for name in (hue_used, style_used):
        if name and name in plot_data.columns and not is_text_like(plot_data[name]):
            plot_data[name] = plot_data[name].astype(str)
    x_dates = _x_dates(plot_data[var_x], dayfirst)
    group = None
    if x_dates is not None:
        group = _choice("date_group", date_group or "as-is", DATE_GROUP_IDS)
        plot_data[var_x] = group_dates(x_dates, group)
    category_orders = _resolve_orders(
        plot_data,
        start,
        [
            None if x_dates is not None else var_x,
            hue_used,
            style_used,
            facet_col_used,
            facet_row_used,
        ],
        orders,
    )
    _apply_orders(plot_data, category_orders)
    if var_y == var_x or pd.to_numeric(plot_data[var_y], errors="coerce").isna().all():
        raise EDALensError(
            f"The lineplot needs a numeric Y other than X; '{var_y}' has no numbers to plot."
        )

    line_keys = [g for g in dict.fromkeys([hue_used, style_used]) if g]
    panel_keys = [g for g in dict.fromkeys([facet_row_used, facet_col_used]) if g]
    summary = line_summary(
        plot_data, var_x, var_y, line_keys + panel_keys, aggregation, interval_
    )
    widths = line_widths(plot_data, line_keys, width_used) if width_used else {}
    facet_col_vals = levels(plot_data[facet_col_used]) if facet_col_used else [None]
    facet_row_vals = levels(plot_data[facet_row_used]) if facet_row_used else [None]
    n_cols = len(facet_col_vals) if facet_col_used else 1
    n_rows = len(facet_row_vals) if facet_row_used else 1
    panel_height = 400
    fig = make_subplots(
        rows=n_rows,
        cols=n_cols,
        shared_yaxes=True,
        shared_xaxes=True,
        horizontal_spacing=0.1,
        # A fixed pixel gap leaves room for each row's x-axis title above the next row's facet title.
        vertical_spacing=min(
            LINEPLOT_ROW_GAP_PX / (panel_height * n_rows), 0.9 / max(1, n_rows - 1)
        ),
        subplot_titles=[
            f"{facet_row_used}: {r} | {facet_col_used}: {c}"
            if facet_row_used and facet_col_used
            else f"{facet_col_used}: {c}"
            if facet_col_used
            else f"{facet_row_used}: {r}"
            if facet_row_used
            else ""
            for r in facet_row_vals
            for c in facet_col_vals
        ],
    )
    # One line per combination of color and style values (one key when both are the same column).
    line_levels = [levels(plot_data[g]) for g in line_keys]
    color_map = {
        hv: PALETTE_[idx % len(PALETTE_)]
        for idx, hv in enumerate(levels(plot_data[hue_used]) if hue_used else [None])
    }
    dash_map = {
        sv: DASHES[idx % len(DASHES)]
        for idx, sv in enumerate(
            levels(plot_data[style_used]) if style_used else [None]
        )
    }
    keys = [k for k in (*line_keys, *panel_keys) if k != var_y] + [var_x]
    value, lower, upper = (free_name(n, keys) for n in ("value", "lower", "upper"))
    seen = set()
    for i_row, row_val in enumerate(facet_row_vals):
        for i_col, col_val in enumerate(facet_col_vals):
            panel = summary
            if facet_row_used:
                panel = panel[panel[facet_row_used] == row_val]
            if facet_col_used:
                panel = panel[panel[facet_col_used] == col_val]
            for combo in itertools.product(*line_levels):
                values = dict(zip(line_keys, combo))
                sub = panel
                for g, v in values.items():
                    sub = sub[sub[g] == v]
                if sub.empty:
                    continue
                color_ = color_map[values.get(hue_used)]
                name = ", ".join(map(str, combo)) or var_y
                line = dict(
                    color=color_,
                    dash=dash_map[values.get(style_used)],
                    width=widths.get(combo, 2),
                )
                has_spread = interval_ != "None" and sub[lower].notna().any()
                if has_spread and interval_style == "Band":
                    band = sub.dropna(subset=[lower, upper])
                    fig.add_trace(
                        go.Scatter(
                            x=pd.concat([band[var_x], band[var_x][::-1]]),
                            y=pd.concat([band[upper], band[lower][::-1]]),
                            fill="toself",
                            fillcolor=_rgba(color_, 0.2),
                            line=dict(width=0),
                            hoverinfo="skip",
                            legendgroup=name,
                            showlegend=False,
                            name=f"{name} ({interval_})",
                        ),
                        row=i_row + 1,
                        col=i_col + 1,
                    )
                scatter_kwargs = dict(
                    x=sub[var_x],
                    y=sub[value],
                    mode="lines" + ("+markers" if markers else ""),
                    name=name,
                    legendgroup=name,
                    showlegend=name not in seen,
                    marker=dict(size=6, color=color_),
                    line=line,
                )
                if has_spread and interval_style == "Error bars":
                    scatter_kwargs["error_y"] = dict(
                        type="data",
                        symmetric=False,
                        array=sub[upper] - sub[value],
                        arrayminus=sub[value] - sub[lower],
                        thickness=1.5,
                        width=5,
                        color=color_,
                    )
                seen.add(name)
                fig.add_trace(
                    go.Scatter(**scatter_kwargs), row=i_row + 1, col=i_col + 1
                )
    raw = aggregation == RAW_VALUES
    y_title = var_y if raw else f"{aggregation} of {var_y}"
    x_title = f"{var_x} ({group.lower()})" if group and group != "As is" else var_x
    legend_title = (
        ", ".join(dict.fromkeys(g for g in (hue_used, style_used) if g)) or None
    )
    title = f"Lineplot: {y_title} by {x_title}"
    fig.update_layout(
        width=1000,
        height=panel_height * n_rows + 80,
        margin=dict(b=80),
        title=title,
        showlegend=bool(legend_title),
        legend_title=legend_title,
    )
    fig.update_xaxes(title_text=x_title, showticklabels=True)
    fig.update_yaxes(title_text=y_title, showticklabels=True)
    if x_dates is not None:
        fig.update_xaxes(type="date")
        if group and DATE_GROUPS[group][1]:
            fig.update_xaxes(tickformat=DATE_GROUPS[group][1])
    elif var_x in category_orders:
        # All panels show the X steps in the chosen order, even where a line lacks some.
        fig.update_xaxes(
            type="category", categoryorder="array", categoryarray=category_orders[var_x]
        )
    result = _result("lineplot", title, fig, params, _defaults(lineplot), summary)
    result.values.update(
        category_orders=category_orders,
        aggregation=aggregation,
        interval=interval_,
        line_keys=line_keys,
        panel_keys=panel_keys,
        y_title=y_title,
        date_group=group,
        x_dates=x_dates is not None,
    )
    return result


def _time_frame(tool, data, x, y, dayfirst, orders, strict):
    frame, start = _frame(data)
    check_mapping(tool, frame, strict, x=x, y=y)
    plot_data = frame.copy()
    x_values = plot_data[x].dropna()
    # Dates are plotted in date order; other text in the order given (default: as it appears).
    if is_text_like(x_values) and not parse_dates(x_values, dayfirst).notna().all():
        order = _resolve_orders(plot_data, start, [x], orders, sort=False)
        _apply_orders(plot_data, order)
    return plot_data


def candlestick(
    data,
    x,
    y=None,
    *,
    ohlc=None,
    range_slider=False,
    hide_weekends=None,
    dayfirst=True,
    orders=None,
    strict=True,
) -> Result:
    """Candles per ``x`` step: from one value column ``y`` (each step's first, highest,
    lowest and last value) or from ``ohlc`` = [open, high, low, close] columns.
    ``hide_weekends``: drop weekend gaps from a date axis (None: when no row is on a weekend)."""
    params = dict(
        x=x,
        y=y,
        ohlc=ohlc,
        range_slider=range_slider,
        hide_weekends=hide_weekends,
        dayfirst=dayfirst,
        orders=orders,
        strict=strict,
    )
    if y is None and not ohlc:
        raise EDALensError(
            "The candlestick plot needs y (one value column) or ohlc (four columns)."
        )
    if ohlc is not None and len(ohlc) != 4:
        raise EDALensError("ohlc takes four columns: open, high, low and close.")
    plot_data = _time_frame(
        "candlestick",
        data,
        x,
        y if not ohlc else (y or ohlc[3]),
        dayfirst,
        orders,
        strict,
    )
    for col in ohlc or ():
        if col not in plot_data.columns:
            raise EDALensError(f"No column {col!r} for ohlc.")
    if hide_weekends is None:
        weekends = has_weekend_dates(plot_data[x], dayfirst)
        hide_weekends = weekends is False
    y_label = y if not ohlc else ", ".join(dict.fromkeys(ohlc))
    title = f"Candlestick of {y_label} by {x}"
    try:
        frame = ohlc_frame(
            plot_data,
            x,
            value=None if ohlc else y,
            ohlc=list(ohlc) if ohlc else None,
            dayfirst=dayfirst,
        )
        fig = candlestick_figure(frame, title, y_label, range_slider, hide_weekends)
    except (KeyError, TypeError, ValueError) as exc:
        raise EDALensError(f"Could not build the candlestick plot: {exc}") from exc
    if fig.data[0].x is None or not len(fig.data[0].x):
        raise EDALensError(f"No data to plot: {x} and {y_label} have no complete rows.")
    return _result("candlestick", title, fig, params, _defaults(candlestick), frame)


def waterfall(
    data, x, y, *, agg="sum", total=True, dayfirst=True, orders=None, strict=True
) -> Result:
    """Each ``x`` step's change of ``y`` (its "sum" or "mean") as rising and falling bars,
    with a ``total`` bar at the end."""
    params = dict(
        x=x, y=y, agg=agg, total=total, dayfirst=dayfirst, orders=orders, strict=strict
    )
    plot_data = _time_frame("waterfall", data, x, y, dayfirst, orders, strict)
    aggregation = _choice("agg", agg, {"sum": "Sum", "mean": "Mean"})
    title = f"Waterfall: {aggregation} of {y} by {x}"
    try:
        changes = waterfall_frame(plot_data, x, y, aggregation, dayfirst)
        fig = waterfall_figure(changes, title, y, total)
    except (KeyError, TypeError, ValueError) as exc:
        raise EDALensError(f"Could not build the waterfall plot: {exc}") from exc
    if fig.data[0].x is None or not len(fig.data[0].x):
        raise EDALensError(f"No data to plot: {x} and {y} have no complete rows.")
    return _result(
        "waterfall",
        title,
        fig,
        params,
        _defaults(waterfall),
        changes.rename(y).to_frame(),
    )
