"""The tool registry: every analysis with a description of its options.

The options' kinds, choices, ranges and help text live here once. Notebook
widgets (:func:`edalens.interact`) build their controls from them, and a test
checks they match the functions' signatures.

>>> import edalens
>>> [t.name for t in edalens.tools.list_tools("timeseries")]
>>> edalens.tools.get("anomalies").options
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from edalens import stats, ts, viz

KINDS = ("choice", "int", "float", "bool", "column", "columns", "text")


@dataclass(frozen=True)
class Option:
    """One keyword argument of a tool.

    ``choices`` are the values the function takes; ``labels`` how they read in a
    control. ``range`` is (min, max, step) for numbers. ``columns``: which columns
    a column option accepts ("numeric", "categorical" or "any"). ``when``: shown as
    usable only if it returns True for the other options' values. ``widget=False``:
    no notebook control (e.g. objects or lists of names).
    """

    name: str
    kind: str
    default: Any = None
    choices: tuple = ()
    labels: dict = field(default_factory=dict)
    range: Optional[tuple] = None
    columns: str = "any"
    required: bool = False
    start: str = ""  # Column kind shown first in a menu that also offers None.
    help: str = ""
    when: Optional[Callable[[dict], bool]] = None
    widget: bool = True  # False: an argument for code, not a notebook control.

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"Option kind must be one of {KINDS}, not {self.kind!r}.")

    def label(self, value) -> str:
        return self.labels.get(value, "None" if value is None else str(value))


@dataclass(frozen=True)
class Tool:
    name: str  # "ts.anomalies"
    module: str  # "timeseries", "statistics" or "visualization"
    title: str  # The app's section name.
    func: Callable
    data: str  # What the first argument is: "series", "frame" or "result".
    options: tuple = ()

    @property
    def short_name(self) -> str:
        return self.name.split(".", 1)[1]

    def option(self, name: str) -> Option:
        return next(o for o in self.options if o.name == name)

    def __call__(self, *args, **kwargs):
        return self.func(*args, **kwargs)


_REGISTRY: dict = {}


def register(tool: Tool) -> Tool:
    if tool.name in _REGISTRY:
        raise ValueError(f"A tool named {tool.name!r} is already registered.")
    _REGISTRY[tool.name] = tool
    return tool


def list_tools(module: Optional[str] = None) -> list:
    """Registered tools, optionally of one module ("timeseries", "statistics", "visualization")."""
    return [t for t in _REGISTRY.values() if module is None or t.module == module]


def get(name) -> Tool:
    """A tool by full name ("ts.trend"), short name when unique ("trend") or function."""
    if isinstance(name, Tool):
        return name
    if callable(name):
        found = [t for t in _REGISTRY.values() if t.func is name]
    elif name in _REGISTRY:
        return _REGISTRY[name]
    else:
        found = [t for t in _REGISTRY.values() if t.short_name == name]
    if len(found) == 1:
        return found[0]
    if found:
        raise KeyError(f"{name!r} is ambiguous: {', '.join(t.name for t in found)}.")
    raise KeyError(
        f"No tool {getattr(name, '__name__', name)!r}; choose one of: {', '.join(_REGISTRY)}."
    )


# -- Shared options --------------------------------------------------------------------------
def _layout_options():
    return (
        Option(
            "layout",
            "choice",
            "panels",
            ts.LAYOUTS,
            ts.LAYOUT_LABELS,
            help="Several variables: a figure each, stacked panels sharing the dates, or one chart.",
        ),
        Option(
            "same_y",
            "bool",
            False,
            help="Panels on one scale, to compare levels.",
            when=lambda v: v.get("layout") == "panels",
        ),
    )


def _variable(help="The variable (None: the first one)."):
    return Option("variable", "column", None, columns="numeric", help=help)


AGG_LABELS = {a: a.capitalize() for a in ts.PROFILE_AGGREGATIONS}
# The options of ts.prepare, offered with every Time Series tool given a DataFrame.
PREPARE = (
    Option(
        "variables",
        "columns",
        None,
        columns="numeric",
        help="Numeric columns to analyse (None: the first).",
    ),
    Option(
        "freq",
        "choice",
        None,
        (None, *ts.FREQUENCIES),
        {None: "None", **{f: f.capitalize() for f in ts.FREQUENCIES}},
        help="Summarize to one value per period.",
    ),
    Option(
        "agg",
        "choice",
        "mean",
        ts.AGGREGATIONS,
        {"mean": "Mean", "sum": "Sum"},
        help="How a period's values are combined.",
        when=lambda v: v.get("freq") is not None,
    ),
    Option(
        "smooth",
        "int",
        0,
        range=(0, 60, 1),
        help="Rolling-mean window for plots (0: none).",
    ),
)

# -- Time Series -----------------------------------------------------------------------------
for _tool in (
    Tool(
        "ts.plot",
        "timeseries",
        "Time Series Visualization",
        ts.plot,
        "series",
        (
            *_layout_options(),
            Option(
                "bands",
                "bool",
                True,
                help="±1 rolling SD bands (each also toggles from the legend).",
            ),
        ),
    ),
    Tool(
        "ts.decompose",
        "timeseries",
        "Decomposition & ACF/PACF",
        ts.decompose,
        "series",
        (
            Option(
                "method",
                "choice",
                "statsmodels",
                ("statsmodels", "prophet"),
                {"statsmodels": "Statsmodels", "prophet": "Prophet"},
            ),
            Option(
                "period",
                "int",
                12,
                range=(2, 60, 1),
                help="Season length in points.",
                when=lambda v: v.get("method") == "statsmodels",
            ),
            _variable(),
        ),
    ),
    Tool(
        "ts.anomalies",
        "timeseries",
        "Anomaly Detection",
        ts.anomalies,
        "series",
        (
            Option(
                "contamination",
                "float",
                0.05,
                range=(0.01, 0.5, 0.01),
                help="Expected share of anomalous points.",
            ),
            Option(
                "joint",
                "bool",
                False,
                help="Dates whose combination of values is unusual (several variables).",
            ),
            Option(
                "local",
                "bool",
                True,
                help="Judge each point against its local level (remove the trend).",
            ),
            Option(
                "window",
                "int",
                15,
                range=(3, 365, 2),
                help="Points around, for the local level.",
                when=lambda v: v.get("local"),
            ),
            *_layout_options(),
        ),
    ),
    Tool(
        "ts.profiles",
        "timeseries",
        "Temporal Profiles",
        ts.profiles,
        "series",
        (
            Option("unit", "choice", "hour", tuple(ts.PROFILE_UNITS), ts.PROFILE_UNITS),
            Option(
                "kind",
                "choice",
                "box",
                ("box", "line"),
                {"box": "Boxplot", "line": "Lineplot"},
            ),
            Option(
                "agg",
                "choice",
                "mean",
                ts.PROFILE_AGGREGATIONS,
                AGG_LABELS,
                when=lambda v: v.get("kind") == "line",
            ),
            Option(
                "spread",
                "choice",
                "sd",
                ("sd", "minmax", None),
                {"minmax": "Avg min / max", "sd": "±1 SD", None: "None"},
                help="Lines: ±1 SD or the average daily min and max.",
                when=lambda v: v.get("kind") == "line",
            ),
            Option(
                "spread_style",
                "choice",
                "lines",
                ("lines", "band"),
                {"lines": "Dashed lines", "band": "Shaded band"},
                when=lambda v: v.get("kind") == "line" and v.get("spread") is not None,
            ),
            _variable("The variable (None: every prepared variable)."),
            *_layout_options(),
        ),
    ),
    Tool(
        "ts.calendar",
        "timeseries",
        "Calendar Heatmap",
        ts.calendar,
        "series",
        (
            Option(
                "kind",
                "choice",
                "daily",
                ("daily", "hourly"),
                {"daily": "Daily", "hourly": "Hourly"},
            ),
            Option(
                "colorscale",
                "choice",
                None,
                (None, *ts.COLORSCALES),
                {None: "Auto"},
            ),
            _variable(),
        ),
    ),
    Tool(
        "ts.heatmap_profiles",
        "timeseries",
        "Heatmap Profiles",
        ts.heatmap_profiles,
        "series",
        (
            Option(
                "profile",
                "choice",
                "monthly",
                tuple(ts.HEATMAP_PROFILES),
                {k: v[3] for k, v in ts.HEATMAP_PROFILES.items()},
            ),
            Option("agg", "choice", "mean", ts.PROFILE_AGGREGATIONS, AGG_LABELS),
            Option("colorscale", "choice", "Viridis", ts.COLORSCALES),
            _variable("The variable (None: every prepared variable, a row each)."),
        ),
    ),
    Tool(
        "ts.forecast",
        "timeseries",
        "Forecasting",
        ts.forecast,
        "series",
        (
            Option(
                "method",
                "choice",
                "prophet",
                tuple(ts.FORECAST_METHODS),
                ts.FORECAST_METHODS,
            ),
            Option(
                "horizon",
                "int",
                None,
                range=(1, 8760, 1),
                help="Steps ahead (None: by frequency).",
            ),
            Option(
                "ci",
                "float",
                0.95,
                range=(0.8, 0.99, 0.01),
                help="Prediction interval.",
            ),
            Option(
                "flag_anomalies",
                "bool",
                True,
                help="Isolation Forest on the residuals.",
            ),
            Option(
                "contamination",
                "float",
                0.05,
                range=(0.01, 0.2, 0.01),
                when=lambda v: v.get("flag_anomalies"),
            ),
            *_layout_options(),
        ),
    ),
    Tool(
        "ts.changepoints",
        "timeseries",
        "Changepoint Analysis",
        ts.changepoints,
        "series",
        (
            Option(
                "flexibility",
                "float",
                0.15,
                range=(0.01, 0.5, 0.01),
                help="Higher: more trend changes.",
            ),
            Option(
                "mode",
                "choice",
                "auto",
                ("auto", "fixed"),
                {"auto": "Auto", "fixed": "Fixed number"},
            ),
            Option(
                "percentile",
                "float",
                90,
                range=(50, 99, 1),
                help="Change importance percentile.",
                when=lambda v: v.get("mode") == "auto",
            ),
            Option(
                "n",
                "int",
                5,
                range=(1, 20, 1),
                help="Number of changepoints.",
                when=lambda v: v.get("mode") == "fixed",
            ),
            Option("yearly", "bool", False, help="Yearly seasonality."),
            *_layout_options(),
        ),
    ),
    Tool(
        "ts.trend",
        "timeseries",
        "Trend Analysis",
        ts.trend,
        "series",
        (
            Option(
                "trends",
                "choice",
                ("linear", "quadratic"),
                (
                    ("linear",),
                    ("quadratic",),
                    ("lowess",),
                    ("linear", "quadratic"),
                    ("linear", "lowess"),
                    ("quadratic", "lowess"),
                    ("linear", "quadratic", "lowess"),
                ),
                {
                    ("linear",): "Linear",
                    ("quadratic",): "Quadratic",
                    ("lowess",): "LOWESS",
                    ("linear", "quadratic"): "Linear + Quadratic",
                    ("linear", "lowess"): "Linear + LOWESS",
                    ("quadratic", "lowess"): "Quadratic + LOWESS",
                    ("linear", "quadratic", "lowess"): "Linear + Quadratic + LOWESS",
                },
                help="The trends drawn over each series.",
            ),
            Option(
                "lowess_frac",
                "float",
                0.3,
                range=(0.05, 1.0, 0.01),
                help="LOWESS span: the share of points in each local fit (smaller: more detail).",
                when=lambda v: "lowess" in (v.get("trends") or ()),
            ),
            Option(
                "seasonality",
                "choice",
                (),
                (
                    (),
                    ("month",),
                    ("weekday",),
                    ("hour",),
                    ("month", "weekday"),
                    ("month", "hour"),
                    ("weekday", "hour"),
                    ("month", "weekday", "hour"),
                ),
                {
                    (): "Keep it",
                    ("month",): "Month",
                    ("weekday",): "Day of week",
                    ("hour",): "Hour",
                    ("month", "weekday"): "Month + Day of week",
                    ("month", "hour"): "Month + Hour",
                    ("weekday", "hour"): "Day of week + Hour",
                    ("month", "weekday", "hour"): "Month + Day of week + Hour",
                },
                help="Seasonal cycles taken out before fitting the trends.",
            ),
            *_layout_options(),
        ),
    ),
):
    register(_tool)

# -- Statistics ------------------------------------------------------------------------------
OUTLIERS = {"iqr": "IQR", "zscore": "Z-score"}
for _tool in (
    Tool(
        "stats.summary",
        "statistics",
        "Summary",
        stats.summary,
        "frame",
        (Option("outliers", "choice", "iqr", tuple(OUTLIERS), OUTLIERS),),
    ),
    Tool(
        "stats.compare",
        "statistics",
        "Compare groups",
        stats.compare,
        "frame",
        (
            Option("value", "column", None, columns="numeric", required=True),
            Option("group", "column", None, columns="categorical", required=True),
            Option("test", "choice", "parametric", tuple(stats.TESTS), stats.TESTS),
            Option(
                "equal_var",
                "bool",
                False,
                help="Student's t-test and the classic ANOVA instead of Welch's.",
                when=lambda v: v.get("test") == "parametric",
            ),
            Option(
                "posthoc",
                "choice",
                "auto",
                ("auto", *stats.POSTHOC, None),
                {"auto": "Auto", **stats.POSTHOC},
            ),
            Option(
                "confidence",
                "choice",
                0.95,
                (0.90, 0.95, 0.99),
                {0.90: "90%", 0.95: "95%", 0.99: "99%"},
            ),
            Option(
                "assumptions",
                "bool",
                True,
                help="Normality per group and equal variances.",
            ),
        ),
    ),
    Tool(
        "stats.paired",
        "statistics",
        "Compare groups (paired, or weekdays and weekends)",
        stats.paired,
        "frame",
        (
            Option("values", "columns", None, columns="numeric"),
            Option("group", "column", None, columns="categorical"),
            Option("pair", "column", None),
            Option("levels", "columns", None, widget=False),
            Option("date", "column", None),
            Option(
                "min_per_day",
                "int",
                1,
                range=(1, 1440, 1),
                when=lambda v: v.get("date") is not None,
            ),
            Option("block", "int", None, range=(1, 52, 1), widget=False),
            Option(
                "confidence",
                "choice",
                0.95,
                (0.90, 0.95, 0.99),
                {0.90: "90%", 0.95: "95%", 0.99: "99%"},
            ),
            Option("repeats", "int", 10_000, range=(100, 100_000, 100), widget=False),
            Option("seed", "int", 0, widget=False),
        ),
    ),
    Tool(
        "stats.association",
        "statistics",
        "Compare groups (two categorical columns)",
        stats.association,
        "frame",
        (
            Option("a", "column", None, columns="categorical", required=True),
            Option("b", "column", None, columns="categorical", required=True),
        ),
    ),
    Tool(
        "stats.correlations",
        "statistics",
        "Correlations",
        stats.correlations,
        "frame",
        (
            Option("columns", "columns", None, columns="numeric"),
            Option(
                "method",
                "choice",
                "pearson",
                ("pearson", "spearman", "kendall"),
                {"pearson": "Pearson", "spearman": "Spearman", "kendall": "Kendall"},
            ),
            Option("top", "int", 10, range=(1, 50, 1), help="Strongest pairs listed."),
        ),
    ),
    Tool(
        "stats.cramers_v",
        "statistics",
        "Correlations (categorical)",
        stats.cramers_v,
        "frame",
        (Option("columns", "columns", None, columns="categorical"),),
    ),
    Tool(
        "stats.outliers",
        "statistics",
        "Outliers",
        stats.outliers,
        "frame",
        (
            Option("columns", "columns", None, columns="numeric"),
            Option("method", "choice", "iqr", tuple(OUTLIERS), OUTLIERS),
            Option(
                "threshold",
                "float",
                None,
                range=(0.5, 10.0, 0.5),
                help="k (None: 1.5 for IQR, 3 for Z-score).",
            ),
        ),
    ),
    Tool(
        "stats.pca",
        "statistics",
        "PCA",
        stats.pca,
        "frame",
        (
            Option("columns", "columns", None, columns="numeric"),
            Option("standardize", "bool", True, help="Scale every column to SD 1."),
            Option("color", "column", None, columns="categorical"),
            Option("x", "text", "PC1"),
            Option("y", "text", "PC2"),
            Option("points", "bool", True, help="Show rows (scores)."),
            Option("arrows", "bool", True, help="Show variables (loadings)."),
            Option(
                "components",
                "int",
                6,
                range=(1, 20, 1),
                help="Components in the loadings chart.",
            ),
        ),
    ),
    Tool(
        "stats.fit_distribution",
        "statistics",
        "Distributions",
        stats.fit_distribution,
        "frame",
        (
            Option("column", "column", None, columns="numeric"),
            Option(
                "discrete",
                "choice",
                None,
                (None, False, True),
                {None: "Auto", False: "Continuous", True: "Discrete (counts)"},
            ),
            Option(
                "candidates",
                "text",
                None,
                help="Distribution names (None: the usual ones).",
                widget=False,
            ),
            Option(
                "metric",
                "choice",
                None,
                (None, *stats.METRICS),
                {None: "Auto", **stats.METRICS},
            ),
            Option("binomial_n", "int", None, range=(1, 10_000, 1)),
            Option("fix_loc", "bool", False, help="Start positive distributions at 0."),
            Option("show", "int", 3, range=(1, 10, 1), help="Best fits drawn."),
            Option(
                "qq",
                "text",
                None,
                help="Fit for the QQ plot (None: the best).",
                widget=False,
            ),
            Option("label", "text", None, widget=False),
        ),
    ),
    Tool(
        "stats.probability",
        "statistics",
        "Probability calculator",
        stats.probability,
        "result",
        (
            Option(
                "kind", "choice", "le", tuple(stats.PROBABILITIES), stats.PROBABILITIES
            ),
            Option("a", "float", None, when=lambda v: v.get("kind") != "quantile"),
            Option("b", "float", None, when=lambda v: v.get("kind") == "between"),
            Option(
                "q",
                "float",
                0.5,
                range=(0.001, 0.999, 0.001),
                when=lambda v: v.get("kind") == "quantile",
            ),
            Option(
                "name",
                "text",
                None,
                help="A fit by name (None: the best).",
                widget=False,
            ),
            Option("params", "text", None, widget=False),
            Option("discrete", "bool", None, widget=False),
            Option("data", "text", None, widget=False),
            Option("label", "text", None, widget=False),
        ),
    ),
):
    register(_tool)


# -- Visualization -----------------------------------------------------------------------------
def _col(name, columns="any", required=False, **kwargs):
    return Option(name, "column", None, columns=columns, required=required, **kwargs)


def _roles(x="numeric", y=None, x_required=True, y_required=True, facets=True):
    roles = [_col("x", x, x_required)]
    if y:
        roles.append(_col("y", y, y_required))
    roles.append(_col("color", "categorical"))
    if facets:
        roles += [_col("facet_col", "categorical"), _col("facet_row", "categorical")]
    return tuple(roles)


def _common(sampled=False, palette=True):
    options = [
        Option(
            "orders", "text", None, help="{column: [levels in order]}.", widget=False
        )
    ]
    if palette:
        options.append(
            Option("palette", "text", None, help="A list of colours.", widget=False)
        )
    if sampled:
        options += [
            Option(
                "max_rows",
                "int",
                viz.SAMPLE_ROWS,
                help="Rows drawn (None: all).",
                widget=False,
            ),
            Option("seed", "int", 0, widget=False),
        ]
    options.append(
        Option(
            "strict", "bool", True, help="Off: any column for any role.", widget=False
        )
    )
    return tuple(options)


def _heat_show(values) -> str:
    """The heatmap's view, as the function resolves show=None."""
    return values.get("show") or (
        "category" if values.get("x") is not None else "values"
    )


def _heat_observations(values) -> bool:
    """Heatmap views whose observations can be ordered or clustered."""
    show = _heat_show(values)
    return show == "values" or (
        show == "distance" and values.get("between") == "observations"
    )


def _heat_variables(values) -> bool:
    """Heatmap views whose variables can be clustered."""
    show = _heat_show(values)
    return show in ("values", "correlation") or (
        show == "distance" and values.get("between") != "observations"
    )


def _heat_tree(values) -> bool:
    """Something is clustered: linkage and dendrograms apply."""
    return _heat_show(values) != "category" and (
        values.get("row_order") == "cluster" or bool(values.get("cluster_columns"))
    )


def _flat(values) -> bool:
    """Scatter's 2D layers: not in 3D."""
    return values.get("z") is None


def _has_fit(method):
    def shown(values):
        fit = values.get("fit")
        return fit == method or (isinstance(fit, (tuple, list)) and method in fit)

    return shown


def _ids(mapping):
    return tuple(mapping), dict(mapping)


DATE_GROUPS = {
    None: "As is",
    **{k: v for k, v in viz.DATE_GROUP_IDS.items() if k != "as-is"},
}
COLORSCALES = (
    "Viridis",
    "Plasma",
    "Inferno",
    "Magma",
    "Cividis",
    "Blues",
    "Reds",
    "Greens",
    "RdBu_r",
)
_dates = (
    Option(
        "date_group",
        "choice",
        None,
        *_ids(DATE_GROUPS),
        help="Group a date X by week, month...",
    ),
    Option("dayfirst", "bool", True, help="Text dates read day first (31/12/2023)."),
)
for _tool in (
    Tool(
        "viz.bars",
        "visualization",
        "Bars",
        viz.bars,
        "frame",
        (
            _col("x", start="categorical"),
            _col("y"),
            *_roles(None)[1:],
            Option(
                "kind",
                "choice",
                "bars",
                ("bars", "heatmap"),
                {"bars": "Bars", "heatmap": "Heatmap"},
            ),
            Option(
                "agg",
                "choice",
                None,
                (None, *viz.BAR_AGG_IDS),
                {None: "Auto", **viz.BAR_AGG_IDS},
                when=lambda v: v.get("y") is not None,
            ),
            Option("scale", "choice", "values", *_ids(viz.BAR_SCALE_IDS)),
            Option(
                "error",
                "choice",
                "none",
                *_ids(viz.BAR_ERROR_IDS),
                when=lambda v: v.get("agg") == "mean",
            ),
            Option("stacked", "bool", False, when=lambda v: v.get("color") is not None),
            Option("labels", "bool", True, help="Values on the bars."),
            *_dates,
            Option(
                "top", "int", None, help="Only the categories with the largest bars."
            ),
            *_common(),
        ),
    ),
    Tool(
        "viz.boxes",
        "visualization",
        "Boxes",
        viz.boxes,
        "frame",
        (
            _col("x"),
            _col("y", start="numeric"),
            *_roles(None)[1:],
            Option(
                "kind",
                "choice",
                "box",
                ("box", "violin"),
                {"box": "Box", "violin": "Violin"},
            ),
            Option("points", "bool", False, help="Overlay every point."),
            Option(
                "interval",
                "choice",
                None,
                (None, 0.68, 0.95, 0.99),
                {None: "None", 0.68: "68% CI", 0.95: "95% CI", 0.99: "99% CI"},
                help="Mean ± CI per group.",
            ),
            Option(
                "interval_style",
                "choice",
                None,
                (None, "points", "band"),
                {
                    None: "Auto",
                    "points": "Points and error bars",
                    "band": "Line and band",
                },
                when=lambda v: v.get("interval") is not None,
            ),
            *_common(),
        ),
    ),
    Tool(
        "viz.lineplot",
        "visualization",
        "Lineplot",
        viz.lineplot,
        "frame",
        (
            *_roles("any", "numeric"),
            _col("style", "categorical", help="Dashes per value."),
            _col("width", "numeric", help="Line width by its mean."),
            Option("agg", "choice", "mean", *_ids(viz.LINE_AGG_IDS)),
            Option(
                "interval",
                "choice",
                None,
                (None, 0.95, 0.68, 0.99, "sd"),
                {
                    None: "None",
                    0.95: "95% CI",
                    0.68: "68% CI",
                    0.99: "99% CI",
                    "sd": "SD",
                },
                when=lambda v: v.get("agg") == "mean",
            ),
            Option(
                "interval_style",
                "choice",
                "band",
                ("band", "errorbars"),
                {"band": "Band", "errorbars": "Error bars"},
                when=lambda v: v.get("agg") == "mean" and v.get("interval") is not None,
            ),
            Option("markers", "bool", True),
            *_dates,
            *_common(),
        ),
    ),
    Tool(
        "viz.histogram",
        "visualization",
        "Histogram",
        viz.histogram,
        "frame",
        (
            *_roles(),
            Option("multiple", "choice", "layer", ("layer", "dodge", "stack")),
            Option("stat", "choice", "count", viz.HISTOGRAM_STATS),
            Option("element", "choice", "bars", ("bars", "step")),
            Option(
                "fill",
                "float",
                0.3,
                range=(0.0, 1.0, 0.05),
                help="Fill under step outlines.",
                when=lambda v: v.get("element") == "step",
            ),
            Option(
                "opacity",
                "float",
                None,
                range=(0.1, 1.0, 0.05),
                help="Bar opacity (None: 0.6 layered, else 1).",
                when=lambda v: v.get("element") == "bars",
            ),
            Option(
                "common_norm",
                "bool",
                False,
                help="Normalize all colors of a panel together.",
                when=lambda v: v.get("stat") != "count" and v.get("color") is not None,
            ),
            Option("cumulative", "bool", False),
            *_common(),
        ),
    ),
    Tool(
        "viz.density",
        "visualization",
        "Density 1",
        viz.density,
        "frame",
        (
            *_roles(),
            Option("multiple", "choice", "layer", ("layer", "stack")),
            Option(
                "common_norm", "bool", False, when=lambda v: v.get("color") is not None
            ),
            Option("cumulative", "bool", False),
            Option("rug", "bool", False),
            *_common(),
        ),
    ),
    Tool(
        "viz.density2d",
        "visualization",
        "Density 2",
        viz.density2d,
        "frame",
        (
            *_roles("numeric", "numeric"),
            Option(
                "kind",
                "choice",
                "hist",
                ("hist", "kde"),
                {"hist": "2D histogram", "kde": "KDE contours"},
            ),
            Option(
                "counts",
                "bool",
                False,
                help="Counts instead of density.",
                when=lambda v: v.get("kind") == "hist",
            ),
            Option("rug", "bool", False),
            Option(
                "scatter",
                "bool",
                False,
                help="Show the points.",
                when=lambda v: v.get("kind") == "kde",
            ),
            Option(
                "gradient",
                "bool",
                False,
                help="Fill the contours.",
                when=lambda v: v.get("kind") == "kde",
            ),
            *_common(sampled=True),
        ),
    ),
    Tool(
        "viz.scatter",
        "visualization",
        "Scatter",
        viz.scatter,
        "frame",
        (
            *_roles("numeric", "numeric"),
            _col("size", "numeric"),
            _col("style", "categorical", help="Marker symbol per value."),
            _col("z", "numeric", help="A third axis: a 3D scatter."),
            Option("points", "bool", True, help="Draw the points."),
            Option(
                "opacity",
                "float",
                0.8,
                range=(0.0, 1.0, 0.01),
                when=lambda v: v.get("points", True),
            ),
            Option(
                "size_max",
                "int",
                10,
                range=(5, 100, 5),
                when=lambda v: v.get("points", True),
            ),
            Option(
                "size_scale",
                "choice",
                "none",
                *_ids(viz.SIZE_SCALE_IDS),
                when=lambda v: v.get("points", True) and v.get("size") is not None,
            ),
            Option(
                "fade",
                "bool",
                False,
                help="Fade points where they are sparse.",
                when=lambda v: v.get("points", True) and v.get("z") is None,
            ),
            Option("projections", "bool", False, when=lambda v: v.get("z") is not None),
            Option(
                "density",
                "choice",
                None,
                (None, *viz.DENSITY_IDS),
                {None: "None", **viz.DENSITY_IDS},
                help="A 2D histogram of every row, or contours per colour.",
                when=_flat,
            ),
            Option(
                "counts",
                "bool",
                False,
                help="Counts instead of density.",
                when=lambda v: v.get("density") == "hist",
            ),
            Option(
                "fit",
                "choice",
                None,
                (None, "polynomial", "lowess", ("polynomial", "lowess")),
                {
                    None: "None",
                    "polynomial": "Polynomial",
                    "lowess": "LOWESS",
                    ("polynomial", "lowess"): "Polynomial and LOWESS",
                },
                help="Fitted lines, on every row.",
                when=_flat,
            ),
            Option("order", "int", 1, range=(1, 3, 1), when=_has_fit("polynomial")),
            Option(
                "ci",
                "choice",
                0.95,
                (None, 0.68, 0.90, 0.95, 0.99),
                {None: "No band", 0.68: "68%", 0.90: "90%", 0.95: "95%", 0.99: "99%"},
                when=_has_fit("polynomial"),
            ),
            Option(
                "lowess_frac",
                "float",
                0.66,
                range=(0.05, 1.0, 0.01),
                when=_has_fit("lowess"),
            ),
            Option(
                "per_color",
                "bool",
                True,
                help="A fit per colour (off: one for all rows).",
                when=lambda v: v.get("fit") is not None and v.get("color") is not None,
            ),
            Option(
                "marginal_x",
                "choice",
                None,
                (None, *viz.MARGINAL_IDS),
                {None: "None"},
                when=lambda v: _flat(v)
                and not (v.get("facet_col") or v.get("facet_row")),
            ),
            Option(
                "marginal_y",
                "choice",
                "same",
                ("same", None, *viz.MARGINAL_IDS),
                {"same": "Same as X", None: "None"},
                when=lambda v: v.get("marginal_x") is not None,
            ),
            Option(
                "rug",
                "bool",
                False,
                help="Ticks for every value, in each panel.",
                when=_flat,
            ),
            *_common(sampled=True),
        ),
    ),
    Tool(
        "viz.catplot",
        "visualization",
        "Catplot",
        viz.catplot,
        "frame",
        (
            *_roles("categorical", "numeric"),
            _col("size", "numeric"),
            Option("kind", "choice", "strip", ("strip", "swarm")),
            Option("marker_size", "int", 10, range=(5, 50, 5)),
            *_common(sampled=True),
        ),
    ),
    Tool(
        "viz.missing",
        "visualization",
        "Missing values",
        viz.missing,
        "frame",
        (
            Option("kind", "choice", "matrix", viz.MISSING_KINDS),
            Option(
                "hide_complete",
                "bool",
                False,
                help="Leave out columns without gaps.",
                when=lambda v: v.get("kind") == "bars",
            ),
        ),
    ),
    Tool(
        "viz.correlation",
        "visualization",
        "Correlation",
        viz.correlation,
        "frame",
        (
            Option("columns", "columns", None, columns="numeric"),
            Option("method", "choice", "pearson", viz.CORRELATION_METHODS),
            Option("colorscale", "choice", None, (None, *COLORSCALES), {None: "Auto"}),
        ),
    ),
    Tool(
        "viz.clustermap",
        "visualization",
        "Clustermap",
        viz.clustermap,
        "frame",
        (
            Option("columns", "columns", None, columns="numeric"),
            Option("method", "choice", "pearson", viz.CORRELATION_METHODS),
            Option("linkage", "choice", "average", viz.LINKAGE_METHODS),
            Option("colorscale", "choice", None, (None, *COLORSCALES), {None: "Auto"}),
        ),
    ),
    Tool(
        "viz.pairplot",
        "visualization",
        "Pairplot",
        viz.pairplot,
        "frame",
        (
            _col("color", "categorical"),
            Option("columns", "columns", None, columns="numeric"),
            *_common(sampled=True),
        ),
    ),
    Tool(
        "viz.regression",
        "visualization",
        "Regression",
        viz.regression,
        "frame",
        (
            *_roles("numeric", "numeric"),
            Option(
                "methods",
                "text",
                ("polynomial",),
                help="Any of 'polynomial' and 'lowess'.",
                widget=False,
            ),
            Option("order", "int", 1, range=(1, 3, 1)),
            Option(
                "ci",
                "choice",
                0.95,
                (0.68, 0.90, 0.95, 0.99),
                {0.68: "68%", 0.90: "90%", 0.95: "95%", 0.99: "99%"},
            ),
            Option("lowess_frac", "float", 0.66, range=(0.05, 1.0, 0.01)),
            Option("rug", "bool", False, help="Ticks in each facet panel."),
            Option(
                "marginal_x", "choice", None, (None, *viz.MARGINAL_IDS), {None: "None"}
            ),
            Option(
                "marginal_y",
                "choice",
                "same",
                ("same", None, *viz.MARGINAL_IDS),
                {"same": "Same as X", None: "None"},
            ),
            Option("per_color", "bool", True, help="A fit per color."),
            *_common(sampled=True),
        ),
    ),
    Tool(
        "viz.heatmap",
        "visualization",
        "Heatmap",
        viz.heatmap,
        "frame",
        (
            _col("x", "categorical", when=lambda v: _heat_show(v) == "category"),
            _col("y", "numeric", when=lambda v: _heat_show(v) == "category"),
            Option(
                "show",
                "choice",
                None,
                (None, *viz.HEATMAP_SHOW_IDS),
                {None: "Auto", **viz.HEATMAP_SHOW_IDS},
                help="Auto: By category with an x, Values without.",
            ),
            Option(
                "columns",
                "columns",
                None,
                columns="numeric",
                when=lambda v: _heat_show(v) != "category",
            ),
            Option(
                "method",
                "choice",
                "pearson",
                viz.CORRELATION_METHODS,
                when=lambda v: _heat_show(v) == "correlation",
            ),
            Option(
                "between",
                "choice",
                "variables",
                *_ids(viz.DISTANCE_BETWEEN_IDS),
                when=lambda v: _heat_show(v) == "distance",
            ),
            Option(
                "scaling",
                "choice",
                "zscore",
                *_ids(viz.HEATMAP_SCALING_IDS),
                when=lambda v: _heat_show(v) in ("values", "distance"),
            ),
            Option(
                "row_order",
                "choice",
                "original",
                *_ids(viz.HEATMAP_ROW_ORDER_IDS),
                when=_heat_observations,
            ),
            _col("sort_by", when=lambda v: v.get("row_order") == "sort"),
            Option(
                "descending", "bool", False, when=lambda v: v.get("row_order") == "sort"
            ),
            Option(
                "cluster_columns",
                "bool",
                False,
                help="Similar variables next to each other.",
                when=_heat_variables,
            ),
            Option(
                "variable_distance",
                "choice",
                None,
                (None, *viz.VARIABLE_DISTANCE_IDS),
                {None: "Auto", **viz.VARIABLE_DISTANCE_IDS},
                help="Auto: 1 − r for correlations, Euclidean for values.",
                when=lambda v: v.get("cluster_columns")
                and _heat_show(v) in ("values", "correlation"),
            ),
            Option(
                "linkage", "choice", "average", viz.LINKAGE_METHODS, when=_heat_tree
            ),
            Option("dendrograms", "bool", True, when=_heat_tree),
            Option(
                "show_values",
                "choice",
                None,
                (None, True, False),
                {None: "Auto", True: "Yes", False: "No"},
                help="Numbers in the cells; Auto: up to 20 variables.",
                when=lambda v: _heat_show(v) in ("correlation", "distance"),
            ),
            Option(
                "variables_on",
                "choice",
                "y",
                ("y", "x"),
                {"y": "Y axis", "x": "X axis"},
                when=lambda v: _heat_show(v) == "values",
            ),
            Option("colorscale", "choice", None, (None, *COLORSCALES), {None: "Auto"}),
            Option(
                "orders",
                "text",
                None,
                help="{column: [levels in order]}.",
                widget=False,
            ),
            Option("seed", "int", 0, widget=False),
            Option(
                "strict",
                "bool",
                True,
                help="Off: any column for any role.",
                widget=False,
            ),
        ),
    ),
    Tool(
        "viz.ridges",
        "visualization",
        "Ridges",
        viz.ridges,
        "frame",
        (
            _col("x", "numeric"),
            _col("y", "categorical"),
            _col("color", "categorical"),
            Option(
                "columns",
                "columns",
                None,
                columns="numeric",
                help="Without y: these columns.",
            ),
            Option("row_height", "int", 200, range=(5, 500, 5)),
            Option(
                "by_row_color",
                "bool",
                False,
                help="A colour per row instead of per color.",
            ),
            Option("style", "choice", "panels", ("panels", "overlap")),
            Option(
                "value",
                "column",
                None,
                columns="numeric",
                help="Overlapping lines: the mean of this column along x, not a density.",
            ),
            Option("peak", "float", 3, range=(0.5, 15, 0.5)),
            Option("spacing", "int", 0, range=(0, 100, 1)),
            Option("dark", "bool", False),
            *_common(),
        ),
    ),
    Tool(
        "viz.candlestick",
        "visualization",
        "Candlestick",
        viz.candlestick,
        "frame",
        (
            _col("x", "categorical", True),
            _col("y", "numeric"),
            Option(
                "ohlc",
                "text",
                None,
                help="[open, high, low, close] columns.",
                widget=False,
            ),
            Option("range_slider", "bool", False),
            Option(
                "hide_weekends",
                "choice",
                None,
                (None, True, False),
                {None: "Auto", True: "Hide", False: "Keep"},
            ),
            Option("dayfirst", "bool", True),
            *_common(palette=False),
        ),
    ),
    Tool(
        "viz.waterfall",
        "visualization",
        "Waterfall",
        viz.waterfall,
        "frame",
        (
            _col("x", "categorical", True),
            _col("y", "numeric", True),
            Option("agg", "choice", "sum", ("sum", "mean")),
            Option("total", "bool", True),
            Option("dayfirst", "bool", True),
            *_common(palette=False),
        ),
    ),
):
    register(_tool)
