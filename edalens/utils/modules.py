"""EDALens modules: the app with only the pages one task needs.

``edalens --module timeseries`` (or ``show(df, module="timeseries")``,
``walk(df, module="timeseries")``) opens a Time Series app whose sidebar menu is
the Time Series sections themselves. Visualization and Statistics keep the
pages around them that they rely on: Load data and missing-data imputation (to
bring and clean the data) and the Report.

Visualization also opens on fewer plots: a family (``viz.distributions``,
``viz.comparisons``, ``viz.relationships``, ``viz.time``, ``viz.missing``), one
plot (``viz.histogram``: no Plot dropdown) or a list (``viz.scatter,regression``).

The launcher passes the module in the ``EDALENS_MODULE`` environment variable;
a ``?module=`` URL parameter overrides it. Kept free of Streamlit imports so
the launcher can validate names cheaply (plot names load ``edalens.viz``).
"""

from __future__ import annotations

from typing import Optional

MODULE_ENV = "EDALENS_MODULE"
MODULES = {  # Name: (title, pages in the sidebar menu).
    "timeseries": ("Time Series", ("Time Series", "Report")),
    "visualization": ("Visualization", ("Load data", "Missing Data Imputation", "Visualization", "Report")),
    "statistics": ("Statistics", ("Load data", "Missing Data Imputation", "Statistics", "Report")),
}
ALIASES = {
    "ts": "timeseries",
    "time-series": "timeseries",
    "time_series": "timeseries",
    "time series": "timeseries",
    "viz": "visualization",
    "vis": "visualization",
    "visualisation": "visualization",
    "stats": "statistics",
    "stat": "statistics",
}
FULL = ("", "all", "full", "none")  # The whole app.


def module_name(value: Optional[str]) -> Optional[str]:
    """The module's canonical name, or None for the whole app; ValueError if unknown.

    Finer Visualization modules come back as ``"visualization.<family>"`` or
    ``"visualization.<plot>,<plot>"`` (the plots' function names).
    """
    if value is None:
        return None
    key = str(value).strip().lower()
    if key in FULL:
        return None
    key, _, plots = key.partition(".")
    key = ALIASES.get(key.strip(), key.strip())
    if key not in MODULES:
        raise ValueError(f"Unknown EDALens module {value!r}; choose one of: {', '.join(MODULES)} (or 'all').")
    if not plots:
        return key
    if key != "visualization":
        raise ValueError(f"Only Visualization opens on fewer plots (viz.<family> or viz.<plot>), not {value!r}.")
    return f"{key}.{_viz_selection(plots)}"


def _viz_selection(text: str) -> str:
    from edalens import viz

    names = [n.strip() for n in text.split(",") if n.strip()]
    if len(names) == 1 and names[0] in viz.FAMILIES:
        return names[0]
    tools = []
    for name in names:
        try:
            tools.append(viz.PLOTS[viz.plot_name(name)].tool)
        except viz.EDALensError:
            raise ValueError(f"Unknown plot {name!r}; choose a family ({', '.join(viz.FAMILIES)}) or plots: "
                             f"{', '.join(s.tool for s in viz.PLOTS.values())}.") from None
    if not tools:
        raise ValueError("Name a family or plots after 'viz.'.")
    return ",".join(dict.fromkeys(tools))


def module_base(module: Optional[str]) -> Optional[str]:
    """"timeseries", "visualization" or "statistics" (None: the whole app)."""
    return module.partition(".")[0] if module else None


def module_plots(module: Optional[str]) -> Optional[tuple]:
    """The app's plot names a finer Visualization module shows (None: all of them)."""
    if not module or "." not in module:
        return None
    from edalens import viz

    selection = module.partition(".")[2]
    if selection in viz.FAMILIES:
        return tuple(viz.FAMILIES[selection])
    return tuple(viz.plot_name(name) for name in selection.split(","))


def module_title(module: Optional[str]) -> Optional[str]:
    """The module's title: "Time Series", "Visualization", "Visualization · Distributions"..."""
    if not module:
        return None
    title = MODULES[module_base(module)][0]
    selection = module.partition(".")[2]
    if not selection:
        return title
    if "," in selection:
        return f"{title} · {len(selection.split(','))} plots"
    return f"{title} · {selection.capitalize()}"
