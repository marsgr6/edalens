"""EDALens modules: the app with only the pages one task needs.

``edalens --module timeseries`` (or ``show(df, module="timeseries")``,
``walk(df, module="timeseries")``) opens a Time Series app whose sidebar menu is
the Time Series sections themselves. Visualization and Statistics keep the
pages around them that they rely on: Load data and missing-data imputation (to
bring and clean the data) and the Report.

The launcher passes the module in the ``EDALENS_MODULE`` environment variable;
a ``?module=`` URL parameter overrides it. Kept free of Streamlit imports so
the launcher can validate names cheaply.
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
    """The module's canonical name, or None for the whole app; ValueError if unknown."""
    if value is None:
        return None
    key = str(value).strip().lower()
    if key in FULL:
        return None
    key = ALIASES.get(key, key)
    if key not in MODULES:
        raise ValueError(f"Unknown EDALens module {value!r}; choose one of: {', '.join(MODULES)} (or 'all').")
    return key
