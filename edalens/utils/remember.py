"""The last result of a slow time-series tool, kept while its data and options are the same.

Streamlit runs the whole page again on every click; fitting Prophet to years of hourly
data takes about 20 seconds. ``st.cache_data`` is not used: for large tables it looks at
a sample of the rows, so it could miss an edited value and show an old result. Here every
value is compared, and each section keeps only its last result, in its own session.
"""

from __future__ import annotations

from collections.abc import Callable, MutableMapping
from typing import Any

RESULTS = "_remembered_results"


def remembered(state: MutableMapping[str, Any], name: str, func: Callable, series, **options):
    """``func(series, **options)``, or its last result under ``name`` if nothing changed.

    For tools that read only ``series.data`` and its settings (not ``raw`` or ``smoothed``)."""
    settings = (series.variables, series.freq, series.agg, series.smooth, tuple(series.notes), options)
    results = state.setdefault(RESULTS, {})
    kept = results.get(name)
    if kept is not None and kept[0] == settings and kept[1].equals(series.data):
        return kept[2]
    results.pop(name, None)  # Free the old one before making the new one.
    result = func(series, **options)
    results[name] = (settings, series.data.copy(), result)
    return result
