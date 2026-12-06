"""Category helpers shared by the Visualization tools and page: text columns, level
orders (calendar-aware), ordered categoricals, rugs in facet panels and jitter."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px

from edalens.utils.plot_utils import facet_levels, facet_panels, rug_position, rug_trace

PALETTE = px.colors.qualitative.Set2


def is_text_like(values) -> bool:
    """Text or categories: object, category, or pandas' string dtype ("str" in pandas 3)."""
    dtype = values.dtype
    return (
        pd.api.types.is_object_dtype(dtype)
        or isinstance(dtype, pd.CategoricalDtype)
        or pd.api.types.is_string_dtype(dtype)
    )


def text_columns(frame, include_bool=False) -> list:
    """Text-like columns (see is_text_like), plus boolean ones on request."""
    return [
        c for c in frame.columns
        if is_text_like(frame[c]) or (include_bool and pd.api.types.is_bool_dtype(frame[c].dtype))
    ]


_CALENDARS = [
    [m.lower() for m in ("January", "February", "March", "April", "May", "June", "July",
                         "August", "September", "October", "November", "December")],
    [d.lower() for d in ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")],
]


def natural_sort(values: list) -> list:
    """Month and weekday names in calendar order (Jan, February, mon...); others sorted."""
    names = [str(v).strip().lower().rstrip(".") for v in values]
    for calendar in _CALENDARS:
        rank = {}
        for i, full in enumerate(calendar):
            rank[full] = rank[full[:3]] = i
            if full == "september":
                rank["sept"] = i
        if names and all(n in rank for n in names):
            return [v for _, v in sorted(zip((rank[n] for n in names), values), key=lambda pair: pair[0])]
    try:
        return sorted(values)
    except TypeError:  # Mixed types.
        return sorted(values, key=str)


def levels(values) -> list:
    """Distinct non-missing values: in category order for a categorical, else as they appear."""
    if isinstance(values.dtype, pd.CategoricalDtype):
        present = set(values.dropna().unique())
        return [c for c in values.cat.categories if c in present]
    return list(values.dropna().unique())


def ordered_categories(values, order):
    """``values`` as an ordered categorical in ``order``; values left out of it become missing."""
    return pd.Categorical(values.where(values.isin(order)), categories=list(order), ordered=True)


def plain_frame(data: pd.DataFrame) -> tuple:
    """``(copy with category columns as plain text, their category orders)``.

    The orders are where a column's default order starts (the Load data page's order)."""
    frame = data.copy()
    orders = {}
    for col in frame.select_dtypes(include="category").columns:
        orders[col] = [str(c) for c in frame[col].cat.categories]
        # Plain text from here on (missing values stay missing, not "nan").
        frame[col] = frame[col].astype(object).map(lambda v: str(v) if pd.notna(v) else v)
    return frame, orders


def default_order(values: pd.Series, start=None, sort: bool = True) -> list:
    """A column's levels as a Custom Order starts: ``start`` (e.g. the category order) for the
    values it names, then the others; calendar names in calendar order, other text sorted."""
    present = list(pd.unique(values.dropna()))
    if sort:
        present = natural_sort(present)
    if start:
        return [v for v in start if v in present] + [v for v in present if v not in start]
    return present


def add_panel_rugs(fig, data, x, y, hue, facet_col, facet_row, category_orders, palette=PALETTE):
    """Rug ticks for X and Y (per color) in each facet panel of a Plotly Express figure.

    Plotly Express's own rugs are marginal subplots, which cannot be combined
    with facets; these are ticks just outside the data, inside each panel.
    """
    hue = None if hue in (None, 'None') else hue
    facet_col = None if facet_col in (None, 'None') else facet_col
    facet_row = None if facet_row in (None, 'None') else facet_row
    data = data.dropna(subset=[x, y])
    orders = dict(category_orders)
    for facet in (facet_col, facet_row):
        if facet and facet not in orders:  # Plotly Express's order: first appearance.
            orders[facet] = facet_levels(data, facet)
    groups = facet_levels(data, hue, orders) if hue else [None]
    x_at, y_at = rug_position(data[y]), rug_position(data[x])
    _, _, panels = facet_panels(data, facet_col, facet_row, orders, bottom_up=True)
    for row, col, subset, _ in panels:
        for i, group in enumerate(groups):
            part = subset[subset[hue] == group] if hue else subset
            if part.empty:
                continue
            color = palette[i % len(palette)]
            name = str(group) if hue else str(y)
            for trace in (rug_trace(part[x], "x", x_at, color, name), rug_trace(part[y], "y", y_at, color, name)):
                fig.add_trace(trace, row=row, col=col)


def jittered_values(series, jitter_amount=0.3, rng=None):
    rng = rng if rng is not None else np.random
    if pd.api.types.is_numeric_dtype(series):
        return series + rng.uniform(-jitter_amount, jitter_amount, size=len(series))
    codes = pd.Categorical(series).codes
    return codes + rng.uniform(-jitter_amount, jitter_amount, size=len(series))
