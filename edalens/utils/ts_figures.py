"""Figures for the Time Series tools (``edalens.ts``), all Plotly and Streamlit-free."""

from __future__ import annotations

import calendar
from typing import Sequence

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from edalens.utils.forecasting import FORECAST_COLOR, OBSERVED_COLOR, _fill

ANOMALY_COLOR = "#d62728"
SERIES_COLORS = px.colors.qualitative.Plotly
TREND_COLOR = "#222222"
TOP_LEGEND = dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)


def _grid(names: Sequence[str], facets: bool):
    rows = len(names) if facets else 1
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                        subplot_titles=list(names) if facets and rows > 1 else None)
    return fig, rows


def _height(rows: int, facets: bool) -> int:
    return 280 * rows + 120 if facets else 500


def _band(series: pd.Series, spread: pd.Series):
    """The ±1 SD band's outline: one closed shape per run of dates with both a value and a
    spread, separated by gaps (None), so a missing period never joins its neighbours."""
    ok = (series.notna() & spread.notna()).to_numpy()
    xs, ys = [], []
    starts = np.flatnonzero(ok & ~np.r_[False, ok[:-1]])
    ends = np.flatnonzero(ok & ~np.r_[ok[1:], False])
    for start, end in zip(starts, ends):
        part, half = series.iloc[start:end + 1], spread.iloc[start:end + 1]
        if xs:
            xs.append(None)
            ys.append(None)
        xs += list(part.index) + list(part.index[::-1])
        ys += list(part + half) + list((part - half)[::-1])
    return xs, ys


def series_figure(smoothed, variables, spread, title, facets=False, same_y=False, bands=True,
                  colors=None) -> go.Figure:
    """The plotted series (summarized, smoothed if a window is set), each with a ±1 SD band of
    ``spread`` (one SD per date). ``bands`` shows them all or leaves them in the legend
    only; either way each band has its own legend entry, so a click there toggles it alone.
    ``colors`` keeps a variable's colour when it is drawn alone."""
    fig, rows = _grid(variables, facets)
    palette = colors or SERIES_COLORS
    for i, col in enumerate(variables):
        row = i + 1 if facets else 1
        color = palette[i % len(palette)]
        series = smoothed[col]
        fig.add_trace(go.Scatter(x=series.index, y=series, mode="lines", name=col, legendgroup=col,
                                 line=dict(color=color)), row=row, col=1)
        band_x, band_y = _band(series, spread[col].reindex(series.index))
        fig.add_trace(go.Scatter(x=band_x, y=band_y, fill="toself", fillcolor=_fill(color, 0.2),
                                 line=dict(color="rgba(0,0,0,0)"), hoverinfo="skip",
                                 name=f"{col} ±1 SD", legendgroup=f"{col} SD",
                                 visible=True if bands else "legendonly"), row=row, col=1)
    if same_y:
        fig.update_yaxes(matches="y")
    fig.update_layout(title=title, height=_height(rows, facets), legend=TOP_LEGEND)
    return fig


def anomaly_figure(data, flags, variables, facets, same_y, joint) -> go.Figure:
    """Each variable's line with its anomalies marked, in panels or one chart."""
    fig, rows = _grid(variables, facets)
    for i, col in enumerate(variables):
        row = i + 1 if facets else 1
        series = data[col].dropna()
        color = SERIES_COLORS[i % len(SERIES_COLORS)]
        fig.add_trace(go.Scatter(x=series.index, y=series, mode="lines", name=col, legendgroup=col,
                                 line=dict(color=color)), row=row, col=1)
        marked = series[flags[col].reindex(series.index, fill_value=False)]
        if not marked.empty:
            fig.add_trace(go.Scatter(x=marked.index, y=marked, mode="markers", name=f"{col} anomalies",
                                     legendgroup=col, marker=dict(color=ANOMALY_COLOR, size=8, symbol="circle-open",
                                                                  line=dict(width=2))), row=row, col=1)
    if same_y:
        fig.update_yaxes(matches="y")
    how = "joint" if joint else "per variable"
    title = f"Anomaly Detection - {variables[0]}" if len(variables) == 1 else f"Anomaly Detection ({how})"
    fig.update_layout(height=_height(rows, facets), title=title)
    return fig


TREND_DASHES = {"linear": "dash", "quadratic": "dot", "lowess": "solid"}
TREND_NAMES = {"linear": "linear", "quadratic": "quadratic", "lowess": "LOWESS"}


def trend_figure(smoothed, fits, facets, same_y, window, subtitle,
                 trends=("linear", "quadratic"), adjusted=()) -> go.Figure:
    """Observed values (smoothed if a rolling window is set) with the ``trends`` fitted:
    "linear" (dashed), "quadratic" (dotted) and/or "lowess" (solid, thicker). The
    variables in ``adjusted`` are shown with their seasonality removed, and say so."""
    names = list(fits)
    fig, rows = _grid(names, facets)
    for i, col in enumerate(names):
        row = i + 1 if facets else 1
        color = SERIES_COLORS[i % len(SERIES_COLORS)]
        fitted = fits[col]
        observed = smoothed[col].dropna() if window > 0 else fitted["observed"]
        notes = (["seasonality removed"] if col in adjusted else []) + (
            [f"rolling {window}"] if window > 0 else [])
        label = f"{col} ({', '.join(notes)})" if notes else col
        fig.add_trace(go.Scatter(x=observed.index, y=observed, mode="lines", name=label, legendgroup=col,
                                 line=dict(color=color), opacity=0.7), row=row, col=1)
        for kind in trends:
            fig.add_trace(go.Scatter(x=fitted.index, y=fitted[kind], mode="lines",
                                     name=f"{col} {TREND_NAMES[kind]} trend", legendgroup=col,
                                     line=dict(color=color, dash=TREND_DASHES[kind],
                                               width=3 if kind == "lowess" else 2)), row=row, col=1)
    if same_y:
        fig.update_yaxes(matches="y")
    title = f"Trend Analysis for {names[0]}" if len(names) == 1 else "Trend Analysis"
    fig.update_layout(height=_height(rows, facets), title=f"{title} ({subtitle})", legend=TOP_LEGEND)
    return fig


def components_figure(components: pd.DataFrame, title: str) -> go.Figure:
    """One panel per column of ``components`` (observed, trend, seasonal, residual...), sharing dates."""
    names = list(components.columns)
    fig = make_subplots(rows=len(names), cols=1, shared_xaxes=True, vertical_spacing=0.04,
                        subplot_titles=[n.capitalize() for n in names])
    for i, name in enumerate(names):
        values = components[name]
        mode = "markers" if name in ("resid", "residual") else "lines"
        fig.add_trace(go.Scatter(x=values.index, y=values, mode=mode, name=name.capitalize(), showlegend=False,
                                 marker=dict(size=4, color=SERIES_COLORS[0]), line=dict(color=SERIES_COLORS[0])),
                      row=i + 1, col=1)
        if mode == "markers":
            fig.add_hline(y=0, line=dict(color="gray", width=1), row=i + 1, col=1)
    fig.update_layout(title=title, height=180 * len(names) + 120)
    return fig


def correlogram_figure(acf: np.ndarray, acf_ci: np.ndarray, pacf: np.ndarray, pacf_ci: np.ndarray,
                       title: str) -> go.Figure:
    """ACF and PACF side by side: a stem per lag and the 95% band around zero, like statsmodels' plots."""
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Autocorrelation", "Partial Autocorrelation"))
    for col, (values, ci) in enumerate(((acf, acf_ci), (pacf, pacf_ci)), start=1):
        lags = np.arange(len(values))
        half = ci[:, 1] - values  # The band is centred on zero.
        fig.add_trace(go.Scatter(x=np.concatenate([lags, lags[::-1]]), y=np.concatenate([half, -half[::-1]]),
                                 fill="toself", fillcolor=_fill(SERIES_COLORS[0], 0.15), line=dict(width=0),
                                 hoverinfo="skip", showlegend=False), row=1, col=col)
        stems_x = np.repeat(lags, 3).astype(float)
        stems_y = np.column_stack([np.zeros_like(values), values, np.full_like(values, np.nan)]).ravel()
        stems_x[2::3] = np.nan
        fig.add_trace(go.Scatter(x=stems_x, y=stems_y, mode="lines", line=dict(color=SERIES_COLORS[0]),
                                 hoverinfo="skip", showlegend=False), row=1, col=col)
        fig.add_trace(go.Scatter(x=lags, y=values, mode="markers", marker=dict(color=SERIES_COLORS[0], size=7),
                                 name="ACF" if col == 1 else "PACF", showlegend=False), row=1, col=col)
        fig.update_xaxes(title_text="Lag", row=1, col=col)
    fig.update_yaxes(range=[-1.05, 1.05])
    fig.update_layout(title=title, height=400)
    return fig


def profile_box_figure(frame: pd.DataFrame, value: str, unit_label: str) -> go.Figure:
    return px.box(frame, x="profile", y=value, title=f"Boxplot by {unit_label}")


PROFILE_SPREADS = {"minmax": "avg min and avg max", "sd": "±1 SD", None: ""}
SPREAD_STYLES = {"lines": "dashed", "band": "band"}


def _spread_bounds(summary: pd.DataFrame, spread) -> tuple:
    if spread == "sd":
        return summary["value"] - summary["std"], summary["value"] + summary["std"]
    return summary["avg min"], summary["avg max"]


def _profile_traces(summary: pd.DataFrame, name: str, color: str, spread, legend: bool,
                    style: str = "lines") -> list:
    """A profile's line and its spread, ±1 SD ("sd") or the average min and max ("minmax"),
    as dashed lines (``style="lines"``) or a shaded band ("band"); None: no spread. The
    spread shares the line's legend entry: clicking a variable hides or shows it with its
    spread, and a double click leaves it alone, spread included."""
    traces = []
    group, label = name, f"{name} {PROFILE_SPREADS.get(spread, '')}"
    if spread is not None:
        lower, upper = _spread_bounds(summary, spread)
        if style == "band":
            xs = list(summary.index) + list(summary.index[::-1])
            traces.append(go.Scatter(x=xs, y=list(upper) + list(lower[::-1]), fill="toself",
                                     fillcolor=_fill(color, 0.2), line=dict(color="rgba(0,0,0,0)"),
                                     hoverinfo="skip", name=label, legendgroup=group, showlegend=False))
    traces.append(go.Scatter(x=summary.index, y=summary["value"], mode="lines+markers", name=name,
                             legendgroup=name, line=dict(color=color)))
    if spread is not None and style == "lines":
        for side, values in (("Lower", lower), ("Upper", upper)):
            traces.append(go.Scatter(x=summary.index, y=values, mode="lines", name=label, legendgroup=group,
                                     showlegend=False,
                                     line=dict(color=color, dash="dash", width=1.5),
                                     hovertemplate=f"{side}: %{{y:.4g}}<extra>{name}</extra>"))
    return traces


def _profile_title(agg_label: str, spread, style: str = "lines") -> str:
    return f"{agg_label}, {PROFILE_SPREADS[spread]} {SPREAD_STYLES[style]}" if spread else agg_label


def profile_line_figure(summary: pd.DataFrame, value: str, unit_label: str, agg_label: str,
                        spread="sd", style="lines") -> go.Figure:
    """One variable's profile: ``agg_label`` per period, with its ``spread``."""
    fig = go.Figure(_profile_traces(summary, agg_label, SERIES_COLORS[0], spread, True, style))
    fig.update_layout(title=f"Profile by {unit_label} ({_profile_title(agg_label, spread, style)})",
                      xaxis_title=unit_label, yaxis_title=value)
    return fig


def profiles_figure(frame: pd.DataFrame, summaries: dict, variables: Sequence[str], unit_label: str, kind: str,
                    agg_label: str, facets: bool, same_y: bool, spread="sd", style="lines") -> go.Figure:
    """Several variables' profiles: a panel each (``facets``) or one chart. Boxes come from
    ``frame`` (a ``profile`` column plus the variables); lines from ``summaries[variable]``
    (``value``, ``std``, ``avg min`` and ``avg max`` per profile), each with its ``spread`` in its colour."""
    fig, rows = _grid(variables, facets)
    for i, col in enumerate(variables):
        row = i + 1 if facets else 1
        color = SERIES_COLORS[i % len(SERIES_COLORS)]
        if kind == "box":
            fig.add_trace(go.Box(x=frame["profile"], y=frame[col], name=col, legendgroup=col,
                                 marker_color=color, boxpoints="outliers"), row=row, col=1)
            continue
        for trace in _profile_traces(summaries[col], col, color, spread, True, style):
            fig.add_trace(trace, row=row, col=1)
    if kind == "box" and not facets:
        fig.update_layout(boxmode="group")
    if same_y:
        fig.update_yaxes(matches="y")
    what = "Boxplot" if kind == "box" else f"Profile ({_profile_title(agg_label, spread, style)})"
    fig.update_layout(title=f"{what} by {unit_label}", height=_height(rows, facets), legend=TOP_LEGEND)
    fig.update_xaxes(title_text=unit_label, row=rows, col=1)
    return fig


def heatmap_profile_figure(matrix: pd.DataFrame, value: str, x_label: str, y_label: str, x_names: Sequence,
                           y_names: Sequence, title: str, colorscale: str = "Viridis") -> go.Figure:
    fig = px.imshow(matrix, labels=dict(x=x_label, y=y_label, color=value), x=list(x_names), y=list(y_names),
                    aspect="auto", color_continuous_scale=colorscale)
    fig.update_layout(
        title=title, xaxis_title=x_label, yaxis_title=y_label,
        coloraxis_colorbar=dict(title=value, thickness=20, len=0.8, x=1., y=0.5, yanchor="middle",
                                tickformat=".2f", ticks="outside"),
    )
    return fig


def heatmap_profiles_figure(matrices: dict, x_label: str, y_label: str, x_names: Sequence, title: str,
                            colorscale: str = "Viridis") -> go.Figure:
    """One heatmap row per variable (``matrices[variable]``, all with the same columns), each
    with its own colour scale and colour bar beside it, since the variables' units differ."""
    names = list(matrices)
    fig, rows = _grid(names, True)
    fig.update_layout(height=max(260, 30 * max(len(m) for m in matrices.values())) * rows + 120)
    for i, (col, matrix) in enumerate(matrices.items(), start=1):
        axis = "coloraxis" if i == 1 else f"coloraxis{i}"
        fig.add_trace(go.Heatmap(z=matrix.to_numpy(), x=list(x_names), y=[str(y) for y in matrix.index],
                                 coloraxis=axis, name=col,
                                 hovertemplate=f"{x_label}: %{{x}}<br>{y_label}: %{{y}}<br>{col}: %{{z:.2f}}"
                                               "<extra></extra>"), row=i, col=1)
        domain = fig.layout["yaxis" if i == 1 else f"yaxis{i}"].domain
        fig.update_layout({axis: dict(colorscale=colorscale, colorbar=dict(
            title=col, thickness=15, len=(domain[1] - domain[0]) * 0.95, y=sum(domain) / 2, yanchor="middle",
            x=1.0, tickformat=".2f"))})
        fig.update_yaxes(title_text=y_label, type="category", row=i, col=1)
    fig.update_xaxes(type="category")
    fig.update_xaxes(title_text=x_label, row=rows, col=1)
    fig.update_layout(title=title)
    return fig


def changepoint_figure(data: pd.DataFrame, prediction: pd.DataFrame, changepoints, title: str) -> go.Figure:
    """One series with Prophet's fit and trend, and its changepoints as red dotted lines."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=data["ds"], y=data["y"], name="Observed", mode="lines",
                             line=dict(color=OBSERVED_COLOR, width=2)))
    fig.add_trace(go.Scatter(x=prediction["ds"], y=prediction["yhat"], name="Forecast", mode="lines",
                             line=dict(color=FORECAST_COLOR)))
    fig.add_trace(go.Scatter(x=prediction["ds"], y=prediction["trend"], name="Trend", mode="lines",
                             line=dict(color=TREND_COLOR, dash="dash", width=3)))
    for cp in changepoints:
        fig.add_vline(x=pd.to_datetime(cp), line=dict(color="red", dash="dot", width=2))
    fig.update_layout(title=title, xaxis_title="Date", height=650)
    return fig


def prophet_components_figure(prediction: pd.DataFrame, title: str) -> go.Figure:
    """Prophet's trend and its yearly, weekly and daily seasonalities (those fitted), one panel each."""
    names = [name for name in ("trend", "yearly", "weekly", "daily") if name in prediction]
    fig = make_subplots(rows=len(names), cols=1, subplot_titles=[name.capitalize() for name in names])
    for row, name in enumerate(names, start=1):
        fig.add_trace(go.Scatter(x=prediction["ds"], y=prediction[name], mode="lines"), row=row, col=1)
    fig.update_layout(height=max(400, 200 * len(names)), title_text=title)
    return fig


def hourly_calendar_figure(values: pd.Series, colorscale, title: str, cols: int = 4) -> go.Figure:
    """Hour of day by day of month, a panel per month and a row per ``cols`` months, for any
    number of years (plotly-calheatmap's hourly calendar stops at 17 rows)."""
    months = list(values.groupby([values.index.year, values.index.month]))
    names = [f"{calendar.month_abbr[month]} {year}" for (year, month), _ in months]
    rows = -(-len(names) // cols)
    height = 150 * rows + 120
    fig = make_subplots(rows=rows, cols=cols, subplot_titles=names, horizontal_spacing=0.04,
                        vertical_spacing=40 / height)
    for i, ((year, month), part) in enumerate(months):
        days = calendar.monthrange(year, month)[1]
        cells = part.groupby([part.index.hour, part.index.day]).mean().unstack()
        cells = cells.reindex(index=range(24), columns=range(1, days + 1))
        place = dict(row=i // cols + 1, col=i % cols + 1)
        fig.add_trace(go.Heatmap(x=list(cells.columns), y=list(cells.index), z=cells.to_numpy(), coloraxis="coloraxis",
                                 xgap=1, ygap=1, hovertemplate="Day %{x}, Hour %{y}:00<br>%{z}<extra></extra>"), **place)
        fig.update_xaxes(tickvals=[1, 10, 20, days], **place)
        fig.update_yaxes(autorange="reversed", tickvals=[0, 6, 12, 18], ticktext=["0:00", "6:00", "12:00", "18:00"],
                         showticklabels=i % cols == 0, **place)
    # One colour scale for every month, so they can be compared.
    fig.update_layout(title=title, height=height, coloraxis=dict(colorscale=colorscale))
    return fig
