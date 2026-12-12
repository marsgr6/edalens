"""Figures for the Time Series tools (``edalens.ts``), all Plotly and Streamlit-free."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from edalens.utils.forecasting import _fill

ANOMALY_COLOR = "#d62728"
SERIES_COLORS = px.colors.qualitative.Plotly
TOP_LEGEND = dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)


def _grid(names: Sequence[str], facets: bool):
    rows = len(names) if facets else 1
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                        subplot_titles=list(names) if facets and rows > 1 else None)
    return fig, rows


def _height(rows: int, facets: bool) -> int:
    return 280 * rows + 120 if facets else 500


def series_figure(smoothed, variables, unsmoothed, window, title, facets=False, same_y=False, bands=True,
                  colors=None) -> go.Figure:
    """The plotted series (summarized, smoothed if a window is set), each with a ±1 SD band of
    its unsmoothed values' rolling spread. ``bands`` shows them all or leaves them in the legend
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
        spread = unsmoothed[col].rolling(window if window > 0 else 7, min_periods=2).std()
        band_x = np.concatenate([series.index, series.index[::-1]])
        band_y = np.concatenate([(series + spread).to_numpy(), (series - spread).to_numpy()[::-1]])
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


def trend_figure(smoothed, fits, facets, same_y, window, subtitle) -> go.Figure:
    """Observed values (smoothed if a rolling window is set) with linear and quadratic trends."""
    names = list(fits)
    fig, rows = _grid(names, facets)
    for i, col in enumerate(names):
        row = i + 1 if facets else 1
        color = SERIES_COLORS[i % len(SERIES_COLORS)]
        fitted = fits[col]
        observed = smoothed[col].dropna() if window > 0 else fitted["observed"]
        label = f"{col} (rolling {window})" if window > 0 else col
        fig.add_trace(go.Scatter(x=observed.index, y=observed, mode="lines", name=label, legendgroup=col,
                                 line=dict(color=color), opacity=0.7), row=row, col=1)
        fig.add_trace(go.Scatter(x=fitted.index, y=fitted["linear"], mode="lines", name=f"{col} linear trend",
                                 legendgroup=col, line=dict(color=color, dash="dash", width=2)), row=row, col=1)
        fig.add_trace(go.Scatter(x=fitted.index, y=fitted["quadratic"], mode="lines", name=f"{col} quadratic trend",
                                 legendgroup=col, line=dict(color=color, dash="dot", width=2)), row=row, col=1)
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


def profile_line_figure(summary: pd.DataFrame, value: str, unit_label: str, agg_label: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=summary.index, y=summary["value"], mode="lines+markers", name=agg_label))
    fig.add_trace(go.Scatter(x=summary.index, y=summary["value"] + summary["std"], mode="lines", name="Upper",
                             line=dict(dash="dot")))
    fig.add_trace(go.Scatter(x=summary.index, y=summary["value"] - summary["std"], mode="lines", name="Lower",
                             line=dict(dash="dot")))
    fig.update_layout(title=f"Profile by {unit_label} ({agg_label})", xaxis_title=unit_label, yaxis_title=value)
    return fig


def profiles_figure(frame: pd.DataFrame, summaries: dict, variables: Sequence[str], unit_label: str, kind: str,
                    agg_label: str, facets: bool, same_y: bool) -> go.Figure:
    """Several variables' profiles: a panel each (``facets``) or one chart. Boxes come from
    ``frame`` (a ``profile`` column plus the variables); lines from ``summaries[variable]``
    (``value`` and ``std`` per profile), with dotted ±1 SD lines in the same colour."""
    fig, rows = _grid(variables, facets)
    for i, col in enumerate(variables):
        row = i + 1 if facets else 1
        color = SERIES_COLORS[i % len(SERIES_COLORS)]
        if kind == "box":
            fig.add_trace(go.Box(x=frame["profile"], y=frame[col], name=col, legendgroup=col,
                                 marker_color=color, boxpoints="outliers"), row=row, col=1)
            continue
        summary = summaries[col]
        fig.add_trace(go.Scatter(x=summary.index, y=summary["value"], mode="lines+markers", name=col,
                                 legendgroup=col, line=dict(color=color)), row=row, col=1)
        for sign, side in ((1, "+1 SD"), (-1, "−1 SD")):
            fig.add_trace(go.Scatter(x=summary.index, y=summary["value"] + sign * summary["std"], mode="lines",
                                     name=f"{col} {side}", legendgroup=col, showlegend=False,
                                     line=dict(color=color, dash="dot", width=1)), row=row, col=1)
    if kind == "box" and not facets:
        fig.update_layout(boxmode="group")
    if same_y:
        fig.update_yaxes(matches="y")
    what = "Boxplot" if kind == "box" else f"Profile ({agg_label}, ±1 SD dotted)"
    fig.update_layout(title=f"{what} by {unit_label}", height=_height(rows, facets), legend=TOP_LEGEND)
    fig.update_xaxes(title_text=unit_label, row=rows, col=1)
    return fig


def heatmap_profile_figure(matrix: pd.DataFrame, value: str, x_label: str, y_label: str, x_names: Sequence,
                           y_names: Sequence, title: str) -> go.Figure:
    fig = px.imshow(matrix, labels=dict(x=x_label, y=y_label, color=value), x=list(x_names), y=list(y_names),
                    aspect="auto", color_continuous_scale="Viridis")
    fig.update_layout(
        title=title, xaxis_title=x_label, yaxis_title=y_label,
        coloraxis_colorbar=dict(title=value, thickness=20, len=0.8, x=1., y=0.5, yanchor="middle",
                                tickformat=".2f", ticks="outside"),
    )
    return fig


def changepoint_figure(data: pd.DataFrame, prediction: pd.DataFrame, changepoints, title: str) -> go.Figure:
    """One series with Prophet's fit and trend, and its changepoints as red dotted lines."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=data["ds"], y=data["y"], name="Observed", mode="lines", line=dict(width=2)))
    fig.add_trace(go.Scatter(x=prediction["ds"], y=prediction["yhat"], name="Forecast"))
    fig.add_trace(go.Scatter(x=prediction["ds"], y=prediction["trend"], name="Trend", line=dict(dash="dash")))
    for cp in changepoints:
        fig.add_vline(x=pd.to_datetime(cp), line=dict(color="red", dash="dot", width=2))
    fig.update_layout(title=title, xaxis_title="Date", height=650)
    return fig


def prophet_components_figure(prediction: pd.DataFrame, title: str) -> go.Figure:
    """Prophet's trend and its yearly, weekly and daily seasonalities, one panel each."""
    fig = make_subplots(rows=4, cols=1, subplot_titles=("Trend", "Yearly", "Weekly", "Daily"))
    for row, name in enumerate(("trend", "yearly", "weekly", "daily"), start=1):
        if name in prediction:
            fig.add_trace(go.Scatter(x=prediction["ds"], y=prediction[name], mode="lines"), row=row, col=1)
    fig.update_layout(height=800, title_text=title)
    return fig

