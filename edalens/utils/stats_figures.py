"""Figures for the Statistics tools (``edalens.stats``), all Plotly and Streamlit-free."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from edalens.utils import stats


def groups_figure(frame: pd.DataFrame, value: str, group: str, result: stats.TestResult) -> go.Figure:
    """Boxes of ``value`` per group, titled with the test and its p-value."""
    fig = px.box(frame, x=group, y=value, color=group, points="outliers",
                 title=f"{value} by {group}: {result.test}, {stats.format_p(result.p_value)}",
                 color_discrete_sequence=px.colors.qualitative.Set2)
    fig.update_layout(showlegend=False)
    return fig


def pairwise_figure(table: pd.DataFrame, value: str, method: str, confidence: float) -> go.Figure:
    """Forest plot of the pairwise differences with their simultaneous intervals and a zero line."""
    rows = table.iloc[::-1]  # First comparison on top.
    colors = np.where(rows["Significant"], "#d95f02", "#1f5f8b")
    fig = go.Figure(go.Scatter(
        x=rows["Difference"], y=rows["Comparison"], mode="markers", marker=dict(size=10, color=colors),
        error_x=dict(type="data", symmetric=False, array=rows["Upper"] - rows["Difference"],
                     arrayminus=rows["Difference"] - rows["Lower"], color="#555", thickness=1.5, width=8),
        customdata=np.stack([rows["Lower"], rows["Upper"], rows["p-value (adj.)"]], axis=1),
        hovertemplate="%{y}<br>Difference %{x:.4g}<br>CI [%{customdata[0]:.4g}, %{customdata[1]:.4g}]"
                      "<br>adjusted p = %{customdata[2]:.3g}<extra></extra>",
    ))
    fig.add_vline(x=0, line=dict(color="#2ca02c", dash="dash"))
    what = "medians (Hodges-Lehmann shift)" if method == stats.RANK_PAIRS else "means"
    name = method.split(" (")[0].split(",")[0]
    fig.update_layout(title=dict(text=f"{name} simultaneous {confidence:.0%} CIs<br><sub>Differences of {what} "
                                      f"for {value}</sub>"),
                      height=max(260, 70 * len(rows) + 140), xaxis_title="Difference", showlegend=False)
    return fig


def qq_grid_figure(samples: dict, value: str) -> go.Figure:
    """A normal QQ plot per group: points on the dashed line look normal."""
    cols = min(4, len(samples))
    rows = int(np.ceil(len(samples) / cols))
    fig = make_subplots(rows=rows, cols=cols, subplot_titles=[str(s) for s in samples], horizontal_spacing=0.06,
                        vertical_spacing=0.12)
    for i, values in enumerate(samples.values()):
        theoretical, ordered, slope, intercept = stats.qq_points(values)
        row, col = i // cols + 1, i % cols + 1
        fig.add_trace(go.Scatter(x=theoretical, y=ordered, mode="markers", marker=dict(size=5, color="#1f5f8b"),
                                 showlegend=False), row=row, col=col)
        ends = np.array([theoretical.min(), theoretical.max()])
        fig.add_trace(go.Scatter(x=ends, y=slope * ends + intercept, mode="lines",
                                 line=dict(color="#d95f02", dash="dash"), showlegend=False), row=row, col=col)
    fig.update_layout(title=f"Normal QQ plots of {value} (points on the line: normal)", height=280 * rows + 80)
    return fig


def residuals_figure(residuals: pd.DataFrame, a: str, b: str) -> go.Figure:
    """Adjusted residuals of a contingency table: where two columns depart from independence."""
    fig = go.Figure(go.Heatmap(
        z=residuals.to_numpy(), x=[str(c) for c in residuals.columns], y=[str(r) for r in residuals.index],
        colorscale="RdBu_r", zmid=0, text=np.round(residuals.to_numpy(), 2), texttemplate="%{text}",
        colorbar=dict(title="Adj. residual"),
    ))
    fig.update_layout(title=f"Adjusted residuals: where {a} and {b} depart from independence",
                      xaxis_title=b, yaxis_title=a, height=max(320, 45 * len(residuals) + 160))
    return fig


def correlation_figure(r: pd.DataFrame, method: str) -> go.Figure:
    return px.imshow(r, text_auto=".2f", zmin=-1, zmax=1, color_continuous_scale="RdBu_r", aspect="auto",
                     title=f"{method.capitalize()} correlation")


def cramers_v_figure(matrix: pd.DataFrame) -> go.Figure:
    return px.imshow(matrix, text_auto=".2f", zmin=0, zmax=1, color_continuous_scale="Blues", aspect="auto",
                     title="Cramér's V")
