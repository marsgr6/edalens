"""Principal component analysis of numeric columns (numpy SVD), with Plotly scree and biplots.

``pca`` standardizes (or only centres) the columns, drops rows with missing values
and returns scores, loadings and explained variance. Each component's sign is
fixed so its largest loading is positive, so results do not flip between runs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

PALETTE = ("#66c2a5", "#fc8d62", "#8da0cb", "#e78ac3", "#a6d854", "#ffd92f", "#e5c494", "#b3b3b3")


@dataclass
class PCAResult:
    columns: list
    scores: pd.DataFrame  # Rows used x PCs, indexed like the input rows.
    loadings: pd.DataFrame  # Variables x PCs: the unit eigenvectors.
    eigenvalues: np.ndarray
    explained: np.ndarray  # Share of the total variance per PC.
    standardized: bool
    spread: pd.Series  # Each variable's SD in the analysed (standardized or centred) data.

    @property
    def cumulative(self) -> np.ndarray:
        return np.cumsum(self.explained)

    def correlations(self) -> pd.DataFrame:
        """Correlation of each variable with each PC: the loadings scaled by sqrt(eigenvalue),
        over the variable's SD. Their squares add up to 1 across PCs."""
        return self.scaled_loadings().div(self.spread, axis=0)

    def scaled_loadings(self) -> pd.DataFrame:
        """The loadings scaled by sqrt(eigenvalue), in the variables' units (the biplot's arrows)."""
        return self.loadings * np.sqrt(self.eigenvalues)

    def variance_table(self) -> pd.DataFrame:
        return pd.DataFrame({
            "PC": self.scores.columns,
            "Eigenvalue": self.eigenvalues,
            "Variance %": 100 * self.explained,
            "Cumulative %": 100 * self.cumulative,
        })


def pca(frame: pd.DataFrame, columns: Sequence[str], standardize: bool = True) -> PCAResult:
    """PCA of ``columns`` on the rows with no missing value among them."""
    columns = list(columns)
    if len(columns) < 2:
        raise ValueError("PCA needs at least two numeric columns.")
    data = frame[columns].apply(pd.to_numeric, errors="coerce").dropna()
    if len(data) < 3:
        raise ValueError("PCA needs at least three rows with a value in every chosen column.")
    spread = data.std(ddof=1)
    constant = list(spread[spread == 0].index)
    if constant:
        raise ValueError(f"Constant columns carry no variance; leave out {', '.join(map(str, constant))}.")
    values = data.to_numpy(float)
    centred = values - values.mean(axis=0)
    if standardize:
        centred = centred / values.std(axis=0, ddof=1)
    _, singular, vt = np.linalg.svd(centred, full_matrices=False)
    signs = np.sign(vt[np.arange(len(vt)), np.argmax(np.abs(vt), axis=1)])
    vt = vt * signs[:, None]
    eigenvalues = singular**2 / (len(data) - 1)
    names = [f"PC{i + 1}" for i in range(len(eigenvalues))]
    return PCAResult(
        columns=columns,
        scores=pd.DataFrame(centred @ vt.T, index=data.index, columns=names),
        loadings=pd.DataFrame(vt.T, index=columns, columns=names),
        eigenvalues=eigenvalues,
        explained=eigenvalues / eigenvalues.sum(),
        standardized=standardize,
        spread=pd.Series(1.0, index=columns) if standardize else spread,
    )


def scree_figure(result: PCAResult) -> go.Figure:
    """Bars of each PC's share of the variance, the cumulative line, and the eigenvalue-1 (Kaiser) line."""
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    pcs = list(result.scores.columns)
    fig.add_trace(go.Bar(x=pcs, y=100 * result.explained, name="Variance %", marker_color=PALETTE[2],
                         text=[f"{v:.1f}%" for v in 100 * result.explained], textposition="outside"))
    fig.add_trace(go.Scatter(x=pcs, y=100 * result.cumulative, name="Cumulative %", mode="lines+markers",
                             line=dict(color=PALETTE[1])))
    fig.add_trace(go.Scatter(x=pcs, y=result.eigenvalues, name="Eigenvalue", mode="lines+markers",
                             line=dict(color="#555", dash="dot")), secondary_y=True)
    if result.standardized:
        fig.add_hline(y=1, line=dict(color="#999", dash="dash"), secondary_y=True,
                      annotation_text="Eigenvalue 1 (Kaiser)", annotation_position="top right")
    fig.update_layout(title="Scree plot", height=420, legend=dict(orientation="h", y=-0.2))
    fig.update_yaxes(title_text="% of variance", range=[0, 105], secondary_y=False)
    fig.update_yaxes(title_text="Eigenvalue", secondary_y=True, rangemode="tozero")
    return fig


def biplot_figure(
    result: PCAResult,
    x: str = "PC1",
    y: str = "PC2",
    color: Optional[pd.Series] = None,
    show_points: bool = True,
    show_arrows: bool = True,
) -> go.Figure:
    """Scores of two PCs (optionally colored by a category) with variable loading arrows.

    Arrows are the loadings scaled to the spread of the scores, so their direction
    and relative length show how each variable drives the two components.
    """
    fig = go.Figure()
    scores = result.scores
    if show_points:
        if color is not None:
            labels = color.reindex(scores.index)
            for i, level in enumerate(pd.unique(labels.dropna())):
                mask = labels == level
                fig.add_trace(go.Scatter(x=scores.loc[mask, x], y=scores.loc[mask, y], mode="markers", name=str(level),
                                         marker=dict(size=6, opacity=0.7, color=PALETTE[i % len(PALETTE)])))
        else:
            fig.add_trace(go.Scatter(x=scores[x], y=scores[y], mode="markers", name="Rows",
                                     marker=dict(size=6, opacity=0.6, color=PALETTE[2])))
    if show_arrows:
        scaled = result.scaled_loadings()
        reach = float(np.nanmax(np.abs(scores[[x, y]].to_numpy()))) if show_points else 1.0
        arrows = scaled[[x, y]] / max(float(np.sqrt((scaled[[x, y]] ** 2).sum(axis=1)).max()), 1e-12) * 0.9 * reach
        for variable, (ax, ay) in arrows.iterrows():
            fig.add_annotation(x=ax, y=ay, ax=0, ay=0, xref="x", yref="y", axref="x", ayref="y", showarrow=True,
                               arrowhead=2, arrowsize=1, arrowwidth=1.5, arrowcolor="#444")
            fig.add_annotation(x=ax * 1.08, y=ay * 1.08, text=str(variable), showarrow=False,
                               font=dict(size=12, color="#222"))
    ix, iy = list(result.scores.columns).index(x), list(result.scores.columns).index(y)
    fig.update_layout(
        title=f"Biplot: {x} vs {y}", height=600,
        xaxis_title=f"{x} ({100 * result.explained[ix]:.1f}%)", yaxis_title=f"{y} ({100 * result.explained[iy]:.1f}%)",
    )
    fig.add_hline(y=0, line=dict(color="#ccc", width=1))
    fig.add_vline(x=0, line=dict(color="#ccc", width=1))
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    return fig


def loadings_figure(result: PCAResult, n_components: int = 4) -> go.Figure:
    """Heatmap of each variable's correlation with the first PCs."""
    corr = result.correlations().iloc[:, :n_components]
    fig = go.Figure(go.Heatmap(z=corr.to_numpy(), x=list(corr.columns), y=list(corr.index), zmin=-1, zmax=1,
                               colorscale="RdBu_r", text=np.round(corr.to_numpy(), 2), texttemplate="%{text}"))
    fig.update_layout(title="Variable–component correlations", height=max(300, 40 * len(corr) + 120))
    fig.update_yaxes(autorange="reversed")  # Variables top to bottom in their column order.
    return fig
