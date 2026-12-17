"""PDF export of Plotly and matplotlib figures."""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import pytest
from plotly.subplots import make_subplots

from edalens.utils.export import ExportError, figure_pdf, scaled_figure


def test_matplotlib_figures_export_without_kaleido(monkeypatch):
    monkeypatch.setitem(sys.modules, "kaleido", None)
    fig, ax = plt.subplots()
    ax.plot([1, 3, 2])
    assert figure_pdf(fig).startswith(b"%PDF")
    plt.close(fig)


def test_missing_kaleido_explains_how_to_get_pdf_export(monkeypatch):
    monkeypatch.setitem(
        sys.modules, "kaleido", None
    )  # import kaleido raises ImportError
    with pytest.raises(ExportError, match=r"pip install -U 'edalens\[pdf\]'"):
        figure_pdf(go.Figure(go.Scatter(y=[1, 2])))


def test_plotly_figures_export_with_kaleido(monkeypatch):
    calls = []

    class FakeKaleido:
        @staticmethod
        def calc_fig_sync(fig, opts):
            calls.append(opts)
            return b"%PDF-fake"

    monkeypatch.setitem(sys.modules, "kaleido", FakeKaleido)
    assert figure_pdf(go.Figure()) == b"%PDF-fake"
    assert calls == [{"format": "pdf"}]


def test_render_failures_become_export_errors(monkeypatch):
    class BrokenKaleido:
        @staticmethod
        def calc_fig_sync(fig, opts):
            raise RuntimeError("Chrome not found")

    monkeypatch.setitem(sys.modules, "kaleido", BrokenKaleido)
    with pytest.raises(ExportError, match="Chrome not found"):
        figure_pdf(go.Figure())


def test_contexts_scale_text_lines_and_markers_like_seaborn():
    fig = go.Figure(go.Scatter(y=[1, 2], marker=dict(size=8)))
    fig.update_layout(xaxis=dict(tickfont=dict(size=10)))
    poster = scaled_figure(fig, "poster")
    assert poster.layout.font.size == 24  # Plotly's 12 px default, doubled.
    assert poster.layout.xaxis.tickfont.size == 20
    assert poster.data[0].line.width == 4 and poster.data[0].marker.size == 16
    assert scaled_figure(fig, "paper").layout.font.size == pytest.approx(9.6)
    assert fig.layout.font.size is None  # The original is untouched.


def test_larger_contexts_widen_the_gaps_between_subplots():
    fig = make_subplots(rows=2, cols=1, subplot_titles=["a", "b"], vertical_spacing=0.1)
    gap = lambda f: f.layout.yaxis.domain[0] - f.layout.yaxis2.domain[1]  # noqa: E731
    talk = scaled_figure(fig, "talk")
    assert gap(talk) == pytest.approx(1.5 * gap(fig))
    # Facet titles stay on top of their panels.
    tops = sorted(a.y for a in talk.layout.annotations)
    assert tops == pytest.approx(
        sorted([talk.layout.yaxis.domain[1], talk.layout.yaxis2.domain[1]])
    )
    assert gap(scaled_figure(fig, "notebook")) == pytest.approx(gap(fig))


def test_unknown_context_is_rejected():
    with pytest.raises(ValueError, match="poster"):
        figure_pdf(go.Figure(), "huge")


def test_matplotlib_context_is_restored_after_export():
    fig, ax = plt.subplots()
    (line,) = ax.plot([1, 2])
    title = ax.set_title("t")
    before = (title.get_fontsize(), line.get_linewidth())
    assert figure_pdf(fig, "poster").startswith(b"%PDF")
    assert (title.get_fontsize(), line.get_linewidth()) == before
    plt.close(fig)


def test_widened_gaps_keep_every_domain_inside_the_figure():
    """A pairplot's grid can round to a domain edge of 1.0000000000000002."""
    import pandas as pd

    from edalens import viz

    data = pd.DataFrame(
        {
            "a": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "b": [2.0, 1.0, 4.0, 3.0, 6.0, 5.0],
            "c": [5.0, 3.0, 1.0, 2.0, 4.0, 6.0],
            "d": [1.5, 2.5, 3.5, 2.0, 1.0, 4.0],
            "g": list("xyxyxy"),
        }
    )
    fig = viz.pairplot(data, color="g").figure()
    for context in ("paper", "notebook", "talk", "poster"):
        layout = scaled_figure(fig, context).layout
        for axis in [
            k for k in layout.to_plotly_json() if k.startswith(("xaxis", "yaxis"))
        ]:
            low, high = layout[axis].domain
            assert 0 <= low <= high <= 1


def a_crowded_top() -> go.Figure:
    """A title, a note line and a six-entry legend above two panels, as Trend Analysis makes."""
    fig = make_subplots(rows=2, cols=1, subplot_titles=("a", "b"))
    for row, name in ((1, "a"), (2, "b")):
        for kind in ("", " linear trend", " quadratic trend"):
            fig.add_trace(
                go.Scatter(x=[1, 2], y=[1, 2], name=name + kind, legendgroup=name),
                row=row,
                col=1,
            )
    fig.update_layout(
        title="Trend Analysis<br><sup>A note under the title.</sup>",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


@pytest.mark.parametrize("context", ["paper", "notebook", "talk", "poster"])
def test_the_title_and_legend_have_room_above_the_plot(context):
    layout = scaled_figure(a_crowded_top(), context).layout
    scale = {"paper": 0.8, "notebook": 1.0, "talk": 1.5, "poster": 2.0}[context]
    # The title hangs from the top of the page, not into the plot.
    assert layout.title.yref == "container" and layout.title.yanchor == "top"
    title_px = 2 * 17 * scale * 1.3  # Two lines of a 17 px title, scaled.
    legend_px = 12 * scale * 1.6  # At least a row of legend.
    assert layout.margin.t >= title_px + legend_px
    # The legend stays above the plot, lifted over the panel titles.
    assert layout.legend.orientation == "h" and layout.legend.y > 1.02


def test_a_figure_without_a_title_or_top_legend_is_left_alone():
    fig = go.Figure(go.Scatter(x=[1, 2], y=[1, 2]))
    layout = scaled_figure(fig).layout
    assert layout.title.text is None and layout.legend.orientation is None
