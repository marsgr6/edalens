"""Charts read well when exported: colours, spans, labels and room for the legend."""

import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

import edalens as eda
from edalens.utils.export import _legend_rows, scaled_figure, with_real_colors
from edalens.utils.report import Report


@pytest.fixture
def groups():
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "sex": ["F"] * 40 + ["M"] * 40,
            "species": ["a", "b"] * 40,
            "length": np.r_[rng.uniform(40, 50, 40), rng.uniform(45, 60, 40)],
        }
    )


@pytest.fixture
def streamlit_template():
    """The template a figure gets inside the app."""
    pytest.importorskip(
        "streamlit.elements.lib.streamlit_plotly_theme"
    ).configure_streamlit_plotly_theme()
    import plotly.io as pio

    before, pio.templates.default = pio.templates.default, "streamlit"
    yield
    pio.templates.default = before


@pytest.mark.parametrize("facet", [None, "sex"])
def test_each_violin_ends_at_its_own_data(groups, facet):
    # A span set by hand is the whole trace's: the violin of "F" went up to the maximum of "M".
    fig = eda.viz.boxes(
        groups, x="sex", y="length", color="species", facet_col=facet, kind="violin"
    ).figure()
    violins = [t for t in fig.data if t.type == "violin"]
    assert violins and all(t.spanmode == "hard" and t.span is None for t in violins)


@pytest.mark.parametrize("kind", ["box", "violin"])
def test_boxes_name_their_axes(groups, kind):
    upright = eda.viz.boxes(groups, x="sex", y="length", kind=kind).figure().layout
    assert (upright.xaxis.title.text, upright.yaxis.title.text) == ("sex", "length")
    alone = eda.viz.boxes(groups, y="length", kind=kind).figure().layout
    assert "length" in (alone.xaxis.title.text, alone.yaxis.title.text)


def test_an_exported_chart_has_the_colors_of_the_screen(streamlit_template):
    fig = go.Figure([go.Scatter(x=[1, 2], y=[1, 2]), go.Scatter(x=[1, 2], y=[2, 1])])
    assert fig.layout.template.layout.colorway[0] == "#000001"
    assert scaled_figure(fig).layout.template.layout.colorway[:2] == (
        "#0068c9",
        "#83c9ff",
    )
    assert not re.search(
        r"#0000\d\d", with_real_colors(fig).to_json()
    )  # In no role left out.
    report = Report("r")
    report.add(fig, title="Lines")
    page = report.to_html(embed_plotly=False)
    assert "#0068c9" in page and "#000001" not in page


def test_a_chart_without_placeholders_is_left_alone():
    fig = go.Figure(
        go.Scatter(x=[1], y=[1], line_color="#000000"), layout_template="plotly_white"
    )
    assert with_real_colors(fig) is fig


def test_changepoints_tell_observed_from_forecast():
    dates = pd.date_range("2020-01-05", periods=60, freq="W")
    from edalens.utils.ts_figures import changepoint_figure

    data = pd.DataFrame({"ds": dates, "y": np.arange(60.0)})
    fit = pd.DataFrame({"ds": dates, "yhat": np.arange(60.0), "trend": np.arange(60.0)})
    lines = {
        t.name: (t.line.color, t.line.dash)
        for t in changepoint_figure(data, fit, [], "t").data
    }
    assert len({color for color, _ in lines.values()}) == 3 and None not in {
        c for c, _ in lines.values()
    }


def test_a_legend_group_takes_a_row_per_name():
    # Plotly stacks the names of a group: four rows here, where four separate names take one.
    layout = dict(width=1000, margin={})
    assert _legend_rows(layout, [["a", "b", "c", "d"]], 12) == 4
    assert _legend_rows(layout, [["a"], ["b"], ["c"], ["d"]], 12) == 1
    dates = pd.date_range("2020-01-05", periods=80, freq="W")
    series = eda.ts.prepare(
        pd.DataFrame({"d": dates, "v": np.arange(80.0)}),
        date="d",
        variables=["v"],
        freq="weekly",
    )
    fig = eda.ts.trend(series, trends=("linear", "quadratic", "lowess")).figure()
    title_px, legend_px = 17 * 1.3, 4 * 12 * 1.6
    assert scaled_figure(fig).layout.margin.t >= title_px + legend_px


def test_the_heatmap_keeps_its_axis_title_clear_of_the_labels():
    data = pd.DataFrame(
        np.random.default_rng(0).normal(size=(70, 3)), columns=list("abc")
    )
    from edalens.utils.plot_utils import numeric_heatmap_figure

    assert numeric_heatmap_figure(
        data, list("abc"), variables_on="y"
    ).layout.xaxis.automargin


@pytest.mark.parametrize("context", ["notebook", "talk", "poster"])
def test_a_legend_under_the_plot_clears_the_axis_title(context):
    from edalens.utils.export import CONTEXTS

    names = [
        "Observed",
        "Fitted",
        "95% interval",
        "Forecast",
        "Anomaly (Isolation Forest)",
    ]
    fig = go.Figure([go.Scatter(x=[1, 2], y=[1, 2], name=name) for name in names])
    fig.update_layout(
        xaxis_title="Date", legend=dict(orientation="h", yanchor="top", y=-0.22)
    )
    layout = scaled_figure(fig, context).layout
    font = 12 * CONTEXTS[context]
    plot_px = layout.height - (layout.margin.t or 100) - layout.margin.b
    below_px = -layout.legend.y * plot_px
    assert below_px >= 4.5 * font  # Under the tick labels and the title.
    rows = 1 if context == "notebook" else 2
    assert layout.margin.b > below_px + rows * 1.5 * font - 1e-6 and plot_px > 150


def test_a_long_title_is_made_smaller_not_cut_off():
    long = "Heatmap of 4 numeric variables x 333 observations (Z-score per variable)"
    fig = go.Figure(layout=dict(title=long, width=800, xaxis_nticks=30))
    layout = scaled_figure(fig, "talk").layout
    assert layout.title.font.size * 0.56 * len(long) <= 800
    assert layout.xaxis.nticks == 20  # Larger labels, fewer of them.
    short = scaled_figure(
        go.Figure(layout=dict(title="Short", width=800)), "talk"
    ).layout
    assert short.title.font.size is None  # Plotly's own size, from the scaled font.
