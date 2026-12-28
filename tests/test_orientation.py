"""Bars, boxes and violins: what X and Y hold decides the direction, and None is the key."""

import numpy as np
import pandas as pd
import pytest

import edalens as eda
from edalens import EDALensError
from test_visualization_plots import viz_app


@pytest.fixture
def data():
    rng = np.random.default_rng(3)
    n = 120
    return pd.DataFrame(
        {
            "day": rng.choice(["Thu", "Fri", "Sat", "Sun"], n),
            "sex": rng.choice(["F", "M"], n),
            "tip": rng.gamma(2, 1.5, n).round(2),
            "bill": rng.gamma(4, 5, n).round(2),
            "when": pd.date_range("2024-01-01", periods=n, freq="D"),
        }
    )


def chart(result):
    return result.figures["chart"]


def drawn(fig, category, value):
    """{(trace, category): value} of a bar chart, with the axes named by the caller."""
    return {
        (t.name, str(c)): round(float(v), 9)
        for t in fig.data
        for c, v in zip(getattr(t, category), getattr(t, value))
    }


# -- Bars ----------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "options",
    [
        dict(),
        dict(color="sex"),
        dict(color="sex", stacked=True),
        dict(color="sex", scale="within_x"),
        dict(scale="total"),
        dict(facet_col="sex"),
        dict(facet_row="sex", color="sex"),
    ],
)
@pytest.mark.parametrize("value", [None, "tip"])
def test_horizontal_bars_have_the_values_of_the_vertical_ones(data, options, value):
    up = chart(eda.viz.bars(data, x="day", y=value, **options))
    across = chart(eda.viz.bars(data, x=value, y="day", **options))
    assert {t.orientation for t in up.data} == {"v"}
    assert {t.orientation for t in across.data} == {"h"}
    assert drawn(across, "y", "x") == drawn(up, "x", "y")
    assert across.layout.xaxis.title.text == (up.layout.yaxis.title.text or "").replace(
        "within X", "within Y"
    )
    assert across.layout.yaxis.title.text == "day"
    assert across.layout.yaxis.autorange == "reversed"  # The first category at the top.


def test_horizontal_error_bars_and_labels(data):
    up = chart(eda.viz.bars(data, x="day", y="tip", agg="mean", error="ci95")).data[0]
    across = chart(eda.viz.bars(data, x="tip", y="day", agg="mean", error="ci95")).data[
        0
    ]
    np.testing.assert_allclose(across.error_x.array, up.error_y.array)
    assert across.error_y.array is None
    assert "%{x" in across.texttemplate
    # The error bar runs along the bar: the label stays away from its end.
    assert (across.textposition, across.insidetextanchor) == ("inside", "start")


def test_the_custom_order_goes_from_top_to_bottom(data):
    order = ["Sun", "Thu", "Sat", "Fri"]
    fig = chart(eda.viz.bars(data, y="day", orders={"day": order}))
    assert list(fig.layout.yaxis.categoryarray) == order
    assert fig.layout.yaxis.autorange == "reversed"


@pytest.mark.parametrize("role, orientation", [("x", "h"), ("y", "v")])
def test_a_number_alone_is_one_bar(data, role, orientation):
    result = eda.viz.bars(data, agg="mean", **{role: "tip"})
    (bar,) = chart(result).data
    assert bar.orientation == orientation
    assert list(getattr(bar, role)) == [pytest.approx(data.tip.mean())]
    assert result.title == "Mean of tip"
    split = chart(eda.viz.bars(data, agg="mean", color="sex", **{role: "tip"}))
    means = data.groupby("sex").tip.mean()
    assert {t.name: getattr(t, role)[0] for t in split.data} == pytest.approx(
        means.to_dict()
    )


def test_dates_on_y_are_grouped(data):
    up = chart(eda.viz.bars(data, x="when", y="tip", date_group="month"))
    across = chart(eda.viz.bars(data, x="tip", y="when", date_group="month"))
    assert drawn(across, "y", "x") == drawn(up, "x", "y")
    assert across.layout.yaxis.tickformat == up.layout.xaxis.tickformat


def test_many_horizontal_bars_get_a_taller_chart(data):
    data["name"] = [f"n{i}" for i in range(len(data))]
    assert chart(eda.viz.bars(data, y="name")).layout.height > 1500
    assert chart(eda.viz.bars(data, y="day")).layout.height == 600


@pytest.mark.parametrize(
    "roles, message",
    [
        (dict(x="day", y="sex"), "Color"),
        (dict(x="tip", y="bill"), "category"),
        (dict(), "Choose X or Y"),
    ],
)
def test_bars_say_what_to_change(data, roles, message):
    with pytest.raises(EDALensError, match=message):
        eda.viz.bars(data, **roles)


def test_a_number_alone_still_counts_its_values_when_anything_goes(data):
    data["size"] = np.arange(len(data)) % 4
    fig = chart(eda.viz.bars(data, x="size", strict=False))
    assert fig.data[0].orientation == "v" and len(fig.data[0].x) == 4


# -- Boxes and violins ---------------------------------------------------------------------
@pytest.mark.parametrize("kind", ["box", "violin"])
@pytest.mark.parametrize(
    "options",
    [
        dict(),
        dict(color="sex"),
        dict(interval=0.95),
        dict(color="sex", interval=0.95),
        dict(facet_col="sex"),
        dict(points=True, facet_row="sex"),
    ],
)
def test_horizontal_boxes_mirror_the_vertical_ones(data, kind, options):
    up = chart(eda.viz.boxes(data, x="day", y="tip", kind=kind, **options))
    across = chart(eda.viz.boxes(data, x="tip", y="day", kind=kind, **options))
    assert len(up.data) == len(across.data)
    for a, b in zip(up.data, across.data):
        assert a.name == b.name and a.type == b.type
        values = np.asarray(a.y, dtype=object), np.asarray(b.x, dtype=object)
        assert list(values[0]) == list(values[1])
        if b.type == kind:
            assert b.orientation == "h"
    assert across.layout.yaxis.autorange == "reversed"


@pytest.mark.parametrize("kind", ["box", "violin"])
@pytest.mark.parametrize("color", [None, "sex"])
@pytest.mark.parametrize("facet", [None, "sex"])
def test_a_number_alone_in_x_or_y(data, kind, color, facet):
    up = chart(eda.viz.boxes(data, y="tip", kind=kind, color=color, facet_col=facet))
    across = chart(
        eda.viz.boxes(data, x="tip", kind=kind, color=color, facet_col=facet)
    )
    assert [list(t.x) for t in across.data] == [list(t.y) for t in up.data]
    assert {t.orientation for t in across.data} == {"h"}


@pytest.mark.parametrize("facet", [None, "sex"])
def test_the_means_are_on_their_own_boxes(data, facet):
    data["time"] = np.where(data.tip > data.tip.median(), "Lunch", "Dinner")
    fig = chart(
        eda.viz.boxes(
            data, x="bill", y="day", color="time", facet_col=facet, interval=0.95
        )
    )
    means = [t for t in fig.data if t.type == "scatter"]
    assert means and all(t.orientation == "h" and t.offsetgroup for t in means)


@pytest.mark.parametrize("tool", [eda.viz.bars, eda.viz.boxes])
def test_the_first_color_of_a_number_alone_is_at_the_top(data, tool):
    axis = chart(tool(data, x="tip", color="sex")).layout.yaxis
    assert axis.autorange == "reversed"


def test_the_first_box_is_at_the_top(data):
    order = ["Sun", "Thu", "Sat", "Fri"]
    for options in (dict(), dict(facet_col="sex"), dict(color="sex")):
        axis = chart(
            eda.viz.boxes(data, x="tip", y="day", orders={"day": order}, **options)
        ).layout.yaxis
        assert list(axis.categoryarray) == order and axis.autorange == "reversed"


@pytest.mark.parametrize("roles", [dict(), dict(x="day"), dict(y="day")])
def test_boxes_ask_for_a_number(data, roles):
    with pytest.raises(EDALensError, match="number in X or Y"):
        eda.viz.boxes(data, **roles)


# -- The app -------------------------------------------------------------------------------
@pytest.mark.parametrize("plot", ["bars", "boxes"])
def test_both_menus_offer_none_categories_and_numbers(data, plot):
    for role in ("x", "y"):
        options = eda.viz.allowed_columns(plot, role, data)
        assert options[0] is None
        assert {"day", "sex", "tip", "bill"} <= set(options)
        assert ("when" in options) == (plot == "bars")


@pytest.mark.parametrize(
    "plot, x, y",
    [
        ("bars", "None", "day"),
        ("bars", "tip", "day"),
        ("bars", "tip", "None"),
        ("bars", "None", "tip"),
        ("bars", "tip", "when"),
        ("boxes", "tip", "day"),
        ("boxes", "tip", "None"),
        ("boxes", "None", "tip"),
    ],
)
def test_the_page_draws_every_case_and_its_code_repeats_it(
    data, plot, x, y, monkeypatch
):
    app = viz_app(data, plot, x=x, y=y).run()
    assert not app.exception and not app.warning, [w.value for w in app.warning]
    codes = [c.value for c in app.code]
    assert codes
    monkeypatch.setattr(pd, "read_csv", lambda *a, **k: data.copy())
    for code in codes:
        space = {}
        exec(code.replace(".show()", ""), space)
        if "fig" in space:
            assert {t.orientation for t in space["fig"].data} == {
                "h" if x == "tip" or y == "day" else "v"
            }


@pytest.mark.parametrize(
    "plot, x, y, message",
    [
        ("bars", "day", "sex", "Color"),
        ("bars", "None", "None", "Choose X or Y"),
        ("boxes", "day", "None", "number in X or Y"),
    ],
)
def test_the_page_explains_what_it_cannot_draw(data, plot, x, y, message):
    app = viz_app(data, plot, x=x, y=y).run()
    assert not app.exception
    assert any(message in w.value for w in app.warning)


def test_changing_the_plot_keeps_a_horizontal_one(data):
    app = viz_app(data, "boxes", x="tip", y="day").run()
    app.selectbox(key="_plot_type_selector").set_value("bars").run()
    assert (app.session_state["x_zone"], app.session_state["y_zone"]) == ("None", "day")
    app.selectbox(key="_plot_type_selector").set_value("boxes").run()
    assert (app.session_state["x_zone"], app.session_state["y_zone"]) == ("tip", "day")


def test_coming_from_a_scatter_starts_upright(data):
    app = viz_app(data, "scatter", x="bill", y="tip").run()
    app.selectbox(key="_plot_type_selector").set_value("boxes").run()
    assert (app.session_state["x_zone"], app.session_state["y_zone"]) == ("day", "tip")
    app.selectbox(key="_plot_type_selector").set_value("bars").run()
    assert (app.session_state["x_zone"], app.session_state["y_zone"]) == ("day", "None")


# -- Notebook controls ---------------------------------------------------------------------
@pytest.mark.parametrize(
    "name, start", [("bars", ("day", None)), ("boxes", (None, "tip"))]
)
def test_the_notebook_menus_offer_none_and_start_on_a_chart(data, name, start):
    pytest.importorskip("ipywidgets")  # Optional: edalens[widgets].
    from edalens import tools, widgets

    tool = tools.get(f"viz.{name}")
    first = {
        o.name: widgets.control(o, data) for o in tool.options if o.name in ("x", "y")
    }
    assert (first["x"].value, first["y"].value) == start
    for menu in first.values():
        assert {None, "day", "tip"} <= {value for _, value in menu.options}
