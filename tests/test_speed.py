"""Data with many rows or categories: the charts stay readable and quick to draw."""

import numpy as np
import pandas as pd
import pytest

import edalens as eda
from edalens.views import home as home_page
from test_visualization_plots import chart, viz_app


def many(n=3000):
    rng = np.random.default_rng(5)
    return pd.DataFrame(
        {
            "id": [f"ID{i:05d}" for i in range(n)],
            "when": pd.date_range("2021-01-01", periods=n, freq="h").strftime(
                "%Y-%m-%d %H:%M"
            ),
            "group": rng.choice(list("ABC"), n),
            "city": rng.choice(
                [f"C{i}" for i in range(80)], n, p=np.arange(1, 81) / 3240
            ),
            "tip": rng.gamma(2, 1.5, n),
            "bill": rng.normal(20, 5, n),
        }
    )


def drawn(fig):
    return {(t.name, x): y for t in fig.data for x, y in zip(t.x, t.y)}


# -- Pairplot ------------------------------------------------------------------------------
def test_a_pairplot_of_many_points_uses_webgl():
    def kinds(n):
        fig = eda.viz.pairplot(many(n), color="group").figures["chart"]
        return {t.type for t in fig.data if t.mode == "markers"}

    assert kinds(300) == {"scatter"}
    assert kinds(3000) == {"scattergl"}


# -- Bars ----------------------------------------------------------------------------------
@pytest.mark.parametrize("scale", ["values", "total"])
def test_top_keeps_the_largest_bars_and_their_values(scale):
    data = many()
    every = eda.viz.bars(data, x="city", scale=scale)
    top = eda.viz.bars(data, x="city", scale=scale, top=10)
    all_bars, bars = drawn(every.figures["chart"]), drawn(top.figures["chart"])
    assert sorted(bars.values()) == sorted(all_bars.values())[-10:]
    assert all(all_bars[k] == v for k, v in bars.items())
    order = list(top.figures["chart"].layout.xaxis.categoryarray)
    assert order == [
        c for c in every.figures["chart"].layout.xaxis.categoryarray if c in order
    ]
    assert any("10 largest of 80" in n.text for n in top.notes)
    assert not eda.viz.bars(data, x="city", top=100).notes


def test_top_counts_every_color_of_a_category():
    data = many()
    fig = eda.viz.bars(data, y="city", color="group", top=5).figures["chart"]
    shown = {c for t in fig.data for c in t.y}
    assert shown == set(data.city.value_counts().index[:5])


def test_top_must_be_a_positive_number():
    with pytest.raises(eda.EDALensError, match="top"):
        eda.viz.bars(many(100), x="id", top=0)


@pytest.mark.parametrize("first", ["id", "when"])
def test_the_first_chart_skips_ids_and_dates(first):
    data = many()
    app = viz_app(data[[first, "group", "tip"]], "bars").run()
    assert not app.exception and app.session_state["x_zone"] == "group"


def test_an_id_alone_shows_the_first_fifty_bars(tmp_path, monkeypatch):
    data = many()
    app = viz_app(data[["id", "tip"]], "bars").run()
    assert not app.exception
    assert len(chart(app)["data"][0]["x"]) == 50
    assert any("50 largest of 3,000" in i.value for i in app.info)
    assert not [m for m in app.multiselect if "Custom Order" in m.label]
    monkeypatch.setattr(pd, "read_csv", lambda *a, **k: data.copy())
    code = next(c.value for c in app.code if "px." in c.value)
    space = {}
    exec(code.replace("fig.show()", ""), space)
    assert set(space["fig"].data[0].x) == {f"ID{i:05d}" for i in range(50)}
    next(n for n in app.number_input if n.label.startswith("Bars to show")).set_value(7)
    app.run()
    assert len(chart(app)["data"][0]["x"]) == 7


def test_many_dates_start_grouped():
    app = viz_app(many()[["when", "tip"]], "bars").run()
    assert not app.exception
    group = next(s for s in app.selectbox if s.label.startswith("Group dates"))
    assert group.value == "Week"
    assert len(chart(app)["data"][0]["x"]) < 30
    few = viz_app(many(100)[["when", "tip"]], "bars").run()
    group = next(s for s in few.selectbox if s.label.startswith("Group dates"))
    assert group.value == "As is"


def test_large_values_are_written_in_full():
    data = pd.DataFrame({"g": ["a", "b"], "v": [49_990.0, 1_200.0]})
    bar = eda.viz.bars(data, x="g", y="v").figures["chart"].data[0]
    assert bar.texttemplate == "%{y:,.1~f}"
    small = eda.viz.bars(data, x="g", y="v", agg="count").figures["chart"].data[0]
    assert small.texttemplate == "%{y:.4~g}"


def test_values_are_hidden_on_bars_too_thin_to_label():
    app = viz_app(many(20_000)[["when", "tip"]], "bars").run()  # 120 weeks.
    box = next(c for c in app.checkbox if c.label == "Show values on bars")
    assert not box.value and not chart(app)["data"][0].get("texttemplate")


def test_a_line_still_starts_on_the_dates():
    app = viz_app(many()[["when", "group", "tip"]], "bars").run()
    app.selectbox(key="_plot_type_selector").set_value("lineplot").run()
    assert app.session_state["x_zone"] == "when"


# -- Calendar ------------------------------------------------------------------------------
def test_the_calendar_keeps_negative_and_small_years():
    when = pd.date_range("2022-01-01", "2024-12-31", freq="D")
    values = np.where(when.year == 2022, -5.0, np.where(when.year == 2023, 1e-6, 5.0))
    frame = pd.DataFrame({"when": when, "v": values})
    fig = eda.ts.calendar(frame, date="when").figures["calendar"]
    assert sum(t.type == "heatmap" for t in fig.data) == 3
    short = frame.head(40)
    assert eda.ts.calendar(short, date="when").figures["calendar"].data


def test_the_calendar_leaves_out_years_without_values():
    when = pd.to_datetime(["2020-05-01", "2020-05-02", "2023-05-01"])
    frame = pd.DataFrame({"when": when, "v": [1.0, 2.0, 3.0]})
    fig = eda.ts.calendar(frame, date="when").figures["calendar"]
    assert sum(t.type == "heatmap" for t in fig.data) == 2


# -- Load data -----------------------------------------------------------------------------
def test_the_download_is_written_only_when_asked(monkeypatch):
    calls = []

    def button(label, data, **kwargs):
        calls.append(data)

    monkeypatch.setattr(home_page.st, "download_button", button)
    frame = pd.DataFrame({"a": [1, 2]})
    home_page.csv_button(frame)
    assert callable(calls[0]) and calls[0]() == b"a\n1\n2\n"

    def old(label, data, **kwargs):  # Before Streamlit took functions.
        if callable(data):
            raise RuntimeError("Invalid binary data format")
        calls.append(data)

    monkeypatch.setattr(home_page.st, "download_button", old)
    home_page.csv_button(frame)
    assert calls[-1] == b"a\n1\n2\n"
