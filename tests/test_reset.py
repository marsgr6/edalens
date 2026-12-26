"""↺ Reset: a plot's own controls go back to their defaults; the other plots keep theirs."""

import sys

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from edalens.utils import keep
from edalens.utils.modules import MODULE_ENV
from edalens.views.statistics import SECTIONS
from test_keep import APP, go, ts_app

PLOTS = (
    "bars",
    "boxes",
    "lineplot",
    "histogram",
    "density 1",
    "scatter",
    "catplot",
    "missingno",
    "pairplot",
    "heatmap",
    "ridges",
    "candlestick",
    "waterfall",
)
TS_SECTIONS = (
    "Time Series Visualization",
    "Decomposition & ACF/PACF",
    "Anomaly Detection",
    "Temporal Profiles",
    "Calendar Heatmap",
    "Heatmap Profiles",
    "Forecasting",
    "Changepoint Analysis",
    "Trend Analysis",
)
KINDS = ("checkbox", "radio", "selectbox", "multiselect", "slider", "number_input")


def page_app(monkeypatch, module: str) -> AppTest:
    monkeypatch.setattr(sys, "platform", "emscripten")
    monkeypatch.setenv(MODULE_ENV, module)
    app = AppTest.from_file(APP, default_timeout=120)
    rng = np.random.default_rng(0)
    data = pd.DataFrame(
        {
            "g": list("abcd") * 20,
            "h": list("xy") * 40,
            "u": rng.normal(10, 2, 80),
            "v": rng.normal(5, 1, 80),
            "w": rng.normal(0, 1, 80),
        }
    )
    app.session_state["raw_df"] = data
    app.session_state["filtered_df"] = data
    app.session_state["data_loaded"] = True
    app.session_state["current_numeric_cols"] = ["u", "v", "w"]
    app.session_state["current_categorical_cols"] = ["g", "h"]
    app.run()
    page = "Statistics" if module == "statistics" else "Visualization"
    go(app, page)
    return app


def scope_keys(app: AppTest, scope: str) -> set:
    return set(app.session_state[keep.SCOPE_KEYS].get(scope, ()))


def values(app: AppTest, scope: str) -> dict:
    """The scope's controls on the page: key -> value."""
    keys = scope_keys(app, scope)
    return {w.key: w.value for kind in KINDS for w in app.get(kind) if w.key in keys}


def change(app: AppTest, scope: str) -> None:
    """Give every control of the scope another value (those a change reveals too)."""
    done = set()
    for _ in range(3):
        keys = scope_keys(app, scope) - done
        for kind in KINDS:
            for w in app.get(kind):
                if w.key not in keys or w.disabled:
                    continue
                done.add(w.key)
                if kind == "checkbox":
                    w.set_value(not w.value)
                elif kind == "selectbox" and len(w.options) > 1:
                    option = w.options[1 if w.options[1] != str(w.value) else 0]
                    if isinstance(w.value, float):  # Options shown as percentages.
                        option = 0.9 if w.value != 0.9 else 0.95
                    w.set_value(option)
                elif kind == "radio" and len(w.options) > 1:
                    w.set_value(w.options[1 if w.index != 1 else 0])
                elif kind == "multiselect" and len(w.options) > 1:
                    w.set_value(
                        w.options[:1] if w.value != w.options[:1] else w.options[1:2]
                    )
                elif (
                    kind == "slider" and w.max > w.min and not isinstance(w.value, str)
                ):
                    w.set_value(w.min + w.step if w.value != w.min + w.step else w.min)
        app.run()
        assert not app.exception


def click(app: AppTest, key: str) -> None:
    app.button(key=key).click()
    app.run()
    assert not app.exception


def pick_plot(app: AppTest, plot: str) -> None:
    app.selectbox(key="_plot_type_selector").set_value(plot)
    app.run()
    assert not app.exception


@pytest.mark.parametrize("plot", PLOTS)
def test_a_plot_goes_back_to_its_defaults(monkeypatch, plot):
    app = page_app(monkeypatch, "visualization")
    pick_plot(app, plot)
    own = f"viz:{plot}"
    before, shared = values(app, own), values(app, "viz")
    change(app, own)
    if before:
        assert values(app, own) != before
    click(app, "reset_own")
    assert values(app, own) == before
    assert values(app, "viz") == shared
    assert app.selectbox(key="_plot_type_selector").value == plot


@pytest.mark.parametrize("section", SECTIONS)
def test_a_statistics_section_goes_back_to_its_defaults(monkeypatch, section):
    app = page_app(monkeypatch, "statistics")
    app.radio(key="stats_section").set_value(section)
    app.run()
    own = f"stats:{section}"
    before = values(app, own)
    assert before
    change(app, own)
    assert values(app, own) != before
    click(app, "reset_own")
    assert values(app, own) == before
    assert app.radio(key="stats_section").value == section


@pytest.mark.parametrize("section", TS_SECTIONS)
def test_a_time_series_section_goes_back_to_its_defaults(monkeypatch, section):
    app = ts_app(monkeypatch)
    go(app, section)
    own = f"ts:{section}"
    before, shared = values(app, own), values(app, "ts")
    assert before
    change(app, own)
    assert values(app, own) != before
    click(app, "reset_own")
    assert values(app, own) == before
    assert values(app, "ts") == shared


def test_resetting_one_plot_leaves_the_others(monkeypatch):
    app = page_app(monkeypatch, "visualization")
    changed = {}
    for plot in ("histogram", "candlestick", "waterfall"):
        pick_plot(app, plot)
        change(app, f"viz:{plot}")
        changed[plot] = values(app, f"viz:{plot}")
    click(app, "reset_own")  # Waterfall.
    assert values(app, "viz:waterfall") != changed["waterfall"]
    for plot in ("histogram", "candlestick"):
        pick_plot(app, plot)
        assert values(app, f"viz:{plot}") == changed[plot]


def test_shared_controls_of_the_plots_reset_on_their_own(monkeypatch):
    app = page_app(monkeypatch, "visualization")
    pick_plot(app, "histogram")
    before = values(app, "viz")
    app.selectbox(key="x_zone").set_value("w")
    app.selectbox(key="color_zone").set_value("g")
    app.run()
    order = next(w for w in app.multiselect if w.key.startswith("category_order_"))
    order.set_value(["d", "c", "b", "a"])
    change(app, "viz:histogram")
    own = values(app, "viz:histogram")
    click(app, "reset_shared")
    after = values(app, "viz")
    assert {k: after[k] for k in before} == before
    assert values(app, "viz:histogram") == own
    assert app.selectbox(key="_plot_type_selector").value == "histogram"
    app.selectbox(key="color_zone").set_value("g")
    app.run()
    order = next(w for w in app.multiselect if w.key.startswith("category_order_"))
    assert order.value == ["a", "b", "c", "d"]


def test_shared_controls_of_the_time_series_reset_on_their_own(monkeypatch):
    app = ts_app(monkeypatch)
    go(app, "Trend Analysis")
    before = values(app, "ts")
    app.multiselect(key="trend_seasonality").set_value(["Month"])
    next(c for c in app.sidebar.checkbox if c.label.startswith("🔢")).check()
    app.run()
    app.sidebar.multiselect(key="multi_var_select").set_value(["c", "b"])
    frequency = "Select summarization frequency"
    next(w for w in app.selectbox if w.label == frequency).set_value("Weekly")
    app.sidebar.number_input[0].set_value(4)
    app.run()
    app.radio(key="ts_show_as").set_value("One chart")
    app.run()
    click(app, "reset_shared")
    after = values(app, "ts")
    assert {k: after[k] for k in before} == before
    assert app.multiselect(key="trend_seasonality").value == ["Month"]
    next(c for c in app.sidebar.checkbox if c.label.startswith("🔢")).check()
    app.run()
    assert app.sidebar.multiselect(key="multi_var_select").value == ["a"]


def test_a_module_opened_on_a_shortcut_goes_back_to_it(monkeypatch):
    app = page_app(monkeypatch, "viz.clustermap")
    assert app.checkbox(key="heatmap_cluster_variables").value
    app.checkbox(key="heatmap_cluster_variables").uncheck()
    app.run()
    click(app, "reset_own")
    assert app.checkbox(key="heatmap_cluster_variables").value


def test_the_two_reset_buttons_share_a_row(monkeypatch):
    app = page_app(monkeypatch, "visualization")
    app.run()
    assert not app.exception
    rows = [
        [b.key for c in app.sidebar.columns[i : i + 2] for b in c.button]
        for i in range(len(app.sidebar.columns))
    ]
    assert ["reset_own", "reset_shared"] in rows


def test_fitted_curves_follow_the_data_until_the_user_chooses(monkeypatch):
    rng = np.random.default_rng(0)
    data = pd.DataFrame(
        {
            "normal": rng.normal(10, 2, 300),
            "waiting": rng.exponential(3, 300),
            "calls": rng.poisson(4, 300),
            "tries": rng.geometric(0.3, 300) - 1,
        }
    )
    app = page_app(monkeypatch, "statistics")
    app.session_state["raw_df"] = app.session_state["filtered_df"] = data
    app.session_state["current_numeric_cols"] = list(data)
    app.session_state["current_categorical_cols"] = []
    app.run()
    app.radio(key="stats_section").set_value("Distributions")
    app.run()

    def curves():
        picker = next(m for m in app.multiselect if m.label == "Show in the plots")
        assert not app.exception and set(picker.value) <= set(picker.options)
        return picker

    def column(name):
        app.selectbox(key="stats_fit_column").set_value(name)
        app.run()
        return curves()

    # The best three of each column, also between columns of the same kind.
    for name in ("waiting", "normal", "calls", "tries", "calls", "waiting"):
        picker = column(name)
        assert picker.value == list(picker.options)[:3], name
    column("calls").set_value(["Poisson"])
    app.run()
    app.selectbox(key="stats_prob_dist").set_value(
        "Poisson"
    )  # Another control keeps the choice,
    app.run()
    assert curves().value == ["Poisson"]
    assert column("tries").value == ["Poisson"]  # as does another column of counts,
    column("normal")
    assert column("calls").value == [
        "Poisson"
    ]  # and a visit to a column of measurements.
    app.multiselect(key="stats_fit_discrete").set_value(["Geometric"])
    app.run()
    assert curves().value == [
        "Geometric"
    ]  # None of the chosen ones is left: the best again.
    curves().set_value([])  # No curves, when the user removes them.
    app.run()
    app.selectbox(key="stats_prob_dist").set_value("Geometric")
    app.run()
    assert curves().value == []
    app.button(key="reset_own").click()
    app.run()
    assert curves().value == list(curves().options)[:3]
