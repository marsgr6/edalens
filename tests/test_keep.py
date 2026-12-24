"""Controls keep their choices while their page is not drawn (another page, the Report)."""

import sys
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import edalens.views.report  # noqa: F401  (imported before the platform is faked)
import edalens.views.time_series  # noqa: F401
from edalens.utils import ui
from edalens.utils.modules import MODULE_ENV
from test_ts_api import three_series

APP = str(Path(__file__).resolve().parents[1] / "edalens" / "app.py")


def ts_app(monkeypatch) -> AppTest:
    monkeypatch.setattr(
        sys, "platform", "emscripten"
    )  # Radio menus, drivable in AppTest.
    monkeypatch.setenv(MODULE_ENV, "timeseries")
    app = AppTest.from_file(APP, default_timeout=120)
    app.session_state["df"] = three_series()
    app.run()
    assert not app.exception
    return app


def go(app: AppTest, page: str) -> None:
    app.sidebar.radio[0].set_value(page)
    app.run()
    assert not app.exception


def control(app: AppTest, kind: str, label: str):
    return next(w for w in getattr(app, kind) if w.label == label)


def test_temporal_profiles_controls_survive_a_visit_to_the_report(monkeypatch):
    app = ts_app(monkeypatch)
    go(app, "Temporal Profiles")
    control(app, "selectbox", "Profile by").set_value("Day of Week")
    control(app, "radio", "Plot type").set_value("Lineplot")
    app.run()
    go(app, "Report")
    go(app, "Temporal Profiles")
    assert control(app, "selectbox", "Profile by").value == "Day of Week"
    assert control(app, "radio", "Plot type").value == "Lineplot"


def test_the_chosen_variables_stay_as_chosen_not_all_of_them(monkeypatch):
    app = ts_app(monkeypatch)
    go(app, "Trend Analysis")
    next(c for c in app.sidebar.checkbox if c.label.startswith("🔢")).check()
    app.run()
    app.sidebar.multiselect(key="multi_var_select").set_value(["c", "a"])
    app.sidebar.number_input[0].set_value(5)
    app.multiselect(key="trend_seasonality").set_value(["Day of week"])
    app.run()
    for page in ("Report", "Calendar Heatmap", "Temporal Profiles", "Trend Analysis"):
        go(app, page)
    assert app.sidebar.multiselect(key="multi_var_select").value == ["c", "a"]
    assert app.sidebar.number_input[0].value == 5
    assert app.multiselect(key="trend_seasonality").value == ["Day of week"]


def test_the_variable_of_a_single_variable_page_can_be_changed(monkeypatch):
    app = ts_app(monkeypatch)
    go(app, "Trend Analysis")
    next(c for c in app.sidebar.checkbox if c.label.startswith("🔢")).check()
    app.run()
    app.sidebar.multiselect(key="multi_var_select").set_value(["a", "b", "c"])
    app.run()
    go(app, "Calendar Heatmap")
    assert app.sidebar.selectbox(key="ts_variable").value == "a"
    app.sidebar.selectbox(key="ts_variable").set_value("b")
    app.run()
    assert app.sidebar.selectbox(key="ts_variable").value == "b"
    app.run()  # Another control changes: the pick stays.
    assert app.sidebar.selectbox(key="ts_variable").value == "b"
    go(app, "Trend Analysis")
    assert app.sidebar.multiselect(key="multi_var_select").value == ["a", "b", "c"]
    go(app, "Calendar Heatmap")
    assert app.sidebar.selectbox(key="ts_variable").value == "b"
    go(app, "Trend Analysis")
    app.sidebar.multiselect(key="multi_var_select").set_value(["c", "a"])
    app.run()
    go(app, "Calendar Heatmap")  # Other variables chosen: start from the first of them.
    assert app.sidebar.selectbox(key="ts_variable").value == "c"


def test_a_kept_choice_that_no_longer_fits_falls_back_to_the_default(monkeypatch):
    app = ts_app(monkeypatch)
    go(app, "Time Series Visualization")
    app.sidebar.selectbox(key="ts_variable").set_value("c")
    app.run()
    go(app, "Report")
    app.session_state["df"] = three_series().drop(columns="c")  # Other data: no c.
    go(app, "Time Series Visualization")
    assert app.sidebar.selectbox(key="ts_variable").value == "a"


def test_charts_pass_only_what_this_streamlit_takes(monkeypatch):
    def old_plotly_chart(
        figure_or_data, use_container_width=True, *, key=None, config=None, **kwargs
    ):
        pass  # Streamlit 1.50 and older: no width; other names are deprecated Plotly options.

    monkeypatch.setattr(st, "plotly_chart", old_plotly_chart)
    assert ui._supported({"width": "content"}) == {"use_container_width": False}
    assert ui._supported({"width": "stretch", "height": 300}) == {
        "use_container_width": True
    }
    monkeypatch.undo()
    assert ui._supported({"width": "content"}) == {"width": "content"}


def whole_app(monkeypatch) -> AppTest:
    monkeypatch.setattr(sys, "platform", "emscripten")
    monkeypatch.delenv(MODULE_ENV, raising=False)
    app = AppTest.from_file(APP, default_timeout=120)
    data = pd.DataFrame(
        {
            "x": [1.0, 2, 3, 4, 5, 6],
            "y": [2.0, 1, 4, 3, 6, 5],
            "z": [5.0, 3, 4, 1, 2, 0],
            "c": list("ababab"),
        }
    )
    app.session_state["filtered_df"] = data
    app.session_state["operations"] = []
    app.session_state["current_numeric_cols"] = ["x", "y", "z"]
    app.session_state["current_categorical_cols"] = ["c"]
    app.run()
    return app


def test_statistics_and_visualization_keep_their_controls_too(monkeypatch):
    app = whole_app(monkeypatch)
    go(app, "Statistics")
    outliers = control(app, "radio", "Outliers counted by")
    other = next(o for o in outliers.options if o != outliers.value)
    outliers.set_value(other)
    app.run()
    go(app, "Visualization")
    control(app, "checkbox", "Show values on bars").uncheck()
    show_as = control(app, "selectbox", "Show as")
    shown = show_as.options[-1]  # Not "Values" (which it shows as Counts here).
    show_as.set_value(shown)
    app.run()
    go(app, "Report")
    go(app, "Visualization")
    assert control(app, "checkbox", "Show values on bars").value is False
    assert control(app, "selectbox", "Show as").value == shown
    go(app, "Statistics")
    assert control(app, "radio", "Outliers counted by").value == other


def test_calendar_colour_map_is_kept_for_each_type(monkeypatch):
    app = ts_app(monkeypatch)
    go(app, "Calendar Heatmap")
    assert control(app, "selectbox", "Colour map").value == "GitHub greens"
    control(app, "selectbox", "Colour map").set_value("Plasma")
    app.run()
    assert not app.exception
    assert any("colorscale='Plasma'" in c.value for c in app.code)
    control(app, "radio", "Select heatmap type").set_value("Hourly")
    app.run()
    assert not app.exception
    assert control(app, "selectbox", "Colour map").value == "Viridis"
    control(app, "radio", "Select heatmap type").set_value("Daily")
    app.run()
    assert control(app, "selectbox", "Colour map").value == "Plasma"


def test_heatmap_profiles_colour_map_is_in_the_code_and_kept(monkeypatch):
    app = ts_app(monkeypatch)
    go(app, "Heatmap Profiles")
    control(app, "selectbox", "Colour map").set_value("YlOrRd")
    app.run()
    assert not app.exception
    assert any("colorscale='YlOrRd'" in c.value for c in app.code)
    go(app, "Trend Analysis")
    go(app, "Heatmap Profiles")
    assert control(app, "selectbox", "Colour map").value == "YlOrRd"


def test_a_greyed_frequency_keeps_its_choice(monkeypatch):
    app = ts_app(monkeypatch)
    go(app, "Trend Analysis")

    def frequency():
        label = "Select summarization frequency"
        return next(s for s in app.sidebar.selectbox if s.label == label)

    frequency().set_value("Weekly")
    app.run()
    go(app, "Temporal Profiles")
    assert frequency().disabled
    go(app, "Trend Analysis")
    assert frequency().value == "Weekly"
