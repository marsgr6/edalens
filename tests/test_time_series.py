"""Time Series page: pandas-version-safe frequencies and the in-browser menu."""

import io
import json
import sys

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from edalens.views import time_series


@pytest.mark.parametrize("granularity", ["Hourly", "Monthly", "Quarterly", "Yearly"])
def test_frequency_aliases_resample_on_this_pandas(granularity):
    # pandas 3 rejects "H", "M", "Q" and "Y"; the aliases must work on the installed pandas.
    series = pd.Series(
        range(800), index=pd.date_range("2020-01-01", periods=800, freq="D")
    )
    assert len(series.resample(time_series.FREQ[granularity]).mean()) > 0


def time_series_page():
    from edalens.views.time_series import time_series_analysis

    time_series_analysis()


def test_analysis_menu_is_a_radio_in_the_browser(monkeypatch):
    monkeypatch.setattr(sys, "platform", "emscripten")  # As under Pyodide (stlite).
    app = AppTest.from_function(time_series_page, default_timeout=30)
    app.run()
    assert not app.exception
    menu = app.sidebar.radio[0]
    assert menu.value == "Load Data"
    assert "Forecasting" in menu.options


def monthly_csv(years: int = 8) -> bytes:
    dates = pd.date_range("2010-01-01", periods=12 * years, freq="MS")
    values = [50 + 20 * ((i % 12) in (5, 6, 7)) + i * 0.1 for i in range(len(dates))]
    frame = pd.DataFrame({"FECHA": dates.strftime("%d/%m/%Y"), "rain": values})
    return frame.to_csv(index=False).encode()


def has_prophet() -> bool:
    try:
        import prophet  # noqa: F401
    except ImportError:
        return False
    return True


@pytest.mark.parametrize(
    "model",
    [
        "Holt-Winters (ETS)",
        "SARIMA",
        pytest.param(
            "Prophet",
            marks=pytest.mark.skipif(not has_prophet(), reason="prophet not installed"),
        ),
    ],
)
def test_forecasting_section_runs_every_model(monkeypatch, model):
    import requests

    class Response:
        content = monthly_csv()

        def raise_for_status(self):
            pass

    monkeypatch.setattr(requests, "get", lambda *args, **kwargs: Response())
    monkeypatch.setattr(
        sys, "platform", "emscripten"
    )  # Radio menu, drivable in AppTest.
    app = AppTest.from_function(time_series_page, default_timeout=60)
    app.run()
    next(r for r in app.radio if r.label == "Select data source").set_value(
        "GitHub Link"
    )
    app.run()
    app.text_input[0].set_value("https://example.com/rain.csv")
    app.run()
    app.sidebar.radio[0].set_value("Forecasting")
    app.run()
    next(s for s in app.selectbox if s.label == "Model").set_value(model)
    app.run()

    assert not app.exception
    assert not app.warning, [w.value for w in app.warning]
    assert any("observations" in caption.value for caption in app.caption)
    # Every model, Prophet included, flags anomalies on its residuals.
    assert any("anomalous points flagged" in c.value for c in app.caption)
    traces = [
        t.get("name")
        for t in json.loads(app.get("plotly_chart")[-1].proto.spec)["data"]
    ]
    assert {"Observed", "Fitted", "Forecast"} <= set(traces)


def test_loader_reads_iso_dates_with_day_first_selected(monkeypatch):
    import requests

    dates = pd.date_range("2020-01-01", periods=40, freq="D")
    csv = (
        pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "v": range(40)})
        .to_csv(index=False)
        .encode()
    )

    class Response:
        content = csv

        def raise_for_status(self):
            pass

    monkeypatch.setattr(requests, "get", lambda *args, **kwargs: Response())
    monkeypatch.setattr(sys, "platform", "emscripten")
    app = AppTest.from_function(time_series_page, default_timeout=30)
    app.run()
    next(r for r in app.radio if r.label == "Select data source").set_value(
        "GitHub Link"
    )
    app.run()
    app.text_input[0].set_value("https://example.com/v.csv")
    app.run()
    assert next(
        r for r in app.radio if r.label == "Select date format"
    ).value.startswith("DD/MM")
    assert not app.exception and not app.warning, [w.value for w in app.warning]
    assert app.session_state["df"].index.equals(pd.DatetimeIndex(dates, name="date"))


def test_changepoints_run_for_several_variables(monkeypatch):
    # One Prophet model per variable; this branch once called a misspelled helper.
    pytest.importorskip("prophet")
    import requests

    dates = pd.date_range("2020-01-01", periods=120, freq="D")
    trend = [i if i < 60 else 60 + 3 * (i - 60) for i in range(120)]
    csv = (
        pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "a": trend, "b": trend[::-1]})
        .to_csv(index=False)
        .encode()
    )

    class Response:
        content = csv

        def raise_for_status(self):
            pass

    monkeypatch.setattr(requests, "get", lambda *args, **kwargs: Response())
    monkeypatch.setattr(sys, "platform", "emscripten")
    app = AppTest.from_function(time_series_page, default_timeout=120)
    app.run()
    next(r for r in app.radio if r.label == "Select data source").set_value(
        "GitHub Link"
    )
    app.run()
    app.text_input[0].set_value("https://example.com/v.csv")
    app.run()
    app.sidebar.radio[0].set_value("Changepoint Analysis")
    app.run()
    next(c for c in app.sidebar.checkbox if "multiple" in c.label).check()
    app.run()
    app.sidebar.multiselect[0].set_value(["a", "b"])
    app.run()
    assert not app.exception, app.exception
    # One panel per variable by default; in tabs, a changepoint chart per variable.
    assert len({t.get("yaxis", "y") for t in chart_data(app)}) == 2
    show_as(app).set_value("Tabs")
    app.run()
    assert not app.exception and len(app.get("plotly_chart")) >= 2


SECTIONS = [
    "Time Series Visualization",
    "Decomposition & ACF/PACF",
    "Anomaly Detection",
    "Temporal Profiles",
    "Calendar Heatmap",
    "Heatmap Profiles",
    "Forecasting",
    "Changepoint Analysis",
    "Trend Analysis",
]


def daily_csv(days: int = 730) -> bytes:
    import numpy as np

    dates = pd.date_range("2022-01-01", periods=days, freq="D")
    t = np.arange(days)
    rng = np.random.default_rng(5)
    frame = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "load": 100
            + 0.05 * t
            + 10 * np.sin(2 * np.pi * t / 365)
            + rng.normal(0, 2, days),
            "temp": 15
            + 8 * np.sin(2 * np.pi * (t - 30) / 365)
            + rng.normal(0, 1, days),
        }
    )
    return frame.to_csv(index=False).encode()


def section_app(monkeypatch) -> AppTest:
    import requests

    class Response:
        content = daily_csv()

        def raise_for_status(self):
            pass

    monkeypatch.setattr(requests, "get", lambda *args, **kwargs: Response())
    monkeypatch.setattr(
        sys, "platform", "emscripten"
    )  # Radio menu, drivable in AppTest.
    app = AppTest.from_function(time_series_page, default_timeout=180)
    app.run()
    next(r for r in app.radio if r.label == "Select data source").set_value(
        "GitHub Link"
    )
    app.run()
    app.text_input[0].set_value("https://example.com/daily.csv")
    app.run()
    return app


@pytest.mark.parametrize(
    "several", [False, True], ids=["one variable", "two variables"]
)
@pytest.mark.parametrize("section", SECTIONS)
def test_every_section_opens_with_its_defaults(monkeypatch, section, several):
    # Catches crashes (like a misspelled helper) in sections no other test opens.
    app = section_app(monkeypatch)
    app.sidebar.radio[0].set_value(section)
    app.run()
    if (
        several and section not in time_series.SINGLE_VARIABLE_SECTIONS
    ):  # Those grey the choice out.
        next(c for c in app.sidebar.checkbox if "multiple" in c.label).check()
        app.run()
        app.sidebar.multiselect[0].set_value(["load", "temp"])
        app.run()
    assert not app.exception, app.exception[0].message


@pytest.mark.parametrize(
    "section", ["Forecasting", "Decomposition & ACF/PACF", "Changepoint Analysis"]
)
def test_prophet_sections_run_with_the_browser_version(monkeypatch, section):
    """In browser mode Prophet is the numpy LiteProphet; every Prophet section uses it."""
    import requests

    from edalens.utils import prophet_lite

    monkeypatch.setenv(prophet_lite.LITE_ENV, "lite")
    monkeypatch.setattr(time_series, "Prophet", prophet_lite.LiteProphet)
    monkeypatch.setattr(time_series, "PROPHET_LITE", True)

    class Response:
        content = monthly_csv()

        def raise_for_status(self):
            pass

    monkeypatch.setattr(requests, "get", lambda *args, **kwargs: Response())
    monkeypatch.setattr(sys, "platform", "emscripten")
    app = AppTest.from_function(time_series_page, default_timeout=60)
    app.run()
    next(r for r in app.radio if r.label == "Select data source").set_value(
        "GitHub Link"
    )
    app.run()
    app.text_input[0].set_value("https://example.com/rain.csv")
    app.run()
    app.sidebar.radio[0].set_value(section)
    app.run()
    if section == "Forecasting":
        next(s for s in app.selectbox if s.label == "Model").set_value("Prophet")
    elif section.startswith("Decomposition"):
        next(
            s for s in app.selectbox if s.label == "Select Decomposition Method"
        ).set_value("Prophet")
    app.run()
    assert not app.exception
    assert not app.warning, [w.value for w in app.warning]
    assert any(prophet_lite.LABEL in c.value for c in app.caption)
    assert app.get("plotly_chart")


def test_date_columns_and_day_month_order():
    from edalens.utils.data_processing import date_columns, guess_dayfirst

    frame = pd.DataFrame(
        {
            "when": ["31/01/2024", "01/02/2024", "15/02/2024"],
            "year": [2020, 2021, 2022],  # Numbers are not dates.
            "label": ["a", "b", "c"],
            "stamp": pd.date_range("2024-01-01", periods=3),
        }
    )
    assert date_columns(frame) == ["stamp", "when"]
    assert guess_dayfirst(frame["when"])  # 31/01 only reads day first.
    # Both orders read every value; only month first gives a regular (monthly) series.
    monthly = pd.Series(
        pd.date_range("2020-01-01", periods=24, freq="MS").strftime("%m/%d/%Y")
    )
    assert not guess_dayfirst(monthly)


def loaded_app(data: pd.DataFrame) -> AppTest:
    app = AppTest.from_function(time_series_page, default_timeout=60)
    app.session_state["filtered_df"] = data
    app.session_state["data_loaded"] = True
    app.session_state["data_version"] = 1
    return app


def monthly_frame() -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(monthly_csv()))


def test_load_data_dataset_is_the_default_source(monkeypatch):
    monkeypatch.setattr(sys, "platform", "emscripten")
    app = loaded_app(monthly_frame())
    app.run()
    assert not app.exception
    source = next(r for r in app.radio if r.label == "Select data source")
    assert source.value == time_series.LOADED_SOURCE
    assert (
        next(s for s in app.selectbox if s.label == "Select the date column").value
        == "FECHA"
    )
    assert len(app.session_state["df"]) == 96
    assert isinstance(app.session_state["df"].index, pd.DatetimeIndex)


def test_other_sections_use_the_load_data_dataset_and_follow_its_changes(monkeypatch):
    monkeypatch.setattr(sys, "platform", "emscripten")
    app = loaded_app(monthly_frame())
    app.run()
    app.sidebar.radio[0].set_value("Time Series Visualization")
    app.run()
    assert not app.exception and len(app.session_state["df"]) == 96
    # A cleaning step on the Load data page (a new data_version) reaches this page.
    app.session_state["filtered_df"] = monthly_frame().head(50)
    app.session_state["data_version"] = 2
    app.run()
    assert not app.exception and len(app.session_state["df"]) == 50


def time_series_or_home():
    """Time Series, or another page (its widgets are then gone, as after a visit to Home)."""
    import streamlit as st

    from edalens.views.time_series import time_series_analysis

    if st.session_state.get("on_home"):
        st.write("Home")
    else:
        time_series_analysis()


def test_data_read_on_this_page_outlives_a_visit_to_home(monkeypatch):
    import requests

    class Response:
        content = monthly_csv(years=3)  # 36 months; Home has 96.

        def raise_for_status(self):
            pass

    monkeypatch.setattr(requests, "get", lambda *args, **kwargs: Response())
    monkeypatch.setattr(sys, "platform", "emscripten")
    app = AppTest.from_function(time_series_or_home, default_timeout=60)
    app.session_state["filtered_df"] = monthly_frame()
    app.session_state["data_loaded"] = True
    app.session_state["data_version"] = 1
    app.run()
    assert len(app.session_state["df"]) == 96  # Home's data by default.
    next(r for r in app.radio if r.label == "Select data source").set_value(
        "GitHub Link"
    ).run()
    app.text_input(key="ts_github_url").input(
        "https://github.com/u/r/blob/main/rain.csv"
    ).run()
    assert not app.exception and len(app.session_state["df"]) == 36

    for section in ("Load Data", "Time Series Visualization"):
        app.session_state["on_home"] = True
        app.run()  # Time Series' widgets are gone now.
        app.session_state["on_home"] = False
        app.run()  # Back on Time Series (its menu opens on Load Data).
        assert len(app.session_state["df"]) == 36
        app.sidebar.radio[0].set_value(section).run()
        assert not app.exception
        assert len(app.session_state["df"]) == 36, section  # Still the GitHub file.
    app.sidebar.radio[0].set_value("Load Data").run()
    source = next(r for r in app.radio if r.label == "Select data source")
    assert source.value == "GitHub Link"
    assert app.text_input(key="ts_github_url").value.endswith("rain.csv")

    # Choosing the Load data page's dataset again brings Home's data back.
    source.set_value(time_series.LOADED_SOURCE).run()
    assert len(app.session_state["df"]) == 96


def test_a_dataset_without_dates_gets_a_message(monkeypatch):
    monkeypatch.setattr(sys, "platform", "emscripten")
    app = loaded_app(pd.DataFrame({"tip": [1.0, 2.5], "day": ["Sun", "Sat"]}))
    app.run()
    assert not app.exception and "df" not in app.session_state
    assert any("no date column" in w.value for w in app.warning)
    app.sidebar.radio[0].set_value("Forecasting")
    app.run()
    assert any("no date column" in i.value for i in app.info)


def three_series() -> pd.DataFrame:
    """Daily a (rising 0.05/day), b (falling 0.02/day), c (seasonal); a 30-day gap; a spike in a."""
    import numpy as np

    rng = np.random.default_rng(0)
    dates = pd.date_range("2021-01-01", periods=400, freq="D")
    t = np.arange(400)
    frame = pd.DataFrame(
        {
            "a": 10 + 0.05 * t + rng.normal(0, 1, 400),
            "b": 50 - 0.02 * t + rng.normal(0, 2, 400),
            "c": 5 + np.sin(t / 20) + rng.normal(0, 0.3, 400),
        },
        index=pd.DatetimeIndex(dates, name="date"),
    )
    frame.iloc[50, 0] = 40
    keep = np.ones(400, bool)
    keep[100:130] = False
    return frame[keep]


def multi_app(monkeypatch, section: str, window: int = 0) -> AppTest:
    monkeypatch.setattr(sys, "platform", "emscripten")
    app = AppTest.from_function(time_series_page, default_timeout=120)
    app.session_state["df"] = three_series()
    app.run()
    app.sidebar.radio[0].set_value(section)
    app.run()
    next(c for c in app.sidebar.checkbox if c.label.startswith("🔢")).check()
    app.run()
    app.sidebar.multiselect(key="multi_var_select").set_value(["a", "b", "c"])
    app.sidebar.number_input[0].set_value(window)
    app.run()
    assert not app.exception
    return app


def chart_data(app) -> list:
    return json.loads(app.get("plotly_chart")[-1].proto.spec)["data"]


def test_anomalies_use_unsmoothed_values_and_name_each_variable(monkeypatch):
    app = multi_app(monkeypatch, "Anomaly Detection", window=7)
    marks = {t["name"]: t for t in chart_data(app) if t["name"].endswith("anomalies")}
    assert (
        set(marks) <= {"a anomalies", "b anomalies", "c anomalies"}
        and "a anomalies" in marks
    )
    # The spike survives: a rolling mean would have flattened it.
    assert "2021-02-20" in [x[:10] for x in marks["a anomalies"]["x"]]
    assert {
        t["name"] for t in chart_data(app) if not t["name"].endswith("anomalies")
    } == {"a", "b", "c"}


def test_joint_anomalies_mark_the_same_dates_in_every_variable(monkeypatch):
    app = multi_app(monkeypatch, "Anomaly Detection")
    app.radio(key="ts_anomaly_mode").set_value("Jointly (all variables together)")
    app.run()
    assert not app.exception
    marks = [t for t in chart_data(app) if t["name"].endswith("anomalies")]
    assert len(marks) == 3 and len({tuple(t["x"]) for t in marks}) == 1
    assert any("together" in c.value for c in app.caption)


def show_as(app):
    return next(r for r in app.radio if r.label == "Show as")


SECTIONS_WITH_LAYOUT = [
    "Time Series Visualization",
    "Anomaly Detection",
    "Forecasting",
    "Changepoint Analysis",
    "Trend Analysis",
]


@pytest.mark.parametrize("section", SECTIONS_WITH_LAYOUT)
def test_every_section_offers_tabs_panels_and_one_chart(monkeypatch, section):
    app = multi_app(monkeypatch, section)
    assert show_as(app).options == ["Tabs", "One panel per variable", "One chart"]
    assert (
        show_as(app).value == "One panel per variable"
    )  # The same default everywhere.
    assert len({t.get("yaxis", "y") for t in chart_data(app)}) == 3
    show_as(app).set_value("One chart")
    app.run()
    assert not app.exception and {t.get("yaxis", "y") for t in chart_data(app)} == {"y"}
    show_as(app).set_value("Tabs")
    app.run()
    assert not app.exception and [t.label for t in app.tabs][-3:] == ["a", "b", "c"]


def test_the_layout_choice_carries_over_between_sections(monkeypatch):
    app = multi_app(monkeypatch, "Trend Analysis")
    show_as(app).set_value("One chart")
    app.run()
    app.sidebar.radio[0].set_value("Anomaly Detection")
    app.run()
    assert show_as(app).value == "One chart"


def test_decomposition_shows_every_variable_in_tabs(monkeypatch):
    app = multi_app(monkeypatch, "Decomposition & ACF/PACF")
    assert [t.label for t in app.tabs] == ["a", "b", "c"]


def test_trend_slopes_follow_time_despite_gaps(monkeypatch):
    app = multi_app(monkeypatch, "Trend Analysis", window=7)
    table = app.dataframe[0].value.set_index("Variable")
    assert table.loc["a", "Slope per day"] == pytest.approx(0.05, abs=0.006)
    assert table.loc["b", "Slope per day"] == pytest.approx(-0.02, abs=0.006)
    assert table.loc["a", "p-value (slope)"] < 0.001
    names = [t["name"] for t in chart_data(app)]
    assert names.count("a linear trend") == 1 and "a (rolling 7)" in names


def test_single_variable_trend_with_rolling_window(monkeypatch):
    monkeypatch.setattr(sys, "platform", "emscripten")
    app = AppTest.from_function(time_series_page, default_timeout=60)
    app.session_state["df"] = three_series()
    app.run()
    app.sidebar.radio[0].set_value("Trend Analysis")
    app.run()
    app.sidebar.number_input[0].set_value(7)
    app.run()
    assert not app.exception  # Once failed: the rolling window's NaNs reached the fit.
    assert app.dataframe[0].value.loc[0, "n"] == 370


def test_local_level_stops_flagging_the_ends_of_a_trend(monkeypatch):
    def a_dates(app):
        marks = next(t for t in chart_data(app) if t["name"] == "a anomalies")
        return pd.to_datetime(marks["x"])

    app = multi_app(monkeypatch, "Anomaly Detection")
    first, last = three_series().index[[20, -20]]
    on = a_dates(app)  # Judged against the local level (the default).
    assert pd.Timestamp("2021-02-20") in on
    app.checkbox(key="ts_anomaly_relative").uncheck()
    app.run()
    off = a_dates(app)
    ends = lambda dates: ((dates < first) | (dates > last)).sum()  # noqa: E731
    assert ends(off) > 2 * ends(on)


def bands(app) -> dict:
    """Each band's visibility: True when shown, "legendonly" when only in the legend."""
    return {
        t["name"]: t.get("visible", True)
        for t in chart_data(app)
        if t["name"].endswith("±1 SD")
    }


def test_the_sd_band_shows_with_its_own_legend_entry(monkeypatch):
    monkeypatch.setattr(sys, "platform", "emscripten")
    app = AppTest.from_function(time_series_page, default_timeout=60)
    app.session_state["df"] = three_series()
    app.run()
    app.sidebar.radio[0].set_value("Time Series Visualization")
    app.run()
    assert bands(app) == {"a ±1 SD": True}  # A legend click hides it.
    groups = {t["name"]: t["legendgroup"] for t in chart_data(app)}
    assert groups["a ±1 SD"] != groups["a"]  # So it toggles on its own.


@pytest.mark.parametrize("layout", ["One panel per variable", "One chart"])
def test_every_variable_gets_its_sd_band(monkeypatch, layout):
    app = multi_app(monkeypatch, "Time Series Visualization")
    show_as(app).set_value(layout)
    app.run()
    assert not app.exception
    assert bands(app) == {"a ±1 SD": True, "b ±1 SD": True, "c ±1 SD": True}


def test_one_checkbox_hides_every_band_but_keeps_them_in_the_legend(monkeypatch):
    app = multi_app(monkeypatch, "Time Series Visualization")
    app.checkbox(key="ts_sd_bands").uncheck()
    app.run()
    assert not app.exception
    assert bands(app) == {
        "a ±1 SD": "legendonly",
        "b ±1 SD": "legendonly",
        "c ±1 SD": "legendonly",
    }


def test_calendar_heatmap_takes_one_variable_and_keeps_the_selection_for_later(
    monkeypatch,
):
    app = multi_app(monkeypatch, "Trend Analysis")
    app.sidebar.radio[0].set_value("Calendar Heatmap")
    app.run()
    assert not app.exception
    box = next(c for c in app.sidebar.checkbox if c.label.startswith("🔢"))
    assert box.disabled and box.value  # Greyed, its choice kept.
    assert not app.sidebar.multiselect
    assert app.sidebar.selectbox[0].value == "a"  # The first of the chosen variables.
    app.sidebar.radio[0].set_value("Trend Analysis")
    app.run()
    assert app.sidebar.multiselect(key="multi_var_select").value == ["a", "b", "c"]


def test_trend_can_remove_seasonality_and_says_so(monkeypatch):
    app = multi_app(monkeypatch, "Trend Analysis")
    app.multiselect(key="trend_seasonality").set_value(["Day of week"])
    app.run()
    assert not app.exception
    table = app.dataframe[0].value.set_index("Variable")
    assert table.loc["a", "Seasonality removed"] == "day of the week"
    names = [t["name"] for t in chart_data(app)]
    assert "a (seasonality removed)" in names
