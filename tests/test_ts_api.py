"""edalens.ts: the Time Series tools as plain functions (no Streamlit)."""

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import edalens.ts as ts
from edalens.result import EDALensError, Note, Result


def three_series() -> pd.DataFrame:
    """Daily a (rising 0.05/day), b (falling 0.02/day), c (seasonal); a 30-day gap; a spike in a."""
    rng = np.random.default_rng(0)
    dates = pd.date_range("2021-01-01", periods=400, freq="D")
    t = np.arange(400)
    frame = pd.DataFrame(
        {
            "a": 10 + 0.05 * t + rng.normal(0, 1, 400),
            "b": 50 - 0.02 * t + rng.normal(0, 2, 400),
            "c": 5 + np.sin(t / 20) + rng.normal(0, 0.3, 400),
            "label": list("xy") * 200,
        },
        index=pd.DatetimeIndex(dates, name="date"),
    )
    frame.iloc[50, 0] = 40
    keep = np.ones(400, bool)
    keep[100:130] = False
    return frame[keep]


@pytest.fixture(autouse=True)
def lite_prophet(monkeypatch):
    monkeypatch.setenv("EDALENS_PROPHET", "lite")  # Fast and always available.


# -- prepare ---------------------------------------------------------------------------------
def test_a_date_column_an_index_and_a_series_give_the_same_series():
    frame = three_series()
    by_index = ts.prepare(frame, variables="a")
    by_column = ts.prepare(frame.reset_index(), date="date", variables="a")
    by_series = ts.prepare(frame["a"])
    for s in (by_column, by_series):
        pd.testing.assert_series_equal(
            s.data["a"], by_index.data["a"], check_names=False, check_freq=False
        )
    assert by_column.variables == ("a",) and by_series.variables == ("a",)


def test_the_first_date_column_and_first_numeric_column_are_the_defaults():
    frame = three_series().reset_index()
    s = ts.prepare(frame)
    assert s.variables == ("a",) and isinstance(s.raw.index, pd.DatetimeIndex)


def test_unparseable_dates_are_dropped_with_a_warning():
    frame = pd.DataFrame(
        {
            "when": ["2021-01-01", "2021-01-02", "not a date", "2021-01-04"],
            "v": [1, 2, 3, 4],
        }
    )
    s = ts.prepare(frame, date="when")
    assert len(s.data) == 3
    assert [n.code for n in s.notes] == ["invalid_dates"] and s.notes[
        0
    ].level == "warning"


def test_day_first_dates_are_guessed_and_the_other_order_is_suggested():
    frame = pd.DataFrame(
        {"when": ["13/01/2020", "14/01/2020", "15/02/2020"], "v": [1.0, 2.0, 3.0]}
    )
    assert ts.prepare(frame, date="when").raw.index[0] == pd.Timestamp("2020-01-13")
    ambiguous_first = pd.concat(
        [pd.DataFrame({"when": ["01/02/2020"], "v": [4.0]}), frame]
    )
    forced = ts.prepare(ambiguous_first, date="when", dayfirst=False)
    assert {"invalid_dates", "other_order"} <= {n.code for n in forced.notes}


def test_repeated_dates_add_a_note_and_aggregate_with_a_frequency():
    frame = pd.DataFrame(
        {"when": ["2021-01-01", "2021-01-01", "2021-01-02"], "v": [1.0, 3.0, 5.0]}
    )
    s = ts.prepare(frame, date="when")
    assert "duplicate_dates" in [n.code for n in s.notes]
    assert ts.prepare(frame, date="when", freq="daily").data["v"].tolist() == [2.0, 5.0]
    assert ts.prepare(frame, date="when", freq="daily", agg="sum").data[
        "v"
    ].tolist() == [4.0, 5.0]


def test_smoothing_changes_what_is_plotted_but_not_the_data():
    s = ts.prepare(three_series(), variables="a", smooth=3)
    raw = ts.prepare(three_series(), variables="a")
    pd.testing.assert_frame_equal(s.data, raw.data)
    assert s.smoothed["a"].isna().sum() == 2 and not s.smoothed["a"].equals(s.data["a"])


@pytest.mark.parametrize(
    "kwargs, message",
    [
        (dict(variables="label"), "not numeric"),
        (dict(variables="nope"), "No column 'nope'"),
        (dict(freq="fortnightly"), "Unknown freq"),
        (dict(agg="median"), "Unknown agg"),
    ],
)
def test_bad_options_explain_themselves(kwargs, message):
    with pytest.raises(EDALensError, match=message):
        ts.prepare(three_series(), **kwargs)


def test_data_without_dates_is_refused():
    with pytest.raises(EDALensError, match="no column whose values read as dates"):
        ts.prepare(pd.DataFrame({"v": [1, 2, 3], "w": ["a", "b", "c"]}))


def test_with_options_reuses_the_parsed_dates(monkeypatch):
    s = ts.prepare(three_series().reset_index(), date="date", variables=["a", "b"])
    calls = []
    monkeypatch.setattr(ts, "parse_dates", lambda *a, **k: calls.append(1))
    monthly = s.with_options(freq="monthly")
    assert not calls and monthly.freq == "monthly" and monthly.variables == ("a", "b")
    assert s.select("c").variables == ("c",)


def test_tools_take_a_dataframe_with_prepare_options():
    r = ts.trend(
        three_series().reset_index(), date="date", variables="a", freq="monthly"
    )
    assert (
        r.params["freq"] == "monthly" and r.table("summary").loc[0, "Variable"] == "a"
    )


# -- Tools: the contract -----------------------------------------------------------------
TOOLS = [
    ("plot", {}),
    ("decompose", {}),
    ("decompose", {"method": "prophet"}),
    ("anomalies", {}),
    ("profiles", {}),
    ("calendar", {}),
    ("heatmap_profiles", {}),
    ("forecast", {"method": "ets"}),
    ("forecast", {}),
    ("changepoints", {}),
    ("trend", {}),
]


@pytest.mark.parametrize(
    "name, kwargs", TOOLS, ids=[f"{n}-{k}" if k else n for n, k in TOOLS]
)
def test_every_tool_returns_a_result_that_renders(name, kwargs):
    s = ts.prepare(three_series(), variables=["a", "b"])
    result = getattr(ts, name)(s, **kwargs)
    assert isinstance(result, Result) and result.tool == f"ts.{name}"
    assert result.figures and all(
        hasattr(f, "to_plotly_json") for f in result.figures.values()
    )
    assert {"variables", "freq", "agg", "smooth"} <= set(result.params)
    assert all(isinstance(n, Note) for n in result.notes)
    page = result.to_html(embed_plotly=False)
    assert page.count("plotly-graph-div") >= len(result.figures)
    report = result.to_report()
    assert len(report.items) == len(result.figures) + len(result.tables)


def test_unknown_choices_and_options_are_refused():
    s = ts.prepare(three_series(), variables="a")
    with pytest.raises(EDALensError, match="Unknown layout"):
        ts.plot(s, layout="grid")
    with pytest.raises(TypeError, match="Unknown option"):
        ts.plot(s, colour="red")
    with pytest.raises(EDALensError, match="already indexed"):
        ts.plot(s, date="date")


def test_the_tools_do_not_import_streamlit():
    code = (
        "import sys, os; os.environ['EDALENS_PROPHET'] = 'lite'\n"
        "import pandas as pd, numpy as np, edalens.ts as ts\n"
        "s = ts.prepare(pd.Series(np.arange(60.0), index=pd.date_range('2020', periods=60)))\n"
        "ts.plot(s); ts.decompose(s, period=7); ts.forecast(s, method='ets')\n"
        "assert 'streamlit' not in sys.modules, 'streamlit'\n"
        "assert 'matplotlib.pyplot' not in sys.modules, 'matplotlib'\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]


# -- Tools: behaviour --------------------------------------------------------------------
def test_layouts_give_a_figure_per_variable_panels_or_one_chart():
    s = ts.prepare(three_series(), variables=["a", "b", "c"])
    assert list(ts.plot(s, layout="separate").figures) == ["a", "b", "c"]
    panels = ts.plot(s, layout="panels", same_y=True).figure()
    assert {t.yaxis for t in panels.data} == {
        "y",
        "y2",
        "y3",
    } and panels.layout.yaxis2.matches == "y"
    overlay = ts.plot(s, layout="overlay", same_y=True).figure()
    assert {t.yaxis for t in overlay.data} == {"y"}


def test_bands_off_keeps_them_in_the_legend():
    figure = ts.plot(three_series(), variables=["a", "b"], bands=False).figure()
    bands = [t for t in figure.data if t.name.endswith("±1 SD")]
    assert len(bands) == 2 and {t.visible for t in bands} == {"legendonly"}


def test_a_spike_is_flagged_and_the_ends_of_a_trend_are_not():
    s = ts.prepare(three_series(), variables="a")
    local = ts.anomalies(s)
    assert pd.Timestamp("2021-02-20") in local.table("flagged").index
    first, last = three_series().index[[20, -20]]
    ends = lambda r: (
        (r.table("flagged").index < first) | (r.table("flagged").index > last)
    ).sum()  # noqa: E731
    assert ends(ts.anomalies(s, local=False)) > 2 * ends(local)


def test_joint_anomalies_flag_the_same_dates_and_several_variables_get_anomalous_in():
    s = ts.prepare(three_series(), variables=["a", "b"])
    joint = ts.anomalies(s, joint=True)
    flags = joint.values["flags"]
    assert (flags["a"] == flags["b"]).all() and joint.values["joint_count"] > 0
    assert "Anomalous in" not in joint.table("flagged")
    assert "Anomalous in" in ts.anomalies(s).table("flagged")


def test_trend_slopes_follow_time_and_a_short_series_gets_a_note():
    r = ts.trend(three_series(), variables=["a", "b"])
    table = r.table("summary").set_index("Variable")
    assert table.loc["a", "Slope per day"] == pytest.approx(0.05, abs=0.006)
    assert table.loc["b", "Slope per day"] == pytest.approx(-0.02, abs=0.006)
    short = ts.trend(
        pd.Series([1.0, 2.0], index=pd.date_range("2021", periods=2), name="v")
    )
    assert not short.figures and [n.code for n in short.notes] == ["trend_failed"]


def test_forecast_horizon_defaults_by_frequency_with_an_interval():
    r = ts.forecast(three_series(), variables="a", freq="monthly", method="ets")
    assert r.params["horizon"] == 12
    table = r.table("a")
    assert table["forecast"].notna().sum() == 12 and {"lower", "upper"} <= set(
        table.columns
    )
    assert "observations" in r.values["details"]["a"]


def test_prophet_without_the_package_uses_the_browser_version_with_a_note():
    r = ts.forecast(three_series(), variables="a")
    assert "prophet_lite" in [n.code for n in r.notes]


def test_changepoints_fixed_mode_keeps_n_per_variable():
    r = ts.changepoints(three_series(), variables=["a", "b"], mode="fixed", n=3)
    assert r.table("changepoints").groupby("Variable").size().to_dict() == {
        "a": 3,
        "b": 3,
    }


def test_heatmap_profiles_label_only_the_periods_present():
    # Daily data has a single hour and four months: the axis labels must match the columns.
    s = ts.prepare(
        pd.Series(1.0, index=pd.date_range("2021-01-01", "2021-04-30"), name="v")
    )
    hourly = ts.heatmap_profiles(s, profile="hourly").figure()
    assert list(hourly.data[0].x) == ["00:00"]
    monthly = ts.heatmap_profiles(s, profile="monthly").figure()
    assert list(monthly.data[0].x) == ["Jan", "Feb", "Mar", "Apr"]


def test_profiles_box_and_line():
    s = ts.prepare(three_series(), variables="c")
    assert ts.profiles(s, unit="month").figure().data[0].type == "box"
    line = ts.profiles(s, unit="weekday", kind="line", agg="median")
    assert len(line.table("summary")) == 7 and line.figure().data[0].name == "Median"


def test_profiles_draw_every_variable_in_the_chosen_layout():
    s = ts.prepare(three_series(), variables=["a", "b", "c"])
    panels = ts.profiles(s, unit="month")
    assert list(panels.figures) == ["chart"]
    assert [t.name for t in panels.figure().data] == ["a", "b", "c"]
    assert {t.type for t in panels.figure().data} == {"box"}
    tabs = ts.profiles(s, unit="month", layout="separate")
    assert list(tabs.figures) == ["a", "b", "c"]
    line = ts.profiles(s, unit="weekday", kind="line", layout="overlay")
    assert (
        len(line.figure().data) == 9
    )  # A line and two dotted ±1 SD lines per variable.
    summary = line.table("summary")
    assert list(summary.columns) == ["variable", "profile", "value", "std"]
    assert len(summary) == 3 * 7
    one = ts.profiles(s, variable="b")
    assert list(one.figures) == ["profile"] and one.title == "Temporal Profiles of b"


def test_decomposition_has_the_four_components_and_a_correlogram():
    r = ts.decompose(three_series(), variables="c", period=30)
    assert list(r.table("components").columns) == [
        "observed",
        "trend",
        "seasonal",
        "resid",
    ]
    assert r.table("correlogram").loc[0, "ACF"] == pytest.approx(1.0)
    failed = ts.decompose(
        pd.Series(np.arange(10.0), index=pd.date_range("2021", periods=10), name="v"),
        period=12,
    )
    assert "decomposition" not in failed.figures and "decomposition_failed" in [
        n.code for n in failed.notes
    ]


# -- Result --------------------------------------------------------------------------------
def test_result_access_by_name_lists_the_choices():
    r = ts.plot(three_series(), variables=["a", "b"], layout="separate")
    assert r.figure() is r.figure("a")
    with pytest.raises(KeyError, match="choose one of: a, b"):
        r.figure("z")
    with pytest.raises(KeyError, match="no table"):
        r.table()
    assert "ts.plot" in repr(r)


def test_result_saves_as_a_standalone_page(tmp_path):
    path = ts.trend(three_series(), variables="a").save_html(tmp_path / "trend.html")
    text = path.read_text()
    assert (
        text.startswith("<!DOCTYPE html>")
        and "Trend Analysis" in text
        and "Slope per day" in text
    )


def test_note_levels_are_checked():
    with pytest.raises(ValueError):
        Note("error", "x")
