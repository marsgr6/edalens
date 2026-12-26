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
    assert len(line.table("summary")) == 7
    assert [t.name for t in line.figure().data] == [
        "Median",
        "Median ±1 SD",
        "Median ±1 SD",
    ]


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
    )  # A line and two dashed ±1 SD lines per variable.
    summary = line.table("summary")
    assert list(summary.columns) == [
        "variable",
        "profile",
        "value",
        "std",
        "avg min",
        "avg max",
    ]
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


@pytest.mark.parametrize("method", ["statsmodels", "prophet"])
def test_decomposition_uses_the_chosen_frequency(method):
    index = pd.date_range("2018-01-01", "2021-12-31 23:00", freq="h")
    hourly = pd.DataFrame(
        {
            "a": 20 + 5 * np.cos(2 * np.pi * (index.month - 1) / 12) + index.hour / 10,
            "b": np.arange(len(index), dtype=float),
        },
        index=index,
    )
    hourly.iloc[100:130] = np.nan  # A gap of hours does not stop the monthly means.
    s = ts.prepare(hourly, variables="a", freq="monthly")
    r = ts.decompose(s, method=method)
    components = r.table("components")
    assert list(components.index) == list(s.data.index) and len(components) == 48
    if method == "statsmodels":
        assert components["observed"].tolist() == s.data["a"].tolist()
        assert components["seasonal"].idxmax().month == 1
        assert components["seasonal"].idxmin().month == 7
        assert r.table("correlogram").loc[12, "ACF"] > 0.5
    # A variable that was not prepared is summarized in the same way.
    other = ts.decompose(s, variable="b", method=method).table("components")
    assert len(other) == 48


def daily_cycle(freq="h", start="2019-01-01", end="2023-12-31 23:00") -> pd.Series:
    """A level of 100 with a yearly and a daily cycle, and no trend."""
    index = pd.date_range(start, end, freq=freq)
    yearly = 8 * np.cos(2 * np.pi * index.dayofyear / 365.25)
    daily = 3 * np.sin(2 * np.pi * index.hour / 24)
    noise = np.random.default_rng(0).normal(0, 0.5, len(index))
    return pd.Series(100 + yearly + daily + noise, index=index, name="v")


@pytest.mark.parametrize("lite", [False, True])
@pytest.mark.parametrize(
    "freq, cycles",
    [
        ("daily", ["yearly", "weekly"]),
        ("weekly", ["yearly"]),
        ("monthly", ["yearly"]),
        ("quarterly", ["yearly"]),
        ("yearly", []),
    ],
)
def test_prophet_trend_keeps_the_level_at_every_frequency(
    freq, cycles, lite, monkeypatch
):
    if lite:  # The numpy version, used where Prophet is not installed.
        from edalens.utils.prophet_lite import LiteProphet

        monkeypatch.setattr("edalens.ts._prophet", lambda result: LiteProphet)
    r = ts.decompose(daily_cycle(), freq=freq, method="prophet")
    components = r.table("components")
    assert list(components.columns) == ["trend", *cycles]
    assert components["trend"].between(97, 103).all(), components["trend"].describe()
    assert len(r.figure("decomposition").data) == 1 + len(cycles)
    assert "seasonality_skipped" in [n.code for n in r.notes]


@pytest.mark.parametrize("method", ["statsmodels", "prophet"])
def test_decomposition_of_too_few_values_says_so(method):
    short = daily_cycle("D", end="2019-09-30")
    r = ts.decompose(short, freq="yearly", method=method)
    assert "acf_pacf" not in r.figures
    assert "correlogram_failed" in [n.code for n in r.notes]


def test_decomposition_explains_the_empty_periods_and_the_smoothing():
    gap = daily_cycle("D")
    gap.loc["2020-02-01":"2020-02-29"] = np.nan
    r = ts.decompose(gap, freq="monthly", smooth=3)
    notes = {n.code: n.text for n in r.notes}
    assert "1 of the 60 dates have no value" in notes["decomposition_failed"]
    assert "unsmoothed" in notes and "acf_pacf" in r.figures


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


def _band_halves(figure):
    """Each band's half-width per date, read back from its outline (gaps dropped)."""
    band = next(t for t in figure.data if t.name.endswith("±1 SD"))
    line = next(t for t in figure.data if not t.name.endswith("±1 SD"))
    upper = {}
    for x, y in zip(band.x, band.y):
        if x is not None and x not in upper:
            upper[x] = y
    return pd.Series(
        {x: upper[x] - v for x, v in zip(line.x, line.y) if x in upper}
    ), band


def test_a_summarized_band_is_the_spread_inside_each_period():
    index = pd.date_range("2024-01-01", periods=24 * 14, freq="h")
    values = np.where(index.day <= 7, 10 + np.tile([-1.0, 1.0], len(index) // 2), 10.0)
    values = values + np.where(index.day > 7, np.tile([-5.0, 5.0], len(index) // 2), 0)
    frame = pd.DataFrame({"date": index, "a": values})
    halves, _ = _band_halves(ts.plot(frame, date="date", freq="daily").figure())
    expected = frame.set_index("date")["a"].resample("D").std()
    assert np.allclose(
        halves.to_numpy(), expected.to_numpy()
    )  # Not the spread between days.


def test_a_band_breaks_at_missing_periods_instead_of_bridging_them():
    index = pd.date_range("2024-01-01", periods=24 * 20, freq="h")
    frame = pd.DataFrame({"date": index, "a": np.arange(len(index)) % 5.0})
    frame = frame[
        (frame.date.dt.day < 8) | (frame.date.dt.day > 12)
    ]  # Five days missing.
    _, band = _band_halves(ts.plot(frame, date="date", freq="daily").figure())
    assert list(band.x).count(None) == 1  # Two shapes, apart.


def test_profiles_spread_is_sd_or_avg_min_max_as_dashed_lines_or_a_band():
    s = ts.prepare(three_series(), variables=["a", "b"])

    def draw(**kwargs):
        return ts.profiles(s, unit="weekday", kind="line", layout="overlay", **kwargs)

    def names(r):
        return [t.name for t in r.figure().data]

    sd = draw()  # The default: ±1 SD as dashed lines.
    assert names(sd)[:3] == ["a", "a ±1 SD", "a ±1 SD"]
    assert sd.figure().data[1].line.dash == "dash"
    # Each spread goes with its variable's legend entry (a click hides both).
    assert [t.legendgroup for t in sd.figure().data] == ["a"] * 3 + ["b"] * 3
    assert [t.showlegend for t in sd.figure().data] == [None, False, False] * 2
    assert "±1 SD dashed" in sd.figure().layout.title.text
    minmax = draw(spread="minmax")
    summary = minmax.table("summary").query("variable == 'a'")
    dashed = [t for t in minmax.figure().data if t.name == "a avg min and avg max"]
    assert [list(t.y) for t in dashed] == [
        list(summary["avg min"]),
        list(summary["avg max"]),
    ]
    band = draw(spread="minmax", spread_style="band")
    assert names(band) == ["a avg min and avg max", "a", "b avg min and avg max", "b"]
    assert band.figure().data[0].fill == "toself"
    assert max(band.figure().data[0].y) == summary["avg max"].max()
    assert names(draw(spread="sd", spread_style="band"))[:2] == ["a ±1 SD", "a"]
    assert names(draw(spread=None)) == ["a", "b"]
    with pytest.raises(EDALensError):
        draw(spread="range")
    with pytest.raises(EDALensError):
        draw(spread_style="dots")


def test_heatmap_profiles_draw_a_row_per_variable_each_with_its_own_scale():
    s = ts.prepare(three_series(), variables=["a", "b", "c"])
    r = ts.heatmap_profiles(s, profile="monthly")
    heatmaps = [t for t in r.figure().data if t.type == "heatmap"]
    assert [t.name for t in heatmaps] == ["a", "b", "c"]
    assert [t.yaxis for t in heatmaps] == ["y", "y2", "y3"]  # One row each.
    assert len({t.coloraxis for t in heatmaps}) == 3
    assert list(r.table("matrix").index.get_level_values("variable").unique()) == [
        "a",
        "b",
        "c",
    ]
    one = ts.heatmap_profiles(s, profile="yearly", variable="b")
    assert [t.type for t in one.figure().data] == ["heatmap"] and one.params[
        "variable"
    ] == "b"


def test_trend_draws_the_chosen_trends_and_lowess_follows_a_bend():
    dates = pd.date_range("2020-01-01", periods=200, freq="D")
    bend = np.where(
        np.arange(200) < 100, 0.0, np.arange(200) - 100.0
    )  # Flat, then rising.
    frame = pd.DataFrame({"date": dates, "v": bend})
    r = ts.trend(frame, date="date", trends=["lowess", "linear"], lowess_frac=0.2)
    names = [t.name for t in r.figure().data]
    assert names == ["v", "v linear trend", "v LOWESS trend"]  # Fixed order.
    table = r.table("summary")
    assert "R² (quadratic)" not in table and table.loc[0, "R² (LOWESS)"] > 0.99
    assert table.loc[0, "R² (LOWESS)"] > table.loc[0, "R² (linear)"]
    assert r.params["trends"] == ("linear", "lowess")
    with pytest.raises(EDALensError, match="at least one trend"):
        ts.trend(frame, date="date", trends=[])
    with pytest.raises(EDALensError):
        ts.trend(frame, date="date", trends="cubic")


def test_avg_min_max_average_each_days_extremes_so_one_spike_barely_moves_them():
    index = pd.date_range("2024-01-01", periods=24 * 28, freq="h")
    values = np.tile(np.r_[np.zeros(12), np.ones(12) * 10.0], 28)  # Each day: 0 to 10.
    values[30] = 1000.0  # One spike, on a Tuesday.
    frame = pd.DataFrame({"date": index, "v": values})
    weekday = ts.profiles(
        frame, date="date", unit="weekday", kind="line", spread="minmax"
    )
    summary = weekday.table("summary")
    assert summary["avg min"].tolist() == [0.0] * 7
    assert summary.loc[1, "avg max"] == pytest.approx(
        (1000 + 3 * 10) / 4
    )  # 4 Tuesdays.
    assert summary.drop(index=1)["avg max"].tolist() == [10.0] * 6
    assert "each day" in weekday.notes[0].text
    hourly = ts.profiles(frame, date="date", unit="hour", kind="line", spread="minmax")
    assert "each week" in hourly.notes[0].text  # One reading per day at each hour.
    assert hourly.table("summary").loc[6, "avg max"] == pytest.approx(
        (1000 + 3 * 0) / 4
    )


# -- series that end (or start) at different dates ---------------------------------------------
def uneven() -> pd.DataFrame:
    """a covers the whole year; b stops reporting after March; c starts in July."""
    frame = three_series().loc["2021-01-01":"2021-12-31"].copy()
    frame.loc["2021-04-01":, "b"] = np.nan
    frame.loc[:"2021-06-30", "c"] = np.nan
    return frame


def test_the_dates_run_from_the_first_to_the_last_value_of_the_chosen_variables():
    b = ts.prepare(uneven(), variables="b")
    assert (b.data.index.min(), b.data.index.max()) == (
        pd.Timestamp("2021-01-01"),
        pd.Timestamp("2021-03-31"),
    )
    c = ts.prepare(uneven(), variables="c", freq="monthly")
    assert c.data.index.min() == pd.Timestamp("2021-07-31")
    both = ts.prepare(uneven(), variables=["b", "c"])  # From b's start to c's end.
    assert (both.data.index.min(), both.data.index.max()) == (
        pd.Timestamp("2021-01-01"),
        pd.Timestamp("2021-12-31"),
    )


def test_a_summed_period_with_no_values_stays_empty_not_zero():
    s = ts.prepare(uneven(), variables=["a", "b"], freq="monthly", agg="sum")
    assert s.data["b"].loc["2021-04-30":].isna().all()
    assert s.data["a"].notna().all()


def test_changepoints_use_only_each_variables_own_dates_and_fill_nothing():
    r = ts.changepoints(
        uneven(), variables=["a", "b"], freq="weekly", mode="fixed", n=2
    )
    b_end = ts.prepare(uneven(), variables="b", freq="weekly").data.index.max()
    ends = {t.name: pd.Timestamp(max(t.x)) for t in r.figure().data}
    # b and its trend stop where b's values stop: no last value carried to a's end.
    assert ends["b"] == ends["b trend"] == b_end < ends["a"]
    dates = r.table("changepoints").query("Variable == 'b'")["Date"]
    assert (dates <= b_end).all()


def test_prophet_decomposition_covers_only_the_variables_dates():
    r = ts.decompose(uneven(), variables="b", method="prophet")
    assert r.table("components").index.max() == pd.Timestamp("2021-03-31")


def seasonal_hourly() -> pd.DataFrame:
    """Hourly, Jan 2021 to Jun 2022 with no trend: a yearly cycle (high in January) and a
    daily one. Starting high and ending low, the raw series looks like it falls."""
    index = pd.date_range("2021-01-01", "2022-06-30 23:00", freq="h")
    yearly = 10 * np.cos(2 * np.pi * (index.dayofyear - 1) / 365.25)
    daily = 3 * np.sin(2 * np.pi * index.hour / 24)
    noise = np.random.default_rng(1).normal(0, 1, len(index))
    return pd.DataFrame({"v": 20 + yearly + daily + noise}, index=index.rename("date"))


def test_removing_the_seasons_takes_away_a_trend_they_faked():
    raw = ts.trend(seasonal_hourly()).table("summary")
    assert raw.loc[0, "Slope per year"] < -1.5  # The months make it look like it falls.
    r = ts.trend(seasonal_hourly(), seasonality=["hour", "month"])
    table = r.table("summary")
    assert abs(table.loc[0, "Slope per year"]) < 1
    assert (
        table.loc[0, "Seasonality removed"] == "month, hour of the day"
    )  # Fixed order.
    assert r.params["seasonality"] == ("month", "hour")
    # The chart shows the adjusted series, at the same level, without the swings.
    fits = r.values["fits"]["v"]
    assert fits["observed"].mean() == pytest.approx(seasonal_hourly()["v"].mean())
    assert fits["observed"].std() < 0.3 * seasonal_hourly()["v"].std()
    assert r.figure().data[0].name == "v (seasonality removed)"
    assert "seasonality removed" in r.figure().layout.title.text


def test_a_cycle_the_data_cannot_show_is_skipped_with_a_note():
    daily = three_series().loc[:"2021-08-31"]  # Daily, eight months.
    r = ts.trend(daily, variables=["a", "b"], seasonality=["month", "weekday", "hour"])
    table = r.table("summary").set_index("Variable")
    assert table.loc["a", "Seasonality removed"] == "day of the week"
    notes = [n.text for n in r.notes if n.code == "seasonality_skipped"]
    assert len(notes) == 2 and all("a, b" in n for n in notes)
    assert any("month" in n and "a year" in n for n in notes)
    assert any("hour of the day" in n for n in notes)
    # Nothing could be removed: the chart and table say so plainly.
    monthly = ts.trend(three_series(), freq="Monthly", seasonality="hour")
    assert monthly.table("summary").loc[0, "Seasonality removed"] == "none"
    assert monthly.figure().data[0].name == "a"
    with pytest.raises(EDALensError):
        ts.trend(daily, seasonality="season")


def test_gaps_stay_empty_when_the_seasons_are_removed():
    from edalens.utils.forecasting import remove_seasonality

    values = seasonal_hourly()["v"]
    values.iloc[100:200] = np.nan
    adjusted, removed, skipped = remove_seasonality(values, ("month", "hour"))
    assert (
        adjusted.iloc[100:200].isna().all()
        and adjusted.notna().sum() == values.notna().sum()
    )
    assert removed == ["month", "hour"] and not skipped


def _calendar_scale(**options):
    dates = pd.date_range("2023-01-01", periods=300)
    values = np.arange(300.0) - 100
    values[20] = np.nan
    frame = pd.DataFrame({"d": dates, "v": values})
    fig = ts.calendar(frame, date="d", **options).figure()
    heat = next(t for t in fig.data if t.type == "heatmap")
    return [color for _, color in heat.colorscale]


def test_daily_calendar_takes_a_colour_map():
    greens = _calendar_scale()
    assert "#39d353" in greens and "aliceblue" in greens
    viridis = _calendar_scale(colorscale="Viridis")
    assert viridis[0] == "#d9d9d9"  # Missing days.
    assert viridis[-1] == "rgb(253, 231, 37)"
    assert "#161b22" not in viridis  # Negative values keep their own colours.
    assert _calendar_scale(colorscale="Blues") != viridis


def test_calendar_refuses_an_unknown_colour_map():
    with pytest.raises(EDALensError, match="Unknown colorscale"):
        _calendar_scale(colorscale="nope")


def test_heatmap_profiles_take_a_colour_map_for_every_variable():
    s = ts.prepare(three_series(), variables=["a", "b"])
    both = ts.heatmap_profiles(s, colorscale="Blues").figure().layout
    one = ts.heatmap_profiles(s, colorscale="Blues", variable="a").figure().layout
    default = ts.heatmap_profiles(s).figure().layout
    blues = both.coloraxis.colorscale
    assert blues == both.coloraxis2.colorscale == one.coloraxis.colorscale
    assert blues != default.coloraxis.colorscale


@pytest.mark.parametrize(
    "tool, options",
    [("heatmap_profiles", {}), ("calendar", {"kind": "hourly"})],
)
def test_heatmaps_refuse_an_unknown_colour_map(tool, options):
    s = ts.prepare(three_series(), variables="a")
    with pytest.raises(EDALensError, match="Unknown colorscale"):
        getattr(ts, tool)(s, colorscale="nope", **options)


@pytest.mark.parametrize("tool", ["profiles", "heatmap_profiles"])
def test_profiles_use_the_original_rows_and_say_so(tool):
    draw = getattr(ts, tool)
    plain = ts.prepare(three_series(), variables="a")
    weekly = ts.prepare(three_series(), variables="a", freq="weekly", smooth=3)
    table = list(draw(plain).tables)[0]
    pd.testing.assert_frame_equal(draw(plain).table(table), draw(weekly).table(table))
    assert not [n for n in draw(plain).notes if n.code == "raw_rows"]
    (note,) = [n for n in draw(weekly).notes if n.code == "raw_rows"]
    assert "freq='weekly' and smooth=3" in note.text
