"""Paired comparisons (eda.stats.paired), including weekdays against weekends."""

import io
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest
from scipy import stats as sps
from streamlit.testing.v1 import AppTest

import edalens as eda
from edalens.utils.data_processing import run_operation, set_working_df


def long_frame(n=30, shift=2.0, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.normal(50, 10, n)  # Patients differ a lot; the change is small.
    before, after = base + rng.normal(0, 1, n), base + shift + rng.normal(0, 1, n)
    return pd.DataFrame(
        {
            "score": [*before, *after],
            "when": ["before"] * n + ["after"] * n,
            "who": [f"p{i}" for i in range(n)] * 2,
        }
    )


def hourly_frame(weeks=60, seed=0, weekday=5.0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-06", periods=weeks * 168, freq="h")
    frame = pd.DataFrame({"Date": dates})
    for name, extra in (("a", weekday), ("b", 0.0)):
        slow = np.repeat(rng.normal(0, 2, weeks), 168)
        frame[name] = (
            20 + slow + extra * (dates.dayofweek < 5) + rng.normal(0, 3, len(dates))
        )
    return frame


def by_hand(frame, value, hours, block, repeats=10_000, seed=0):
    """The same analysis in plain pandas and NumPy."""
    series = frame.set_index("Date")[value]
    day = series.resample("D").mean().where(series.resample("D").count() >= hours)
    week, weekend = day.index.to_period("W-SUN"), day.index.day_of_week >= 5
    a = day[~weekend].groupby(week[~weekend]).agg(["mean", "count"])
    b = day[weekend].groupby(week[weekend]).agg(["mean", "count"])
    both = a.join(b, lsuffix="_a", rsuffix="_b")
    both = both[(both["count_a"] >= 4) & (both["count_b"] == 2)]
    d = (both["mean_a"] - both["mean_b"]).to_numpy()
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(d) - block + 1, (repeats, -(-len(d) // block)))
    picked = (starts[..., None] + np.arange(block)).reshape(repeats, -1)[:, : len(d)]
    return d, np.percentile(d[picked].mean(axis=1), [2.5, 97.5])


def test_pairs_match_scipy():
    df = long_frame()
    r = eda.stats.paired(df, "score", "when", "who", levels=("after", "before"))
    wide = df.pivot(index="who", columns="when", values="score")
    expected = sps.ttest_rel(wide["after"], wide["before"])
    row = r.table("summary").iloc[0]
    assert row["Difference"] == pytest.approx((wide["after"] - wide["before"]).mean())
    assert r.values["p_value"] == pytest.approx(expected.pvalue)
    low, high = expected.confidence_interval(0.95)
    assert (row["Lower"], row["Upper"]) == pytest.approx((low, high))
    assert r.values["significant"] is True and "after" in r.values["sentence"]
    # Taking the pairs apart hides the change behind the differences between people.
    assert not eda.stats.compare(df, "score", "when").values["significant"]


def test_the_order_of_the_levels_sets_the_sign():
    df = long_frame()
    one = eda.stats.paired(df, "score", "when", "who", levels=("after", "before"))
    two = eda.stats.paired(df, "score", "when", "who", levels=("before", "after"))
    assert one.values["difference"] == pytest.approx(-two.values["difference"])


def test_rows_without_a_partner_are_left_out_and_counted():
    df = long_frame().iloc[:-3]
    r = eda.stats.paired(df, "score", "when", "who")
    assert r.table("summary").iloc[0]["Pairs"] == 27
    assert "3" in next(n.text for n in r.notes if n.code == "unpaired")


@pytest.mark.parametrize("block", [4, 13])
def test_weekdays_and_weekends_match_the_analysis_by_hand(block):
    frame = hourly_frame()
    gaps = np.random.default_rng(5).random(len(frame)) < 0.15
    frame.loc[gaps, "a"] = np.nan
    r = eda.stats.paired(frame, ["a", "b"], date="Date", min_per_day=18, block=block)
    for value in ("a", "b"):
        d, (low, high) = by_hand(frame, value, 18, block)
        row = r.table("summary").set_index("Variable").loc[value]
        assert row["Pairs"] == len(d)
        assert row["Difference"] == pytest.approx(d.mean())
        assert (row["Lower"], row["Upper"]) == pytest.approx((low, high))
        assert row["Effect size dz"] == pytest.approx(d.mean() / d.std(ddof=1))
    assert set(r.figures) == {"intervals", "differences"}
    assert "Significant" in r.table("summary")


def test_row_order_and_missing_dates_do_not_matter():
    frame = hourly_frame()
    mixed = frame.sample(frac=1, random_state=1)
    mixed.loc[mixed.index[:5], "Date"] = pd.NaT
    clean = mixed.dropna(subset=["Date"])
    a = eda.stats.paired(mixed, "a", date="Date").table("summary")
    b = eda.stats.paired(clean.sort_values("Date"), "a", date="Date").table("summary")
    pd.testing.assert_frame_equal(a, b)


def test_block_intervals_are_wider_for_correlated_differences_and_cover_the_mean():
    rng = np.random.default_rng(3)
    n, covered, runs = 200, {1: 0, 12: 0}, 150
    for _ in range(runs):
        noise = rng.normal(size=n + 50)
        x = np.zeros(n + 50)
        for i in range(1, n + 50):
            x[i] = 0.6 * x[i - 1] + noise[i]
        df = pd.DataFrame(
            {
                "v": [*x[50:], *np.zeros(n)],
                "g": ["x"] * n + ["zero"] * n,
                "t": [*range(n), *range(n)],
            }
        )
        for block in covered:
            row = (
                eda.stats.paired(df, "v", "g", "t", block=block, repeats=400)
                .table("summary")
                .iloc[0]
            )
            covered[block] += row["Lower"] <= 0 <= row["Upper"]
    assert covered[1] / runs < 0.8 < 0.85 < covered[12] / runs


def test_correlated_pairs_are_noted_when_they_are_treated_as_independent():
    x = np.cumsum(np.random.default_rng(0).normal(size=100))
    df = pd.DataFrame(
        {
            "v": [*x, *np.zeros(100)],
            "g": ["a"] * 100 + ["b"] * 100,
            "t": [*range(100)] * 2,
        }
    )
    codes = [n.code for n in eda.stats.paired(df, "v", "g", "t").notes]
    assert "autocorrelated" in codes
    codes = [n.code for n in eda.stats.paired(df, "v", "g", "t", block=10).notes]
    assert "autocorrelated" not in codes


def test_equal_differences_are_not_reported_as_no_difference():
    df = pd.DataFrame(
        {"v": [1, 2, 3, 2, 3, 4], "g": list("aaabbb"), "k": [1, 2, 3] * 2}
    )
    r = eda.stats.paired(df, "v", "g", "k")
    assert r.values["significant"] is None
    assert "could not be computed" in r.values["sentence"]


@pytest.mark.parametrize(
    "kwargs, message",
    [
        (dict(group="when"), "pair"),
        (dict(), "group"),
        (dict(group="when", pair="who", date="Date"), "not both"),
        (dict(group="who", pair="when"), "two"),
        (dict(group="when", pair="who", levels=("before", "never")), "never"),
        (dict(group="when", pair="who", block=31), "block"),
        (dict(group="when", pair="who", block=0), "block"),
        (dict(date="who"), "to_datetime"),
    ],
)
def test_wrong_options_say_what_to_change(kwargs, message):
    with pytest.raises(eda.EDALensError, match=message):
        eda.stats.paired(long_frame().assign(Date="x"), "score", **kwargs)


def test_dates_without_full_weeks_say_so():
    with pytest.raises(eda.EDALensError, match="weeks"):
        eda.stats.paired(hourly_frame(weeks=1), "a", date="Date")
    daily = pd.DataFrame({"Date": pd.date_range("2024-01-01", periods=100), "v": 1.0})
    with pytest.raises(eda.EDALensError, match="min_per_day"):
        eda.stats.paired(daily, "v", date="Date", min_per_day=18)


# -- In the app ----------------------------------------------------------------------------


def page():
    from edalens.views.statistics import statistics

    statistics()


def open_page(frame, name, kind, *operations):
    app = AppTest.from_function(page, default_timeout=60)
    frame = pd.read_csv(io.StringIO(frame.to_csv(index=False)))  # As uploaded.
    app.session_state["df"] = frame
    set_working_df(app.session_state, frame, [])
    app.session_state["last_uploaded_file"] = name
    for operation in operations:
        run_operation(app.session_state, operation)
    app.session_state["stats_section"] = "Compare groups"
    app.session_state["stats_compare_kind"] = kind
    app.run()
    assert not app.exception, app.exception
    return app


def check_code(app, frame, name, tmp_path, monkeypatch):
    """The page's code, run from the raw file, draws the page's charts."""
    frame.to_csv(tmp_path / name, index=False)
    monkeypatch.chdir(tmp_path)
    shown = []
    monkeypatch.setattr(go.Figure, "show", lambda fig, *a, **k: shown.append(fig))
    codes = [c.value for c in app.code if ".figure(" in c.value]
    pages = [json.loads(c.proto.spec) for c in app.get("plotly_chart")]
    assert len(codes) == len(pages) == 2
    for code, drawn in zip(codes, pages):
        assert "eda.clean(" in code and "eda.stats.paired(" in code
        exec(code, {})
        assert json.loads(shown[-1].to_json())["data"] == drawn["data"], code


def test_the_weekday_page_and_its_code(tmp_path, monkeypatch):
    frame = hourly_frame()
    frame["Date"] = frame["Date"].dt.strftime("%d/%m/%Y %H:%M:%S")
    parse = {"type": "to_datetime", "column": "Date", "dayfirst": True}
    app = open_page(frame, "air.csv", "Weekdays and weekends", parse)
    app.number_input(key="stats_paired_min").set_value(18)
    app.multiselect(key="stats_paired_values").set_value(["a", "b"])
    app.run()
    assert not app.exception and not app.warning
    check_code(app, frame, "air.csv", tmp_path, monkeypatch)


def test_the_paired_page_and_its_code(tmp_path, monkeypatch):
    frame = long_frame()
    app = open_page(frame, "trial.csv", "Paired measurements")
    app.selectbox(key="stats_paired_pair").set_value("who")
    app.run()
    assert not app.exception and "significantly higher" in app.success[0].value
    check_code(app, frame, "trial.csv", tmp_path, monkeypatch)


def test_the_page_explains_what_is_missing():
    frame = long_frame()
    app = open_page(frame, "trial.csv", "Weekdays and weekends")
    assert "Parse dates" in app.info[0].value
    app = open_page(frame, "trial.csv", "Paired measurements")
    app.number_input(key="stats_paired_block_False").set_value(40)
    app.selectbox(key="stats_paired_pair").set_value("who")
    app.run()
    assert not app.exception and "block=40" in app.warning[0].value
