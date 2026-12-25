"""Anomalies and changepoints put at known places, and notes on correlated data."""

import time

import numpy as np
import pandas as pd
import pytest

import edalens as eda


def daily(values, name="v"):
    return pd.DataFrame(
        {"Date": pd.date_range("2020-01-01", periods=len(values)), name: values}
    )


@pytest.mark.parametrize("seed", range(5))
def test_isolation_forest_finds_the_planted_anomalies(seed):
    rng = np.random.default_rng(seed)
    t = np.arange(500)
    values = 50 + 0.02 * t + 5 * np.sin(2 * np.pi * t / 90) + rng.normal(0, 1, 500)
    planted = np.sort(rng.choice(np.arange(20, 480), 5, replace=False))
    values[planted] += np.where(rng.random(5) < 0.5, -12, 12)
    r = eda.ts.anomalies(daily(values), date="Date", variables="v", contamination=0.01)
    table = next(iter(r.tables.values()))
    dates = pd.to_datetime(table["Date"] if "Date" in table else table.index)
    assert set(dates) == set(pd.Timestamp("2020-01-01") + pd.to_timedelta(planted, "D"))


def test_prophet_finds_the_planted_change_of_trend():
    rng = np.random.default_rng(0)
    t = np.arange(600)
    values = 10 + 0.1 * t - 0.3 * np.clip(t - 300, 0, None) + rng.normal(0, 1, 600)
    r = eda.ts.changepoints(
        daily(values), date="Date", variables="v", mode="fixed", n=1
    )
    found = pd.to_datetime(next(iter(r.tables.values()))["Date"]).iloc[0]
    assert abs((found - pd.Timestamp("2020-01-01")).days - 300) <= 25


def test_trend_says_when_its_p_value_is_optimistic():
    rng = np.random.default_rng(0)
    walk = eda.ts.trend(
        daily(np.cumsum(rng.normal(size=300))), date="Date", variables="v"
    )
    note = next(n for n in walk.notes if n.code == "autocorrelated")
    assert "p-value" in note.text and "v" in note.text
    noise = eda.ts.trend(daily(rng.normal(size=300)), date="Date", variables="v")
    assert "autocorrelated" not in [n.code for n in noise.notes]


def test_the_correlogram_of_a_long_series_is_quick_and_unchanged():
    n = 200_000
    noise = np.random.default_rng(0).normal(size=n)
    frame = pd.DataFrame(
        {
            "Date": pd.date_range("2020-01-01", periods=n, freq="min"),
            "v": np.sin(np.arange(n) / 9) + noise,
        }
    )
    start = time.perf_counter()
    table = eda.ts.decompose(frame, date="Date", variables="v", period=60).table(
        "correlogram"
    )
    assert time.perf_counter() - start < 5
    v = frame["v"].to_numpy() - frame["v"].mean()
    direct = [(v[k:] * v[: n - k]).sum() / (v * v).sum() for k in range(len(table))]
    np.testing.assert_allclose(table["ACF"], direct, atol=1e-10)
