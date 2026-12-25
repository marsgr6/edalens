"""Paired comparisons: one difference per pair, and an interval for its mean."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

WEEKDAY, WEEKEND = "Weekday", "Weekend"
MIN_WEEKDAYS, WEEKEND_DAYS = 4, 2  # A week counts with at least 4 weekdays and both weekend days.
WEEKS_PER_BLOCK = 4
CHUNK = 5_000_000  # Block starts drawn at a time, to bound the memory used.


def pair_means(values: pd.Series, group: pd.Series, pair: pd.Series, levels) -> tuple[pd.DataFrame, int]:
    """The mean of each level in each pair (rows in pair order), and how many pairs lack a level."""
    frame = pd.DataFrame({"value": values.to_numpy(float), "group": group.astype(str).to_numpy(),
                          "pair": pair.to_numpy()}, index=range(len(values)))
    frame = frame[frame["group"].isin(levels)].dropna()
    table = frame.groupby(["pair", "group"], observed=True)["value"].mean().unstack().reindex(columns=list(levels))
    complete = table.dropna()
    return complete, len(table) - len(complete)


def week_means(values: pd.Series, dates: pd.Series, min_per_day: int) -> tuple[pd.DataFrame, int]:
    """Weekday and weekend means of each week: values to daily means, daily means to weekly ones."""
    series = pd.Series(values.to_numpy(float), index=pd.DatetimeIndex(dates)).dropna()
    series = series[series.index.notna()].sort_index()
    columns = [WEEKDAY, WEEKEND]
    if series.empty:
        return pd.DataFrame(columns=columns, dtype=float), 0
    days = series.groupby(series.index.normalize()).agg(["mean", "count"])
    days = days.loc[days["count"] >= min_per_day, "mean"]
    monday = days.index - pd.to_timedelta(days.index.dayofweek, unit="D")
    kind = np.where(days.index.dayofweek < 5, WEEKDAY, WEEKEND)
    grouped = days.groupby([pd.Index(monday, name="Week of"), pd.Index(kind, name="kind")])
    means = grouped.mean().unstack().reindex(columns=columns)
    counts = grouped.count().unstack().reindex(columns=columns).fillna(0)
    full = (counts[WEEKDAY] >= MIN_WEEKDAYS) & (counts[WEEKEND] >= WEEKEND_DAYS)
    means.columns.name = None
    return means[full], int((~full).sum())


def lag1(values: np.ndarray) -> float:
    """Correlation of each value with the next one."""
    if len(values) < 3 or np.ptp(values[1:]) == 0 or np.ptp(values[:-1]) == 0:
        return float("nan")
    return float(np.corrcoef(values[:-1], values[1:])[0, 1])


def correlated(values: np.ndarray, minimum: float = 0.1) -> Optional[float]:
    """The lag-1 correlation when it is positive and larger than chance would give, else None."""
    r = lag1(values)
    return r if np.isfinite(r) and r > max(minimum, 2 / np.sqrt(len(values))) else None


def block_interval(values: np.ndarray, block: int, confidence: float, repeats: int, seed: int) -> tuple[float, float]:
    """Moving-block bootstrap (percentile) interval of the mean: runs of ``block`` consecutive
    values are drawn with replacement, so their correlation is kept."""
    n, rng = len(values), np.random.default_rng(seed)
    count = -(-n // block)
    last = n - block * (count - 1)  # The last block is cut so that each sample has n values.
    total = np.concatenate([[0.0], np.cumsum(values - values.mean())])
    means = []
    step = max(1, CHUNK // count)
    for done in range(0, repeats, step):
        starts = rng.integers(0, n - block + 1, (min(step, repeats - done), count))
        sums = (total[starts[:, :-1] + block] - total[starts[:, :-1]]).sum(axis=1)
        means.append((sums + total[starts[:, -1] + last] - total[starts[:, -1]]) / n)
    tail = 50 * (1 - confidence)
    low, high = np.percentile(np.concatenate(means), [tail, 100 - tail]) + values.mean()
    return float(low), float(high)
