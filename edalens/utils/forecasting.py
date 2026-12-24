"""Streamlit-free forecasting and residual anomaly detection for the Time Series page.

Uses statsmodels (Holt-Winters / ETS and SARIMA) and scikit-learn's Isolation
Forest, which also run in the browser (Pyodide), unlike Prophet. Figures are
Plotly, matching the rest of the app.
"""

from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.ensemble import IsolationForest

ETS = "Holt-Winters (ETS)"
SARIMA = "SARIMA"
PROPHET = "Prophet"
METHODS = (ETS, SARIMA)  # statsmodels; Prophet is offered only where it is installed.

# Season length per summarization frequency (None: no seasonality).
SEASON_BY_GRANULARITY = {
    "Hourly": 24,
    "Daily": 7,
    "Weekly": 52,
    "Monthly": 12,
    "Quarterly": 4,
    "Yearly": None,
}
# Season length per pandas frequency code, for raw (unsummarized) data.
SEASON_BY_FREQ = {
    "h": 24,
    "H": 24,
    "D": 7,
    "W": 52,
    "M": 12,
    "MS": 12,
    "ME": 12,
    "Q": 4,
    "QS": 4,
    "QE": 4,
}
# Seasonal SARIMA gets slow with long seasons (the browser is ~10x slower); above
# this it falls back to a non-seasonal ARIMA.
MAX_SARIMA_SEASON = 12
ANOMALY_COLOR = "#d62728"
OBSERVED_COLOR = "#636efa"
FORECAST_COLOR = "#ff7f0e"


# A frequency is accepted for gappy data when the dates fill this share of its grid.
MIN_GRID_COVERAGE = 0.8


class ForecastError(ValueError):
    """The series cannot be modelled; the message is shown to users."""


def _grid_frequency(index: pd.DatetimeIndex) -> Optional[str]:
    """A common frequency whose grid contains every date and is mostly filled.

    ``pd.infer_freq`` needs a complete index; real data often misses a few steps.
    """
    weekly = f"W-{index[0].day_name()[:3].upper()}"
    for freq in ("h", "D", weekly, "MS", "ME", "QS", "QE", "YS", "YE"):
        try:
            grid = pd.date_range(index[0], index[-1], freq=freq)
        except ValueError:  # Alias unknown to this pandas version.
            continue
        if (
            len(grid)
            and index.isin(grid).all()
            and len(index) >= MIN_GRID_COVERAGE * len(grid)
        ):
            return freq
    return None


def regular_series(series: pd.Series) -> pd.Series:
    """``series`` with a regular DatetimeIndex frequency and no gaps.

    Raises ``ForecastError`` when no frequency can be inferred (irregular raw data).
    """
    series = series.dropna()
    series = series[~series.index.duplicated(keep="last")].sort_index()
    if len(series) < 8:
        raise ForecastError(
            "At least 8 observations are needed to fit a forecasting model."
        )
    freq = (
        series.index.freq
        or pd.infer_freq(series.index)
        or _grid_frequency(series.index)
    )
    if freq is None:
        raise ForecastError(
            "The dates are not evenly spaced, so a forecasting model cannot be fitted. "
            "Choose a summarization frequency (e.g. Daily or Monthly) in the sidebar."
        )
    # Fill the occasional missing step so the models see a complete grid.
    return series.asfreq(freq).interpolate(limit_direction="both")


def season_length(series: pd.Series, granularity: str = "None") -> Optional[int]:
    """Season length for the series, or None when there are not two full seasons."""
    if granularity in SEASON_BY_GRANULARITY:
        season = SEASON_BY_GRANULARITY[granularity]
    else:
        code = pd.tseries.frequencies.to_offset(series.index.freq).rule_code.split("-")[0]
        season = SEASON_BY_FREQ.get(code)
    return season if season and len(series) >= 2 * season else None


def fit_forecast(
    series: pd.Series,
    method: str,
    horizon: int,
    season: Optional[int],
    ci_level: float = 95,
) -> pd.DataFrame:
    """Fit ``method`` to a regular series and forecast ``horizon`` steps.

    Returns a frame indexed by date with ``observed`` (history only), ``fitted``
    (in-sample one-step predictions) and ``forecast``/``lower``/``upper``
    (future only, with a ``ci_level`` % prediction interval).
    """
    alpha = 1 - ci_level / 100
    if method == PROPHET:
        return _prophet_forecast(series, horizon, ci_level)
    try:
        if method == ETS:
            from statsmodels.tsa.exponential_smoothing.ets import ETSModel

            model = ETSModel(
                series.astype(float),
                error="add",
                trend="add",
                damped_trend=True,
                seasonal="add" if season else None,
                seasonal_periods=season,
            )
            result = model.fit(disp=False)
            fitted = result.fittedvalues
            prediction = result.get_prediction(
                start=len(series), end=len(series) + horizon - 1
            )
            frame = prediction.summary_frame(alpha=alpha)
            future = pd.DataFrame(
                {
                    "forecast": frame["mean"],
                    "lower": frame["pi_lower"],
                    "upper": frame["pi_upper"],
                }
            )
        elif method == SARIMA:
            from statsmodels.tsa.statespace.sarimax import SARIMAX

            seasonal = season if season and season <= MAX_SARIMA_SEASON else None
            model = SARIMAX(
                series.astype(float),
                order=(1, 1, 1),
                seasonal_order=(1, 1, 1, seasonal) if seasonal else (0, 0, 0, 0),
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            result = model.fit(disp=False)
            fitted = result.fittedvalues
            # The first differenced steps have no real one-step prediction.
            fitted.iloc[: 1 + (seasonal or 0)] = np.nan
            frame = result.get_forecast(steps=horizon).summary_frame(alpha=alpha)
            future = pd.DataFrame(
                {
                    "forecast": frame["mean"],
                    "lower": frame["mean_ci_lower"],
                    "upper": frame["mean_ci_upper"],
                }
            )
        else:
            raise ForecastError(f"Unknown forecasting method: {method}")
    except (ValueError, np.linalg.LinAlgError) as exc:
        if isinstance(exc, ForecastError):
            raise
        raise ForecastError(
            f"{method} could not be fitted to this series ({exc})."
        ) from exc
    history = pd.DataFrame({"observed": series, "fitted": fitted})
    return pd.concat([history, future])


def prophet_series(series: pd.Series) -> pd.Series:
    """Prophet takes uneven dates: the regular series when there is one, else the raw one."""
    try:
        return regular_series(series)
    except ForecastError:
        series = series.dropna()
        series = series[~series.index.duplicated(keep="last")].sort_index()
        if len(series) < 8:
            raise
        return series


def _prophet_forecast(series: pd.Series, horizon: int, ci_level: float) -> pd.DataFrame:
    """Prophet in the same frame layout as ``fit_forecast`` (fitted = in-sample yhat)."""
    import logging

    from edalens.utils.prophet_lite import prophet_class, repeatable_predict

    Prophet, _ = prophet_class()
    logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
    history = pd.DataFrame({"ds": series.index.tz_localize(None) if series.index.tz else series.index,
                            "y": series.astype(float).to_numpy()})
    try:
        model = Prophet(interval_width=ci_level / 100)
        model.fit(history)
        freq = series.index.freq or pd.infer_freq(series.index) or "D"
        future = model.make_future_dataframe(periods=horizon, freq=freq)
        prediction = repeatable_predict(model, future).set_index("ds")
    except Exception as exc:  # Stan and pandas errors alike.
        raise ForecastError(f"Prophet could not be fitted to this series ({exc}).") from exc
    past = prediction.iloc[: len(history)]
    ahead = prediction.iloc[len(history):]
    frame = pd.DataFrame({"observed": history["y"].to_numpy(), "fitted": past["yhat"].to_numpy()},
                         index=pd.DatetimeIndex(history["ds"]))
    future_frame = pd.DataFrame({"forecast": ahead["yhat"], "lower": ahead["yhat_lower"],
                                 "upper": ahead["yhat_upper"]})
    return pd.concat([frame, future_frame])


def residual_anomalies(result: pd.DataFrame, contamination: float = 0.05) -> pd.Series:
    """Isolation Forest on the model's residuals: True where a point is anomalous.

    A residual is what the model did not expect given trend and season, so
    this flags unusual points for their time, not just extreme values.
    """
    history = result.dropna(subset=["observed", "fitted"])
    flags = pd.Series(False, index=result.index[result["observed"].notna()])
    if len(history) < 10:
        return flags
    residual = (history["observed"] - history["fitted"]).to_numpy().reshape(-1, 1)
    labels = IsolationForest(contamination=contamination, random_state=42).fit_predict(
        residual
    )
    flags.loc[history.index] = labels == -1
    return flags


def forecast_figure(
    result: pd.DataFrame,
    title: str,
    y_label: str,
    ci_level: float = 95,
    anomalies: Optional[pd.Series] = None,
) -> go.Figure:
    """History, in-sample fit, forecast with its interval band and optional anomalies."""
    history = result[result["observed"].notna()]
    future = result[result["forecast"].notna()]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=history.index, y=history["observed"], name="Observed", mode="lines",
            line=dict(color=OBSERVED_COLOR),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=history.index,
            y=history["fitted"],
            name="Fitted",
            mode="lines",
            line=dict(color="#222222", dash="dot", width=1),
            opacity=0.8,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=np.concatenate([future.index, future.index[::-1]]),
            y=np.concatenate([future["upper"], future["lower"][::-1]]),
            fill="toself",
            fillcolor="rgba(0,100,80,0.2)",
            line=dict(color="rgba(0,0,0,0)"),
            hoverinfo="skip",
            name=f"{ci_level:g}% interval",
        )
    )
    fig.add_trace(
        go.Scatter(x=future.index, y=future["forecast"], name="Forecast", mode="lines",
                   line=dict(color=FORECAST_COLOR))
    )
    if anomalies is not None and anomalies.any():
        points = history.loc[anomalies[anomalies].index]
        fig.add_trace(
            go.Scatter(
                x=points.index,
                y=points["observed"],
                name="Anomaly (Isolation Forest)",
                mode="markers",
                marker=dict(
                    color=ANOMALY_COLOR,
                    size=8,
                    symbol="circle-open",
                    line=dict(width=2),
                ),
            )
        )
    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title=y_label,
        # Below the plot: five entries above it would overlap the title.
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="left", x=0),
        margin=dict(b=110),
    )
    return fig


# -- Trends and multi-variable anomalies --------------------------------------------------
DAYS_PER_YEAR = 365.25


# Seasonal cycles that can be taken out before fitting a trend: the label is what each value
# is grouped by (its calendar month, day of the week or hour of the day).
SEASONS = {"month": "month", "weekday": "day of the week", "hour": "hour of the day"}


def remove_seasonality(series: pd.Series, cycles) -> tuple[pd.Series, list, dict]:
    """``series`` with the ``cycles`` (any of ``SEASONS``) taken out: for each in turn, every
    value minus the average of its month, weekday or hour, plus the overall average, so the
    level stays in the variable's units. Missing values stay missing.

    Returns the adjusted series, the cycles removed, and for each cycle skipped the reason:
    a cycle the data cannot show (one value per day has no hours; under a year of data
    cannot tell the months' average from the trend).
    """
    y = pd.to_numeric(series, errors="coerce")
    if not isinstance(y.index, pd.DatetimeIndex):
        return y, [], {c: "the data has no dates" for c in cycles}
    known = y.dropna()
    span = (known.index.max() - known.index.min()) / pd.Timedelta(days=1) if len(known) else 0.0
    removed, skipped = [], {}
    for cycle in cycles:
        if cycle == "month":
            key, enough = y.index.month, span >= 365
            why = "it needs at least a year of data"
        elif cycle == "weekday":
            key, enough = y.index.dayofweek, known.index.dayofweek.nunique() > 1 and span >= 14
            why = "it needs values on different days of the week, over at least two weeks"
        else:
            key, enough = y.index.hour, known.index.hour.nunique() > 1
            why = "it needs values at different hours of the day"
        if not enough:
            skipped[cycle] = why
            continue
        y = y - y.groupby(key).transform("mean") + known.mean()
        known = y.dropna()
        removed.append(cycle)
    return y, removed, skipped


def trend_fit(series: pd.Series, lowess_frac: Optional[float] = None) -> tuple[pd.DataFrame, dict]:
    """Straight-line and quadratic trends of ``series`` against time (not row position),
    and with ``lowess_frac`` (the share of points each local fit uses) a LOWESS trend.

    Gaps in the dates count as time, so uneven sampling does not bend the trend.
    Returns the fitted values (columns ``observed``, ``linear``, ``quadratic`` and
    ``lowess``) and a summary: slope per day and per year, % change over the period,
    R² and the slope's p-value.
    """
    import statsmodels.api as sm

    y = pd.to_numeric(series, errors="coerce").dropna()
    y = y[~y.index.duplicated(keep="last")].sort_index() if isinstance(y.index, pd.DatetimeIndex) else y
    if len(y) < 3:
        raise ForecastError("A trend needs at least 3 values.")
    if isinstance(y.index, pd.DatetimeIndex):
        days = ((y.index - y.index[0]) / pd.Timedelta(days=1)).to_numpy(float)
    else:
        days = np.arange(len(y), dtype=float)
    values = y.to_numpy(float)
    linear = sm.OLS(values, sm.add_constant(days)).fit()
    quadratic = sm.OLS(values, np.column_stack([np.ones_like(days), days, days**2])).fit()
    fitted = pd.DataFrame({"observed": values, "linear": linear.fittedvalues,
                           "quadratic": quadratic.fittedvalues}, index=y.index)
    if lowess_frac is not None:
        from statsmodels.nonparametric.smoothers_lowess import lowess

        if not 0 < lowess_frac <= 1:
            raise ForecastError("The LOWESS fraction must be above 0 and at most 1.")
        # delta: points closer than 1% of the span reuse a neighbour's fit (fast on long series).
        fitted["lowess"] = lowess(values, days, frac=lowess_frac, return_sorted=False,
                                  delta=0.01 * (days[-1] - days[0]))
    start, end = linear.fittedvalues[0], linear.fittedvalues[-1]
    summary = {
        "n": len(y),
        "Slope per day": float(linear.params[1]),
        "Slope per year": float(linear.params[1] * DAYS_PER_YEAR),
        # Undefined when the trend starts at (about) zero.
        "Change over period %": float(100 * (end - start) / abs(start))
        if abs(start) > 1e-9 * (np.abs(values).max() or 1) else np.nan,
        "R² (linear)": float(linear.rsquared),
        "R² (quadratic)": float(quadratic.rsquared),
        "p-value (slope)": float(linear.pvalues[1]),
    }
    if "lowess" in fitted:
        residual = ((values - fitted["lowess"].to_numpy()) ** 2).sum()
        total = ((values - values.mean()) ** 2).sum()
        summary["R² (LOWESS)"] = float(1 - residual / total) if total > 0 else np.nan
    return fitted, summary


def joint_anomalies(frame: pd.DataFrame, contamination: float = 0.05) -> pd.Series:
    """Isolation Forest on several variables at once: True for rows (dates) whose
    combination of values is unusual, even when no single value is extreme.

    Columns are standardized first so no variable dominates by its units; rows with
    a missing value are left out (False).
    """
    data = frame.apply(pd.to_numeric, errors="coerce").dropna()
    flags = pd.Series(False, index=frame.index)
    if len(data) < 10:
        return flags
    spread = data.std(ddof=0).replace(0, 1)
    scaled = ((data - data.mean()) / spread).to_numpy()
    labels = IsolationForest(contamination=contamination, random_state=42).fit_predict(scaled)
    flags.loc[data.index] = labels == -1
    return flags


def value_anomalies(series: pd.Series, contamination: float = 0.05) -> pd.Series:
    """Isolation Forest on one variable's values: True where a value is unusual."""
    data = pd.to_numeric(series, errors="coerce").dropna()
    flags = pd.Series(False, index=series.index)
    if len(data) < 10:
        return flags
    labels = IsolationForest(contamination=contamination, random_state=42).fit_predict(data.to_frame())
    flags.loc[data.index] = labels == -1
    return flags


def local_deviation(frame: pd.DataFrame, window: int) -> pd.DataFrame:
    """Each value minus the centred rolling median of ``window`` points around it: what is
    left once the local level (trend, slow seasons) is removed, so anomalies are points
    unusual for their time rather than the lowest or highest values of a trending series."""
    level = frame.rolling(window, center=True, min_periods=max(1, window // 2)).median()
    return frame - level


# -- Several series in one figure ----------------------------------------------------------
SERIES_COLORS = ("#636efa", "#ef553b", "#00cc96", "#ab63fa", "#ffa15a", "#19d3f3", "#ff6692", "#b6e880")


def _fill(color: str, alpha: float = 0.15) -> str:
    color = color.lstrip("#")
    r, g, b = (int(color[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def _series_grid(names, facets: bool):
    from plotly.subplots import make_subplots

    rows = len(names) if facets else 1
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                        subplot_titles=list(names) if facets and rows > 1 else None)
    return fig, rows


def forecasts_figure(
    results: dict,
    title: str,
    ci_level: float = 95,
    anomalies: Optional[dict] = None,
    facets: bool = True,
    same_y: bool = False,
) -> go.Figure:
    """Several forecasts (``{name: fit_forecast result}``) in one figure: one panel per
    series (``facets``) or all in one chart, one color per series."""
    fig, rows = _series_grid(results, facets)
    for i, (name, result) in enumerate(results.items()):
        row = i + 1 if facets else 1
        color = SERIES_COLORS[i % len(SERIES_COLORS)]
        history = result[result["observed"].notna()]
        future = result[result["forecast"].notna()]
        group = dict(legendgroup=name)
        fig.add_trace(go.Scatter(x=history.index, y=history["observed"], mode="lines", name=name,
                                 line=dict(color=color), **group), row=row, col=1)
        fig.add_trace(go.Scatter(x=history.index, y=history["fitted"], mode="lines", name=f"{name} fitted",
                                 line=dict(color=color, dash="dot", width=1), opacity=0.7, **group), row=row, col=1)
        fig.add_trace(go.Scatter(
            x=np.concatenate([future.index, future.index[::-1]]),
            y=np.concatenate([future["upper"], future["lower"][::-1]]),
            fill="toself", fillcolor=_fill(color), line=dict(color="rgba(0,0,0,0)"), hoverinfo="skip",
            name=f"{name} {ci_level:g}% interval", **group), row=row, col=1)
        fig.add_trace(go.Scatter(x=future.index, y=future["forecast"], mode="lines", name=f"{name} forecast",
                                 line=dict(color=color, width=3), **group), row=row, col=1)
        flags = (anomalies or {}).get(name)
        if flags is not None and flags.any():
            points = history.loc[flags[flags].index]
            fig.add_trace(go.Scatter(x=points.index, y=points["observed"], mode="markers", name=f"{name} anomalies",
                                     marker=dict(color=ANOMALY_COLOR, size=8, symbol="circle-open", line=dict(width=2)),
                                     **group), row=row, col=1)
    if same_y:
        fig.update_yaxes(matches="y")
    fig.update_layout(title=title, height=300 * rows + 140 if facets else 520,
                      legend=dict(orientation="h", yanchor="top", y=-0.08, xanchor="left", x=0), margin=dict(b=120))
    return fig


def changepoints_figure(
    results: dict, title: str, facets: bool = True, same_y: bool = False
) -> go.Figure:
    """Several changepoint analyses (``{name: (data with ds/y, prediction with ds/trend,
    changepoint dates)}``) in one figure: each series with its trend and its
    changepoints as vertical lines in its color."""
    fig, rows = _series_grid(results, facets)
    for i, (name, (data, prediction, changepoints)) in enumerate(results.items()):
        row = i + 1 if facets else 1
        color = SERIES_COLORS[i % len(SERIES_COLORS)]
        fig.add_trace(go.Scatter(x=data["ds"], y=data["y"], mode="lines", name=name, legendgroup=name,
                                 line=dict(color=color), opacity=0.6), row=row, col=1)
        fig.add_trace(go.Scatter(x=prediction["ds"], y=prediction["trend"], mode="lines", name=f"{name} trend",
                                 legendgroup=name, line=dict(color=color, dash="dash", width=2.5)), row=row, col=1)
        for cp in changepoints:
            fig.add_vline(x=pd.Timestamp(cp), line=dict(color=color, dash="dot", width=1.5), row=row, col=1)
    if same_y:
        fig.update_yaxes(matches="y")
    fig.update_layout(title=title, height=300 * rows + 140 if facets else 560,
                      legend=dict(orientation="h", yanchor="top", y=-0.08, xanchor="left", x=0), margin=dict(b=120))
    return fig
