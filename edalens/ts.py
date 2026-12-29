"""Time series analysis as plain functions: no server, no Streamlit.

>>> import edalens as eda
>>> s = eda.ts.prepare(df, date="Month", variables=["sales", "visits"], freq="monthly")
>>> eda.ts.plot(s, layout="panels")              # a Result: shows itself in a notebook
>>> r = eda.ts.anomalies(s, contamination=0.05)
>>> r.table("flagged")

Every tool takes a :class:`TimeSeries` (from :func:`prepare`) or a DataFrame, in
which case ``prepare``'s options (``date``, ``variables``, ``freq``, ``agg``,
``smooth``, ``dayfirst``) can be passed to the tool directly:

>>> eda.ts.trend(df, date="Month", variables="sales")

``layout`` arranges several variables: ``"separate"`` (a figure each),
``"panels"`` (stacked panels sharing the dates) or ``"overlay"`` (one chart);
``same_y`` puts panels on one scale.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence, Union

import numpy as np
import pandas as pd

from edalens.result import EDALensError, Note, Result
from edalens.utils.paired import correlated
from edalens.utils import forecasting
from edalens.utils import ts_figures as figs
from edalens.utils.data_processing import date_columns, guess_dayfirst, parse_dates
from edalens.utils.prophet_lite import LABEL as PROPHET_LITE_LABEL
from edalens.utils.prophet_lite import prophet_class, repeatable_predict

__all__ = [
    "TimeSeries",
    "index_by_date",
    "prepare",
    "plot",
    "decompose",
    "anomalies",
    "profiles",
    "calendar",
    "heatmap_profiles",
    "forecast",
    "changepoints",
    "trend",
]


def _frequency_aliases() -> dict:
    """Resample aliases for this pandas: 2.2 renamed H/M/Q/Y to h/ME/QE/YE and pandas 3 rejects the old ones."""
    try:
        pd.tseries.frequencies.to_offset("ME")
    except ValueError:
        return {"Hourly": "H", "Monthly": "M", "Quarterly": "Q", "Yearly": "Y"}
    return {"Hourly": "h", "Monthly": "ME", "Quarterly": "QE", "Yearly": "YE"}


FREQ = _frequency_aliases()
FREQUENCIES = ("hourly", "daily", "weekly", "monthly", "quarterly", "yearly")
RULES = {
    "hourly": FREQ["Hourly"],
    "daily": "D",
    "weekly": "W",
    "monthly": FREQ["Monthly"],
    "quarterly": FREQ["Quarterly"],
    "yearly": FREQ["Yearly"],
}
AGGREGATIONS = ("mean", "sum")
LAYOUTS = ("separate", "panels", "overlay")
LAYOUT_LABELS = {
    "separate": "Tabs",
    "panels": "One panel per variable",
    "overlay": "One chart",
}
# Forecast horizon (unit, min, max, default) per summarization frequency.
HORIZONS = {
    None: ("steps", 1, 365, 30),
    "hourly": ("hours", 24, 8760, 720),
    "daily": ("days", 7, 365, 30),
    "weekly": ("weeks", 1, 52, 4),
    "monthly": ("months", 1, 36, 12),
    "quarterly": ("quarters", 1, 12, 4),
    "yearly": ("years", 1, 10, 3),
}
NO_DATES = "The data has no column whose values read as dates, so it cannot be used as a time series."
PROPHET_LITE_NOTE = (
    f"{PROPHET_LITE_LABEL}: Prophet's trend, changepoint and seasonality model fitted with numpy, "
    "since Prophet itself cannot run in the browser. Results are close to Prophet's, not "
    "identical; `edalens.walk(df)` runs the real one."
)


# -- The prepared series ---------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class TimeSeries:
    """Data indexed by date, with the variables to analyse summarized and smoothed.

    ``raw``: every column, indexed by date and sorted. ``data``: the variables,
    resampled to ``freq`` with ``agg`` (as they are when ``freq`` is None).
    ``smoothed``: ``data`` with a rolling mean of ``smooth`` points (``data`` when 0).
    Tools that look for spikes or fit models use ``data``; plots draw ``smoothed``.
    """

    raw: pd.DataFrame
    data: pd.DataFrame
    smoothed: pd.DataFrame
    variables: tuple
    freq: Optional[str] = None
    agg: str = "raw"
    smooth: int = 0
    notes: tuple = field(default_factory=tuple)

    @property
    def agg_label(self) -> str:
        """ "Mean", "Sum" or "Raw" (no summarization)."""
        return self.agg.capitalize()

    @property
    def freq_label(self) -> str:
        """ "None", "Daily", "Monthly"..."""
        return self.freq.capitalize() if self.freq else "None"

    def select(self, *variables: str) -> "TimeSeries":
        """The same series with other variables."""
        return _derive(
            self.raw,
            self.notes,
            list(variables),
            self.freq,
            self.agg if self.freq else "mean",
            self.smooth,
        )

    def with_options(self, **changes) -> "TimeSeries":
        """The same dates and variables with other ``freq``, ``agg`` or ``smooth`` (no re-parsing)."""
        unknown = set(changes) - {"freq", "agg", "smooth", "variables"}
        if unknown:
            raise TypeError(f"Unknown option(s): {', '.join(sorted(unknown))}.")
        options = dict(
            variables=list(self.variables),
            freq=self.freq,
            agg=self.agg if self.freq else "mean",
            smooth=self.smooth,
        )
        options.update(changes)
        return _derive(
            self.raw,
            self.notes,
            options["variables"],
            options["freq"],
            options["agg"],
            options["smooth"],
        )

    def __repr__(self) -> str:
        span = (
            f"{self.raw.index.min():%Y-%m-%d} to {self.raw.index.max():%Y-%m-%d}"
            if len(self.raw)
            else "empty"
        )
        return (
            f"<TimeSeries {', '.join(self.variables)}: {len(self.data)} points, {span}, "
            f"freq={self.freq}, agg={self.agg}, smooth={self.smooth}>"
        )


def index_by_date(
    data: Union[pd.DataFrame, pd.Series],
    date: Optional[str] = None,
    dayfirst: Optional[bool] = None,
) -> tuple:
    """``(frame indexed by date and sorted, notes)``.

    ``date``: the date column; None uses a DatetimeIndex, else the first column
    whose values read as dates. ``dayfirst``: None guesses the order from the data.
    Rows whose date does not parse are dropped (with a note).
    """
    if isinstance(data, pd.Series):
        data = data.to_frame(data.name if data.name is not None else "value")
    if not isinstance(data, pd.DataFrame):
        raise EDALensError(
            f"Expected a DataFrame or Series, not {type(data).__name__}."
        )
    notes = []
    if date is None and isinstance(data.index, pd.DatetimeIndex):
        frame = data[data.index.notna()].sort_index()
    else:
        if date is None:
            candidates = date_columns(data)
            if not candidates:
                raise EDALensError(NO_DATES)
            date = candidates[0]
        elif date not in data.columns:
            raise EDALensError(
                f"No column {date!r}; the date columns are: {', '.join(map(str, date_columns(data))) or 'none'}."
            )
        frame = data.copy()
        raw_dates = frame[date]
        if dayfirst is None:
            dayfirst = (
                True
                if pd.api.types.is_datetime64_any_dtype(raw_dates)
                else guess_dayfirst(raw_dates)
            )
        frame[date] = parse_dates(raw_dates, dayfirst)
        invalid = int(frame[date].isna().sum())
        if invalid:
            notes.append(
                Note(
                    "warning",
                    f"{invalid} rows could not be parsed as dates and will be removed.",
                    "invalid_dates",
                )
            )
            if parse_dates(raw_dates, not dayfirst).isna().sum() < invalid:
                order = "day first" if not dayfirst else "month first"
                notes.append(
                    Note(
                        "info",
                        f"More dates parse with dayfirst={not dayfirst} ({order}); the dates "
                        "may be in that order.",
                        "other_order",
                    )
                )
        frame = frame.dropna(subset=[date])
        if frame.empty:
            raise EDALensError("No valid dates remain after parsing.")
        frame = frame.sort_values(by=date).set_index(date)
    repeated = int(frame.index.duplicated().sum())
    if repeated:
        notes.append(
            Note(
                "info",
                f"{repeated} rows share a date with another row (several series or records per "
                "date). Choose a summarization frequency to combine them, or keep one series.",
                "duplicate_dates",
            )
        )
    return frame, notes


def numeric_columns(frame: pd.DataFrame) -> list:
    return [
        c
        for c in frame.columns
        if pd.api.types.is_numeric_dtype(frame[c])
        and not pd.api.types.is_bool_dtype(frame[c])
    ]


def _check_freq(freq: Optional[str]) -> Optional[str]:
    if freq is None:
        return None
    key = str(freq).strip().lower()
    if key in ("", "none", "raw"):
        return None
    if key not in FREQUENCIES:
        raise EDALensError(
            f"Unknown freq {freq!r}; choose one of: {', '.join(FREQUENCIES)} (or None)."
        )
    return key


def _choice(name: str, value, choices: Sequence) -> str:
    key = str(value).strip().lower() if isinstance(value, str) else value
    if key not in choices:
        raise EDALensError(
            f"Unknown {name} {value!r}; choose one of: {', '.join(map(str, choices))}."
        )
    return key


def _span(data: Union[pd.DataFrame, pd.Series]):
    """``data`` from its first to its last recorded value (of any column): the dates before
    and after carry nothing to plot or analyse."""
    first, last = data.first_valid_index(), data.last_valid_index()
    return data.iloc[0:0] if first is None else data.loc[first:last]


def _derive(raw: pd.DataFrame, notes, variables, freq, agg, smooth) -> TimeSeries:
    numeric = numeric_columns(raw)
    if variables is None:
        if not numeric:
            raise EDALensError("The data has no numeric column to analyse.")
        variables = [numeric[0]]
    elif isinstance(variables, str):
        variables = [variables]
    variables = list(dict.fromkeys(variables))
    if not variables:
        raise EDALensError("Choose at least one variable.")
    missing = [v for v in variables if v not in raw.columns]
    if missing:
        raise EDALensError(
            f"No column {', '.join(map(repr, missing))}; the numeric columns are: "
            f"{', '.join(map(str, numeric)) or 'none'}."
        )
    not_numeric = [v for v in variables if v not in numeric]
    if not_numeric:
        raise EDALensError(
            f"{', '.join(map(repr, not_numeric))} {'is' if len(not_numeric) == 1 else 'are'} not "
            f"numeric; the numeric columns are: {', '.join(map(str, numeric)) or 'none'}."
        )
    freq = _check_freq(freq)
    agg = _choice("agg", agg, AGGREGATIONS)
    smooth = int(smooth or 0)
    if smooth < 0:
        raise EDALensError("smooth (the rolling window) must be 0 or more.")
    if smooth == 1:  # The mean of one point is the point.
        smooth = 0
    # From the first to the last value of the chosen variables (the longest one when
    # several), not over every date of the file.
    selected = _span(raw[variables]).copy()
    if not freq:
        data = selected
    elif agg == "sum":  # min_count: a period with no values stays empty, not 0.
        data = selected.resample(RULES[freq]).sum(min_count=1)
    else:
        data = selected.resample(RULES[freq]).agg({c: agg for c in variables})
    smoothed = data.rolling(smooth).mean() if smooth > 0 else data
    return TimeSeries(
        raw=raw,
        data=data,
        smoothed=smoothed,
        variables=tuple(variables),
        freq=freq,
        agg=agg if freq else "raw",
        smooth=smooth,
        notes=tuple(notes),
    )


def prepare(
    data: Union[pd.DataFrame, pd.Series],
    date: Optional[str] = None,
    variables: Union[Sequence[str], str, None] = None,
    *,
    freq: Optional[str] = None,
    agg: str = "mean",
    smooth: int = 0,
    dayfirst: Optional[bool] = None,
) -> TimeSeries:
    """Index ``data`` by date and summarize the variables to analyse.

    ``date``: the date column (None: a DatetimeIndex, else the first date column).
    ``variables``: numeric columns (None: the first one). ``freq``: "hourly",
    "daily", "weekly", "monthly", "quarterly", "yearly" or None (as recorded).
    ``agg``: "mean" or "sum" per period. ``smooth``: a rolling-mean window (0: none).

    ``freq`` gives one value per period: hourly data with "weekly" becomes one mean (or
    sum) per week. ``plot``, ``decompose``, ``anomalies``, ``forecast``, ``changepoints``
    and ``trend`` use that series. ``profiles`` and ``heatmap_profiles`` always use the
    original rows, so ``freq``, ``agg`` and ``smooth`` do not change them; ``calendar``
    groups by day or hour itself and only takes ``agg`` (when ``freq`` is set).
    """
    raw, notes = index_by_date(data, date, dayfirst)
    return _derive(raw, notes, variables, freq, agg, smooth)


PREPARE_OPTIONS = ("date", "variables", "freq", "agg", "smooth", "dayfirst")


def _series(series, prepare_kwargs: dict) -> TimeSeries:
    unknown = set(prepare_kwargs) - set(PREPARE_OPTIONS)
    if unknown:
        raise TypeError(f"Unknown option(s): {', '.join(sorted(unknown))}.")
    if isinstance(series, TimeSeries):
        if {"date", "dayfirst"} & set(prepare_kwargs):
            raise EDALensError(
                "date and dayfirst apply to a DataFrame; this TimeSeries is already indexed by date."
            )
        return series.with_options(**prepare_kwargs) if prepare_kwargs else series
    return prepare(series, **prepare_kwargs)


def _note_raw(result: Result, s: TimeSeries) -> None:
    """Say that the tool used the original rows when ``s`` was summarized or smoothed."""
    unused = [f"freq={s.freq!r}"] if s.freq else []
    unused += [f"smooth={s.smooth}"] if s.smooth else []
    if unused:
        result.note(
            "info",
            f"Uses the data as recorded: {' and '.join(unused)} from prepare "
            f"{'do' if len(unused) > 1 else 'does'} not change this result.",
            "raw_rows",
        )


def _variable(s: TimeSeries, variable: Optional[str]) -> str:
    if variable is None:
        return s.variables[0]
    if variable not in s.raw.columns or variable not in numeric_columns(s.raw):
        raise EDALensError(
            f"No numeric column {variable!r}; choose one of: {', '.join(map(str, numeric_columns(s.raw)))}."
        )
    return variable


def _layout(layout: str, same_y: bool) -> tuple:
    layout = _choice("layout", layout, LAYOUTS)
    return layout, bool(same_y) and layout == "panels"


def _arrange(
    names: Sequence[str],
    layout: str,
    same_y: bool,
    each: Callable,
    together: Callable,
    single: str = "each",
) -> dict:
    """Figures by layout: one per variable (``each(name)``) or one for all
    (``together(facets, same_y)``). A single variable is drawn by ``single``."""
    names = list(names)
    if len(names) == 1:
        return {
            names[0]: each(names[0]) if single == "each" else together(False, False)
        }
    if layout == "separate":
        return {name: each(name) for name in names}
    return {"chart": together(layout == "panels", same_y)}


def _base(tool: str, title: str, s: TimeSeries, **params) -> Result:
    common = dict(variables=list(s.variables), freq=s.freq, agg=s.agg, smooth=s.smooth)
    return Result(
        tool=f"ts.{tool}", title=title, params={**common, **params}, notes=list(s.notes)
    )


def _prophet(result: Result):
    Prophet, lite = prophet_class()
    if lite:
        result.note("note", PROPHET_LITE_NOTE, "prophet_lite")
    return Prophet


def _spread(s: TimeSeries) -> pd.DataFrame:
    """One SD per plotted date, for ``plot``'s bands (see its docstring)."""
    if s.freq and s.agg == "mean":
        spread = (
            s.raw[list(s.variables)].resample(RULES[s.freq]).std().reindex(s.data.index)
        )
        return spread.rolling(s.smooth).mean() if s.smooth else spread
    window = s.smooth or 7
    return s.data.rolling(window, min_periods=2, center=not s.smooth).std()


# -- Tools -----------------------------------------------------------------------------------
def plot(
    series,
    *,
    layout: str = "panels",
    same_y: bool = False,
    bands: bool = True,
    **prepare_kwargs,
) -> Result:
    """The series (smoothed when ``smooth`` is set) with a ±1 SD band.

    Summarized by mean (``freq`` set), the band is the SD of the readings inside each
    period: how much a day, week or month varied around its mean. Unsummarized or summed,
    it is the rolling SD of the plotted values over ``smooth`` points (7 when 0; centred
    when there is no smoothing). With ``smooth``, the band is smoothed like the line.
    ``bands=False`` leaves the bands in the legend only (a click shows them).
    """
    s = _series(series, prepare_kwargs)
    layout, same_y = _layout(layout, same_y)
    summary = s.agg_label + (f", rolling {s.smooth}" if s.smooth else "")
    result = _base(
        "plot",
        "Time Series Visualization",
        s,
        layout=layout,
        same_y=same_y,
        bands=bands,
    )
    variables = list(s.variables)
    spread = _spread(s)

    def each(col):
        color = figs.SERIES_COLORS[variables.index(col) % len(figs.SERIES_COLORS)]
        return figs.series_figure(
            s.smoothed,
            [col],
            spread,
            f"{col} ({summary})",
            bands=bands,
            colors=[color],
        )

    def together(facets, same):
        return figs.series_figure(
            s.smoothed,
            variables,
            spread,
            f"Time Series ({summary})",
            facets=facets,
            same_y=same,
            bands=bands,
        )

    result.figures = _arrange(variables, layout, same_y, each, together)
    return result


def decompose(
    series,
    *,
    method: str = "statsmodels",
    period: int = 12,
    variable: Optional[str] = None,
    **prepare_kwargs,
) -> Result:
    """Seasonal decomposition of one variable (``variable`` or the first), with its ACF and PACF.

    ``method``: "statsmodels" (additive, seasons of ``period`` points) or "prophet"
    (trend plus yearly, weekly and daily seasonalities). Uses the prepared series, so
    ``period`` counts its points: 12 is a year of months with ``freq="monthly"``. The
    rolling mean (``smooth``) is not applied: it would blur the seasons.
    """
    s = _series(series, prepare_kwargs)
    method = _choice("method", method, ("statsmodels", "prophet"))
    col = _variable(s, variable)
    values = _span(s.select(col).data[col])  # Its own dates only.
    result = _base(
        "decompose",
        f"Seasonal Decomposition of {col}",
        s,
        method=method,
        period=int(period),
        variable=col,
    )
    if s.smooth > 0:
        result.note(
            "info",
            "The decomposition uses the unsmoothed values: a rolling mean would blur the seasons.",
            "unsmoothed",
        )
    if method == "statsmodels":
        from statsmodels.tsa.seasonal import seasonal_decompose

        try:
            parts = seasonal_decompose(values, model="additive", period=int(period))
        except Exception as exc:  # Too short, missing values...
            empty = int(values.isna().sum())
            reason = (
                f"{empty} of the {len(values)} dates have no value. Choose a coarser "
                "frequency, or the Prophet method, which leaves gaps out."
                if empty
                else exc
            )
            result.note(
                "warning", f"Decomposition failed: {reason}", "decomposition_failed"
            )
        else:
            components = pd.DataFrame(
                {
                    "observed": parts.observed,
                    "trend": parts.trend,
                    "seasonal": parts.seasonal,
                    "resid": parts.resid,
                }
            )
            result.tables["components"] = components
            result.figures["decomposition"] = figs.components_figure(
                components,
                f"Seasonal decomposition of {col} (additive, period {int(period)})",
            )
    else:
        Prophet = _prophet(result)
        frame = values.to_frame().reset_index()  # Gaps left empty, not filled.
        frame.columns = ["ds", "y"]
        terms = _seasonal_terms(values.dropna().index)
        absent = [name for name, count in terms.items() if not count]
        if absent:
            result.note(
                "info",
                f"No {' or '.join(absent)} seasonality: these values are too far apart to show it.",
                "seasonality_skipped",
            )
        try:
            model = Prophet(
                **{f"{name}_seasonality": count for name, count in terms.items()}
            )
            model.fit(frame.dropna(subset=["y"]))
            prediction = repeatable_predict(model, frame[["ds"]])
        except Exception as exc:  # Stan and pandas errors alike.
            result.note("warning", f"Prophet failed: {exc}", "decomposition_failed")
        else:
            keep = [
                c for c in ("trend", "yearly", "weekly", "daily") if c in prediction
            ]
            result.tables["components"] = prediction.set_index("ds")[keep]
            result.figures["decomposition"] = figs.prophet_components_figure(
                prediction, f"Prophet Decomposition of {col}"
            )
    known = values.dropna()
    if len(known) < 4:
        result.note(
            "warning",
            f"The ACF and PACF need at least 4 values, and {col} has {len(known)}"
            f"{' at this frequency' if s.freq else ''}.",
            "correlogram_failed",
        )
    else:
        result.figures["acf_pacf"], result.tables["correlogram"] = _correlogram(
            known, col
        )
    return result


def _seasonal_terms(dates: pd.DatetimeIndex) -> dict:
    """Fourier terms for each of Prophet's seasonalities, given the usual step between ``dates``.

    A cycle with one value (monthly data have no hours) would be a constant, and Prophet would
    split the level of the series between it and the trend: that cycle gets 0 terms. With few
    values per cycle, the terms stay below their number for the same reason.
    """
    steps = np.diff(dates.unique().sort_values()) / np.timedelta64(1, "D")
    step = float(np.median(steps)) if len(steps) else np.inf
    default = {"yearly": (365.25, 10), "weekly": (7, 3), "daily": (1, 4)}
    return {
        name: max(0, min(terms, round(days / step) - 1))
        for name, (days, terms) in default.items()
    }


def _correlogram(values: pd.Series, col: str):
    from statsmodels.tsa.stattools import acf, pacf

    n = len(values)
    lags = max(1, min(int(np.ceil(10 * np.log10(max(n, 2)))), n - 1))
    acf_values, acf_ci = acf(
        values, nlags=lags, alpha=0.05, fft=n > 2000
    )  # Without fft, n² steps.
    pacf_lags = max(1, min(lags, n // 2 - 1))
    pacf_values, pacf_ci = pacf(values, nlags=pacf_lags, alpha=0.05, method="ywm")
    fig = figs.correlogram_figure(
        acf_values, acf_ci, pacf_values, pacf_ci, f"ACF and PACF of {col}"
    )
    table = pd.DataFrame(
        {"ACF": pd.Series(acf_values), "PACF": pd.Series(pacf_values)}
    ).rename_axis("lag")
    return fig, table


def anomalies(
    series,
    *,
    contamination: float = 0.05,
    joint: bool = False,
    local: bool = True,
    window: int = 15,
    layout: str = "panels",
    same_y: bool = False,
    **prepare_kwargs,
) -> Result:
    """Unusual points by Isolation Forest, on the unsmoothed values.

    ``joint``: dates whose combination of values is unusual (several variables,
    standardized). ``local``: judge each point against the rolling median of
    ``window`` points around it, so a trend's first and last values are not flagged.
    """
    s = _series(series, prepare_kwargs)
    layout, same_y = _layout(layout, same_y)
    variables = list(s.variables)
    joint = bool(joint) and len(variables) > 1
    result = _base(
        "anomalies",
        "Anomaly Detection (Isolation Forest)",
        s,
        contamination=contamination,
        joint=joint,
        local=local,
        window=int(window),
        layout=layout,
        same_y=same_y,
    )
    if s.smooth > 0:
        result.note(
            "note",
            "Anomalies are found on the unsmoothed values: a rolling mean would flatten the spikes.",
            "unsmoothed",
        )
    data = s.data[variables]
    judged = forecasting.local_deviation(data, int(window)) if local else data
    if joint:
        joint_flags = forecasting.joint_anomalies(judged, contamination)
        flags = pd.DataFrame(
            {col: joint_flags & data[col].notna() for col in variables}
        )
        result.values["joint_count"] = int(joint_flags.sum())
    else:
        flags = pd.DataFrame(
            {
                col: forecasting.value_anomalies(judged[col], contamination)
                for col in variables
            }
        )
    result.figures = _arrange(
        variables,
        layout,
        same_y,
        lambda col: figs.anomaly_figure(data, flags, [col], True, False, joint),
        lambda facets, same: figs.anomaly_figure(
            data, flags, variables, facets, same, joint
        ),
        single="together",
    )
    result.values["flags"] = flags
    result.values["counts"] = {col: int(flags[col].sum()) for col in variables}
    rows = flags.any(axis=1)
    table = data[rows].copy()
    if not joint and len(variables) > 1:
        table["Anomalous in"] = flags[rows].apply(
            lambda r: ", ".join(c for c in variables if r[c]), axis=1
        )
    result.tables["flagged"] = table
    return result


PROFILE_UNITS = {
    "hour": "Hour of Day",
    "weekday": "Day of Week",
    "month": "Month",
    "quarter": "Quarter",
    "year": "Year",
}
PROFILE_AGGREGATIONS = ("mean", "median", "sum", "min", "max", "std")


def profiles(
    series,
    *,
    unit: str = "hour",
    kind: str = "box",
    agg: str = "mean",
    spread: Optional[str] = "sd",
    spread_style: str = "lines",
    variable: Optional[str] = None,
    layout: str = "panels",
    same_y: bool = False,
    **prepare_kwargs,
) -> Result:
    """Each variable by hour of day, day of week, month, quarter or year: boxes, or a
    line of ``agg`` per period with ±1 SD. Uses the dates as recorded.

    ``spread`` (lines): "sd" (the default) ±1 SD around the line, "minmax" the average
    min and max: each day's lowest and highest value in the period, averaged (each week's
    for hour of day on hourly data), None neither. ``spread_style``: "lines" (dashed) or
    "band" (shaded).

    ``variable`` draws only that one; by default every prepared variable is drawn, in
    ``layout`` (tabs, a panel each, or one chart) as the other tools do."""
    s = _series(series, prepare_kwargs)
    unit = _choice("unit", unit, tuple(PROFILE_UNITS))
    kind = _choice("kind", kind, ("box", "line"))
    agg = _choice("agg", agg, PROFILE_AGGREGATIONS)
    layout, same_y = _layout(layout, same_y)
    names = [_variable(s, variable)] if variable is not None else list(s.variables)
    frame = s.raw[names].copy()
    index = frame.index
    frame["profile"] = {
        "hour": index.hour,
        "weekday": index.dayofweek,
        "month": index.month,
        "quarter": index.quarter,
        "year": index.year,
    }[unit]
    title = (
        f"Temporal Profiles of {names[0]}"
        if len(names) == 1
        else f"Temporal Profiles of {', '.join(map(str, names))}"
    )
    result = _base(
        "profiles",
        title,
        s,
        unit=unit,
        kind=kind,
        agg=agg,
        variable=variable,
        layout=layout,
        same_y=same_y,
        spread=spread,
        spread_style=spread_style,
    )
    _note_raw(result, s)
    if spread is not None:
        spread = _choice("spread", spread, ("minmax", "sd"))
    spread_style = _choice("spread_style", spread_style, ("lines", "band"))
    # Average min / max: each day's min and max per period, averaged. With one reading
    # per day in a period (hour of day on hourly data), each week's instead.
    day = index.normalize()
    per_day = frame.groupby(["profile", day]).size()
    block, block_name = (
        (day, "day") if per_day.median() > 1 else (index.to_period("W"), "week")
    )
    summaries = {}
    for col in names:
        summary = frame.groupby("profile")[col].agg([agg, "std"])
        summary.columns = ["value", "std"]
        extremes = frame.groupby(["profile", block])[col].agg(["min", "max"])
        summary[["avg min", "avg max"]] = extremes.groupby(level=0).mean().to_numpy()
        summaries[col] = summary
    if kind == "line" and spread == "minmax":
        result.note(
            "note",
            f"Avg min / avg max: each {block_name}'s lowest and highest value in a period, "
            "averaged over the data.",
            "profile_extremes",
        )
    label = PROFILE_UNITS[unit]
    if len(names) == 1:
        col = names[0]
        result.tables["summary"] = summaries[col]
        result.figures["profile"] = (
            figs.profile_box_figure(frame, col, label)
            if kind == "box"
            else figs.profile_line_figure(
                summaries[col], col, label, agg.capitalize(), spread, spread_style
            )
        )
        return result
    result.tables["summary"] = pd.concat(summaries, names=["variable"]).reset_index()
    result.figures = _arrange(
        names,
        layout,
        same_y,
        lambda col: (
            figs.profile_box_figure(frame, col, label)
            if kind == "box"
            else figs.profile_line_figure(
                summaries[col], col, label, agg.capitalize(), spread, spread_style
            )
        ),
        lambda facets, same: figs.profiles_figure(
            frame,
            summaries,
            names,
            label,
            kind,
            agg.capitalize(),
            facets,
            same,
            spread,
            spread_style,
        ),
    )
    return result


CALENDAR_YEAR_PX = 180  # Height per year of the daily calendar heatmap.
CALENDAR_GREENS = ["#161b22", "#0e4429", "#006d32", "#26a641", "#39d353"]
COLORSCALES = (
    "Viridis",
    "Plasma",
    "Inferno",
    "Magma",
    "Cividis",
    "Blues",
    "Greens",
    "Reds",
    "YlOrRd",
    "RdYlBu",
    "Turbo",
    "Rainbow",
    "Jet",
    "Hot",
    "Gray",
)


def _colorscale(name: str) -> list:
    """Evenly spaced colours of a Plotly colour scale, or a clear error."""
    from plotly.colors import sample_colorscale
    from plotly.exceptions import PlotlyError

    try:
        return sample_colorscale(name, np.linspace(0, 1, 21).tolist())
    except PlotlyError as exc:
        raise EDALensError(
            f"Unknown colorscale {name!r}. Use a Plotly name such as "
            + ", ".join(COLORSCALES[:6])
            + "."
        ) from exc


def _calendar_colors(colorscale: Optional[str]) -> dict:
    """The daily calendar's colours: GitHub greens, or a Plotly colour scale."""
    if colorscale is None:
        return dict(colors=CALENDAR_GREENS, zero_color="#161b22", nan_color="aliceblue")
    # No colour of its own for 0: it would also cover every negative value. Grey
    # for missing days, since many scales start near white.
    return dict(colors=_colorscale(colorscale), zero_color=None, nan_color="#d9d9d9")


# plotly-calheatmap's gap between rows allows 17 rows of 4 months; longer series are drawn here.
CALENDAR_LIBRARY_MONTHS = 68


def calendar(
    series,
    *,
    kind: str = "daily",
    colorscale: Optional[str] = None,
    variable: Optional[str] = None,
    **prepare_kwargs,
) -> Result:
    """A calendar heatmap of one variable: "daily" (every year, GitHub style) or
    "hourly" (a month grid of hours). ``colorscale`` is a Plotly colour scale name;
    None is GitHub greens for daily and Viridis for hourly. Needs plotly-calheatmap."""
    s = _series(series, prepare_kwargs)
    kind = _choice("kind", kind, ("daily", "hourly"))
    if colorscale is not None:
        _colorscale(colorscale)  # Refuses an unknown name.
    col = _variable(s, variable)
    try:
        from plotly_calheatmap import calheatmap, hourly_calheatmap
    except ImportError as exc:
        raise EDALensError(
            "The calendar heatmap needs plotly-calheatmap: pip install plotly-calheatmap"
        ) from exc
    agg = s.agg if s.freq else "mean"
    result = _base(
        "calendar",
        f"Calendar Heatmap of {col}",
        s,
        kind=kind,
        colorscale=colorscale,
        variable=col,
    )
    if kind == "daily":
        daily = s.raw[[col]].resample("D").agg(agg).reset_index()
        daily.columns = ["date", col]
        # Years without any value have no row (the library's own test also drops negative ones).
        recorded = s.raw.index[s.raw[col].notna()].year.unique()
        if len(recorded):
            daily = daily[daily["date"].dt.year.isin(recorded)].reset_index(drop=True)
        years = max(1, daily["date"].dt.year.nunique())
        fig = calheatmap(
            data=daily,
            x="date",
            y=col,
            scale_type="linear",
            **_calendar_colors(colorscale),
            replace_nans_with_zeros=False,
            annotations=False,
            month_lines=True,
            week_start="monday",
            vertical=False,
            navigation=False,
            skip_empty_years=False,
            # One row per year: Plotly needs the gap below 1 / (rows - 1).
            total_height=CALENDAR_YEAR_PX * years,
            space_between_plots=min(0.08, 0.5 / max(1, years - 1)),
            gap=2,
            title=f"Daily Calendar Heatmap – {col} ({s.agg_label})",
        )
        result.tables["values"] = daily.set_index("date")
    else:
        hourly = s.raw[[col]].resample(FREQ["Hourly"]).agg(agg).reset_index()
        hourly.columns = ["datetime", col]
        hourly[col] = hourly[col].ffill().fillna(0)
        title = f"Hourly {col} Heatmap ({s.agg_label})"
        months = hourly["datetime"].dt.to_period("M").nunique()
        if months <= CALENDAR_LIBRARY_MONTHS:
            fig = hourly_calheatmap(
                data=hourly,
                x="datetime",
                y=col,
                colorscale=colorscale or "Viridis",
                title=title,
            )
            fig.update_layout(height=850)
        else:
            fig = figs.hourly_calendar_figure(
                hourly.set_index("datetime")[col], colorscale or "Viridis", title
            )
        result.tables["values"] = hourly.set_index("datetime")
    result.figures["calendar"] = fig
    return result


MONTHS = (
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
)
WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
# profile: (period column, x axis title, label of a period value, title word)
HEATMAP_PROFILES = {
    "monthly": ("month", "Month", lambda m: MONTHS[m - 1], "Monthly"),
    "hourly": ("hour", "Hour of Day", lambda h: f"{h:02d}:00", "Hourly"),
    "yearly": ("year", "Year", lambda y: y, "Yearly"),
    "weekday": ("weekday", "Day of Week", lambda d: WEEKDAYS[d], "Weekday"),
    "week": ("week", "Week of Year", lambda w: int(w), "Week of Year"),
}


def heatmap_profiles(
    series,
    *,
    profile: str = "monthly",
    agg: str = "mean",
    colorscale: str = "Viridis",
    variable: Optional[str] = None,
    **prepare_kwargs,
) -> Result:
    """A heatmap of ``agg`` per year (rows) and month, hour, weekday or week of year
    (columns); "yearly" is one row of years. Uses the dates as recorded.

    ``variable`` draws only that one; by default every prepared variable is drawn, one
    row of panels each, with its own colour range. ``colorscale`` is a Plotly colour
    scale name, used for every variable."""
    s = _series(series, prepare_kwargs)
    profile = _choice("profile", profile, tuple(HEATMAP_PROFILES))
    agg = _choice("agg", agg, PROFILE_AGGREGATIONS)
    _colorscale(colorscale)  # Refuses an unknown name.
    names = [_variable(s, variable)] if variable is not None else list(s.variables)
    frame = s.raw[names].copy()
    index = frame.index
    frame["year"] = index.year
    frame["month"] = index.month
    frame["hour"] = index.hour
    frame["weekday"] = index.dayofweek
    frame["week"] = index.isocalendar().week.to_numpy()
    period, x_label, name, word = HEATMAP_PROFILES[profile]
    title = f"{word} Heatmap ({agg.capitalize()})"
    result = _base(
        "heatmap_profiles",
        f"Time Profiles Heatmap of {', '.join(map(str, names))}",
        s,
        profile=profile,
        agg=agg,
        colorscale=colorscale,
        variable=variable
        if variable is not None
        else (names[0] if len(names) == 1 else None),
    )
    _note_raw(result, s)
    matrices = {}
    for col in names:
        if profile == "yearly":
            matrices[col] = (
                frame.groupby("year")[col].agg(agg).to_frame().T.set_axis(["Value"])
            )
        else:
            matrices[col] = frame.groupby(["year", period])[col].agg(agg).unstack()
    # Only the periods present (a short series may cover a few months or a single hour).
    columns = sorted(set().union(*(m.columns for m in matrices.values())))
    matrices = {col: m.reindex(columns=columns) for col, m in matrices.items()}
    x_names = columns if profile == "yearly" else [name(c) for c in columns]
    y_label = "" if profile == "yearly" else "Year"
    if len(names) == 1:
        col, matrix = names[0], matrices[names[0]]
        fig = figs.heatmap_profile_figure(
            matrix, col, x_label, y_label, x_names, matrix.index, title, colorscale
        )
        result.tables["matrix"] = matrix
    else:
        fig = figs.heatmap_profiles_figure(
            matrices, x_label, y_label, x_names, title, colorscale
        )
        result.tables["matrix"] = pd.concat(matrices, names=["variable"])
    result.figures["heatmap"] = fig
    return result


FORECAST_METHODS = {
    "prophet": forecasting.PROPHET,
    "ets": forecasting.ETS,
    "sarima": forecasting.SARIMA,
}


def forecast(
    series,
    *,
    method: str = "prophet",
    horizon: Optional[int] = None,
    ci: float = 0.95,
    flag_anomalies: bool = True,
    contamination: float = 0.05,
    layout: str = "panels",
    same_y: bool = False,
    **prepare_kwargs,
) -> Result:
    """Forecast each variable ``horizon`` steps ahead (None: by ``freq``, e.g. 12 months)
    with "prophet", "ets" (Holt-Winters) or "sarima", with a ``ci`` prediction interval.
    ``flag_anomalies`` runs Isolation Forest on the residuals."""
    s = _series(series, prepare_kwargs)
    layout, same_y = _layout(layout, same_y)
    key = _choice("method", method, tuple(FORECAST_METHODS))
    name = FORECAST_METHODS[key]
    unit, _, _, default = HORIZONS[s.freq]
    horizon = int(horizon) if horizon is not None else default
    ci_level = ci * 100 if ci <= 1 else ci  # 0.95 or 95.
    result = _base(
        "forecast",
        f"{name} forecast",
        s,
        method=key,
        horizon=horizon,
        ci=ci_level / 100,
        flag_anomalies=flag_anomalies,
        contamination=contamination,
        layout=layout,
        same_y=same_y,
    )
    if key == "prophet":
        _prophet(result)
    variables = list(s.variables)
    fits, flags, details = {}, {}, {}
    for col in variables:
        try:
            values = (
                forecasting.prophet_series(s.data[col])
                if key == "prophet"
                else forecasting.regular_series(s.data[col])
            )
            season = (
                None
                if key == "prophet"
                else forecasting.season_length(values, s.freq_label)
            )
            fits[col] = forecasting.fit_forecast(
                values, name, horizon, season, ci_level
            )
        except forecasting.ForecastError as exc:
            result.note(
                "warning",
                f"{col}: {exc}" if len(variables) > 1 else str(exc),
                "forecast_failed",
            )
            continue
        flags[col] = (
            forecasting.residual_anomalies(fits[col], contamination)
            if flag_anomalies
            else None
        )
        if key == "prophet":
            season_note = "seasonalities chosen by Prophet"
        else:
            season_note = (
                f"season of {season} steps"
                if season
                else "no seasonality (fewer than two full seasons)"
            )
        anomaly_note = (
            f" · {int(flags[col].sum())} anomalous points flagged"
            if flags[col] is not None
            else ""
        )
        details[col] = f"{len(values)} observations · {season_note}{anomaly_note}"
    result.values.update(details=details, flags=flags, unit=unit)
    result.tables.update(fits)
    if not fits:
        return result
    summary = s.agg_label
    result.figures = _arrange(
        list(fits),
        layout,
        same_y,
        lambda col: forecasting.forecast_figure(
            fits[col],
            f"{name} forecast for {col} ({summary})",
            col,
            ci_level,
            flags[col],
        ),
        lambda facets, same: forecasting.forecasts_figure(
            fits,
            f"{name} forecasts ({summary})",
            ci_level,
            flags,
            facets=facets,
            same_y=same,
        ),
    )
    return result


MIN_CHANGEPOINT_ROWS = 3  # Fewer leave Prophet no place for a changepoint.


def _changepoints_of(
    Prophet,
    frame: pd.DataFrame,
    flexibility: float,
    percentile: Optional[float],
    n: Optional[int],
    yearly: bool,
):
    """Fit Prophet with many candidate changepoints and keep the largest trend changes:
    those above the ``percentile`` of |delta|, or the ``n`` largest."""
    candidates = min(50, max(5, len(frame) // 10))
    model = Prophet(
        yearly_seasonality=yearly,
        weekly_seasonality=False,
        daily_seasonality=False,
        n_changepoints=candidates,
        changepoint_range=0.95,
        changepoint_prior_scale=flexibility,
        seasonality_mode="additive",
    )
    model.fit(frame.dropna(subset=["y"]))
    prediction = repeatable_predict(model, frame[["ds"]])
    deltas = np.array(model.params["delta"]).mean(axis=0)
    size = np.abs(deltas)
    if n is None:
        chosen = np.where(size >= np.percentile(size, percentile))[0]
    else:
        chosen = np.argsort(size)[::-1][:n]
    chosen = np.sort(chosen)  # Chronological, for plotting.
    dates = model.changepoints.iloc[chosen]
    table = pd.DataFrame(
        {"Date": dates.values, "Delta": deltas[chosen], "Abs Delta": size[chosen]}
    )
    if len(table):
        table = table.sort_values("Abs Delta", ascending=False)
    return prediction, dates, table


def changepoints(
    series,
    *,
    flexibility: float = 0.15,
    mode: str = "auto",
    percentile: float = 90,
    n: int = 5,
    yearly: bool = False,
    layout: str = "panels",
    same_y: bool = False,
    **prepare_kwargs,
) -> Result:
    """Where each variable's trend changes, by Prophet. ``flexibility``: the changepoint
    prior scale (higher: more changes). ``mode``: "auto" keeps changes above the
    ``percentile`` of their sizes; "fixed" keeps the ``n`` largest."""
    s = _series(series, prepare_kwargs)
    layout, same_y = _layout(layout, same_y)
    mode = _choice("mode", mode, ("auto", "fixed"))
    result = _base(
        "changepoints",
        "Changepoint Analysis (Prophet)",
        s,
        flexibility=flexibility,
        mode=mode,
        percentile=percentile,
        n=int(n),
        yearly=yearly,
        layout=layout,
        same_y=same_y,
    )
    Prophet = _prophet(result)
    variables = list(s.variables)
    fitted, tables = {}, {}
    for col in variables:
        # Only this variable's own dates, its gaps left empty (not filled with a last value).
        frame = _span(s.data[col]).rename_axis("ds").reset_index()
        frame.columns = ["ds", "y"]
        points = int(frame["y"].notna().sum())
        if points < MIN_CHANGEPOINT_ROWS:
            problem = (
                f"Changepoints need at least {MIN_CHANGEPOINT_ROWS} dates with a value, and there "
                f"{'is' if points == 1 else 'are'} {points}. Choose a finer summarization frequency."
            )
            result.note(
                "warning",
                f"{col}: {problem}" if len(variables) > 1 else problem,
                "changepoints_failed",
            )
            continue
        prediction, dates, table = _changepoints_of(
            Prophet,
            frame,
            flexibility,
            percentile if mode == "auto" else None,
            int(n) if mode == "fixed" else None,
            yearly,
        )
        fitted[col] = (frame, prediction, dates)
        tables[col] = table
    result.values["by_variable"] = tables
    found = [
        t.assign(Variable=col)[["Variable", *t.columns]]
        for col, t in tables.items()
        if len(t)
    ]
    result.tables["changepoints"] = (
        pd.concat(found, ignore_index=True)
        if found
        else pd.DataFrame(columns=["Variable", "Date", "Delta", "Abs Delta"])
    )
    none = [col for col, t in tables.items() if not len(t)]
    if none:
        result.note(
            "info",
            f"No significant changepoints detected for {', '.join(none)}.",
            "no_changepoints",
        )
    if not fitted:
        return result
    result.figures = _arrange(
        list(fitted),
        layout,
        same_y,
        lambda col: figs.changepoint_figure(*fitted[col], f"Changepoints - {col}"),
        lambda facets, same: forecasting.changepoints_figure(
            fitted,
            "Changepoints (dotted lines, in each series' color)",
            facets=facets,
            same_y=same,
        ),
    )
    return result


TRENDS = ("linear", "quadratic", "lowess")


def trend(
    series,
    *,
    trends=("linear", "quadratic"),
    lowess_frac: float = 0.3,
    seasonality=(),
    layout: str = "panels",
    same_y: bool = False,
    **prepare_kwargs,
) -> Result:
    """Trends of each variable against time (gaps in the dates count): ``trends`` is any of
    "linear", "quadratic" and "lowess" (one or several). ``lowess_frac``: the share of the
    points each LOWESS local fit uses (smaller follows the data more closely). The table
    has the linear slope per day and per year, its p-value, and R² of each trend.

    ``seasonality``: any of "month", "weekday" and "hour", seasonal cycles taken out before
    the trends are fitted (each value minus its month's, weekday's or hour's average, plus
    the overall average). The chart then shows the adjusted series. A cycle the data cannot
    show (hours in daily data, months in under a year) is skipped with a note."""
    s = _series(series, prepare_kwargs)
    trends = (trends,) if isinstance(trends, str) else tuple(trends or ())
    if not trends:
        raise EDALensError("Choose at least one trend: linear, quadratic or lowess.")
    for kind in trends:
        _choice("trends", kind, TRENDS)
    trends = tuple(k for k in TRENDS if k in trends)  # Fixed order, no repeats.
    lowess_frac = float(lowess_frac)
    if not 0 < lowess_frac <= 1:
        raise EDALensError("lowess_frac must be above 0 and at most 1.")
    seasonality = (
        (seasonality,) if isinstance(seasonality, str) else tuple(seasonality or ())
    )
    for cycle in seasonality:
        _choice("seasonality", cycle, tuple(forecasting.SEASONS))
    seasonality = tuple(c for c in forecasting.SEASONS if c in seasonality)
    layout, same_y = _layout(layout, same_y)
    result = _base(
        "trend",
        "Trend Analysis",
        s,
        trends=trends,
        lowess_frac=lowess_frac,
        seasonality=seasonality,
        layout=layout,
        same_y=same_y,
    )
    fits, rows, shown, removed_by, linked = {}, [], {}, {}, []
    skipped_all: dict = {}
    for col in s.variables:
        values = s.data[col]
        if seasonality:
            values, removed, skipped = forecasting.remove_seasonality(
                values, seasonality
            )
            removed_by[col] = removed
            for cycle, why in skipped.items():
                skipped_all.setdefault((cycle, why), []).append(col)
        shown[col] = values.rolling(s.smooth).mean() if s.smooth > 0 else values
        try:
            fitted, summary = forecasting.trend_fit(
                values, lowess_frac if "lowess" in trends else None
            )
        except forecasting.ForecastError as exc:
            result.note("warning", f"{col}: {exc}", "trend_failed")
            continue
        fits[col] = fitted
        r = correlated((fitted["observed"] - fitted["linear"]).to_numpy(float))
        if r is not None:
            linked.append(f"{col} (r = {r:.2f})")
        if "quadratic" not in trends:
            summary.pop("R² (quadratic)")
        extra = {}
        if seasonality:
            extra["Seasonality removed"] = (
                ", ".join(forecasting.SEASONS[c] for c in removed_by[col]) or "none"
            )
        rows.append({"Variable": col, **extra, **summary})
    for (cycle, why), cols in skipped_all.items():
        result.note(
            "info",
            f"The {forecasting.SEASONS[cycle]} cycle was not removed from "
            f"{', '.join(cols)}: {why}.",
            "seasonality_skipped",
        )
    if linked:
        result.note(
            "info",
            "Around the straight line, each value is correlated with the next one in "
            f"{', '.join(linked)}. The slope's p-value takes them as independent, so it is "
            "smaller than it should be.",
            "autocorrelated",
        )
    result.tables["summary"] = pd.DataFrame(rows)
    result.values["fits"] = fits
    if not fits:
        return result
    shown = pd.DataFrame(shown)
    adjusted = {c for c, r in removed_by.items() if r}
    subtitle = f"{s.agg_label}, {s.freq_label} granularity"
    if adjusted:
        subtitle += ", seasonality removed"
    result.figures = _arrange(
        list(fits),
        layout,
        same_y,
        lambda col: figs.trend_figure(
            shown, {col: fits[col]}, True, False, s.smooth, subtitle, trends, adjusted
        ),
        lambda facets, same: figs.trend_figure(
            shown, fits, facets, same, s.smooth, subtitle, trends, adjusted
        ),
        single="together",
    )
    return result
