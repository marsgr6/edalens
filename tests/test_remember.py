"""Forecasting and Changepoint Analysis keep their last result between reruns."""

import json

import pytest

from edalens import ts
from edalens.result import EDALensError
from edalens.utils.remember import remembered
from test_keep import control, go, ts_app
from test_ts_api import three_series

SECTIONS = {"Forecasting": "forecast", "Changepoint Analysis": "changepoints"}


def count(monkeypatch, name):
    calls, original = [], getattr(ts, name)

    def counted(series, **options):
        calls.append(options)
        return original(series, **options)

    monkeypatch.setattr(ts, name, counted)
    return calls


def charts(app):
    return [json.loads(c.proto.spec) for c in app.get("plotly_chart")]


@pytest.mark.parametrize("section", SECTIONS)
def test_a_click_that_changes_nothing_does_not_fit_again(monkeypatch, section):
    calls = count(monkeypatch, SECTIONS[section])
    app = ts_app(monkeypatch)
    go(app, section)
    first, notes = charts(app), [c.value for c in app.caption]
    assert len(calls) == 1 and first
    next(b for b in app.button if "Add to report" in b.label).click()
    app.run()
    go(app, "Report")
    go(app, section)
    assert not app.exception and len(calls) == 1
    assert charts(app) == first
    assert [c.value for c in app.caption] == notes


def test_options_and_data_changes_fit_again(monkeypatch):
    calls = count(monkeypatch, "forecast")
    app = ts_app(monkeypatch)
    go(app, "Forecasting")
    slider = next(s for s in app.slider if s.label.startswith("Forecast horizon"))
    slider.set_value(slider.value + 1)
    app.run()
    assert len(calls) == 2 and calls[0]["horizon"] + 1 == calls[1]["horizon"]
    before = charts(app)
    control(app, "selectbox", "Select summarization frequency").set_value("Weekly")
    app.run()
    assert not app.exception and len(calls) == 3
    assert charts(app) != before


def test_one_changed_value_counts_as_other_data():
    state, calls = {}, []

    def fit(series, **options):
        calls.append(options)
        return object()

    frame = three_series()
    one = remembered(state, "s", fit, ts.prepare(frame), method="ets")
    assert remembered(state, "s", fit, ts.prepare(frame.copy()), method="ets") is one
    frame.iloc[200, 0] += 1e-9
    other = remembered(state, "s", fit, ts.prepare(frame), method="ets")
    assert other is not one and len(calls) == 2
    remembered(state, "s", fit, ts.prepare(frame), method="sarima")
    remembered(state, "s", fit, ts.prepare(frame, variables=["b"]), method="sarima")
    remembered(
        state, "s", fit, ts.prepare(frame, variables=["b"], smooth=7), method="sarima"
    )
    assert len(calls) == 5


def test_changing_the_series_in_place_is_noticed_and_errors_are_not_kept():
    state, calls = {}, []

    def fit(series, **options):
        calls.append(1)
        if len(calls) == 2:
            raise EDALensError("no")
        return len(calls)

    series = ts.prepare(three_series())
    assert remembered(state, "s", fit, series) == 1
    series.data.iloc[0, 0] += 1
    with pytest.raises(EDALensError):
        remembered(state, "s", fit, series)
    assert remembered(state, "s", fit, series) == 3
    assert remembered(state, "s", fit, series) == 3
