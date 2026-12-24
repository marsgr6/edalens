"""The Python code under charts and tables, and the report as a Python script.

The code the app shows must run on its own and give back what the page shows: each
block is executed next to a "processed_dataset.csv" of the page's data.
"""

import json
import os
import sys

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pytest
from streamlit.testing.v1 import AppTest

import edalens as eda
from edalens.utils.apicode import (
    LOAD_PROCESSED,
    ApiCode,
    Source,
    call,
    literal,
    result_code,
    viz_code,
)
from edalens.utils.report import IMAGE, PLOTLY, TABLE, TEXT, Report


def frame() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    n = 150
    group = rng.choice(["a", "b", "c"], n)
    value = rng.gamma(4, 1, n) + np.where(group == "c", 2.0, 0.0)
    return pd.DataFrame(
        {
            "value": value,
            "other": value * 2 + rng.normal(0, 0.3, n),
            "noise": rng.normal(0, 1, n),
            "group": group,
            "kind": np.where(group == "c", "x", rng.choice(["x", "y"], n)),
        }
    )


def run(code: str, folder, data=None, urls=None) -> dict:
    """Execute ``code`` in ``folder`` (with ``data`` as processed_dataset.csv); figures it
    shows are collected in the namespace's ``_shown``. ``urls``: read_csv paths -> frames."""
    if data is not None:
        data.to_csv(folder / "processed_dataset.csv", index=False)
    shown = []
    real_read = pd.read_csv
    namespace = {"_shown": shown}
    old_show, old_read, cwd = go.Figure.show, pd.read_csv, os.getcwd()
    go.Figure.show = lambda self, *a, **k: shown.append(self)
    pd.read_csv = lambda path, *a, **k: (
        urls[path].copy() if urls and path in urls else real_read(path, *a, **k)
    )
    os.chdir(folder)
    try:
        exec(compile(code, "generated", "exec"), namespace)
    finally:
        go.Figure.show, pd.read_csv = old_show, old_read
        os.chdir(cwd)
    return namespace


def traces(fig) -> list:
    """What a figure draws: each trace's type, name and number of points."""
    data = fig["data"] if isinstance(fig, dict) else json.loads(fig.to_json())["data"]
    return [
        (
            t.get("type"),
            t.get("name"),
            len(t.get("x") or t.get("y") or t.get("z") or []),
        )
        for t in data
    ]


def page_charts(app) -> list:
    return [traces(json.loads(chart.proto.spec)) for chart in app.get("plotly_chart")]


def page_codes(app) -> list:
    return [c.value for c in app.code if "import edalens as eda" in c.value]


# -- The helper ------------------------------------------------------------------------
def test_call_writes_only_the_options_that_differ_from_the_defaults():
    data = frame()
    result = eda.stats.compare(data, "value", "group", test="rank")
    code = call("stats.compare", "df", result.params)
    assert code.startswith(
        "eda.stats.compare(\n    df,\n    value='value',\n    group='group',\n    test='rank',"
    )
    assert "confidence" not in code  # Left at its default.
    assert (
        call("stats.summary", "df", {"outliers": "zscore"})
        == "eda.stats.summary(df, outliers='zscore')"
    )
    assert literal(Source("values")) == "values"
    assert literal(np.float64(1.5)) == "1.5" and literal(("a",)) == "('a',)"


def test_a_table_script_ends_on_the_table_and_a_figure_script_shows_it(tmp_path):
    data = frame()
    result = eda.stats.compare(data, "value", "group")
    table = run(result_code(result, "table", "groups").script(), tmp_path, data)[
        "table"
    ]
    pd.testing.assert_frame_equal(table, result.table("groups"))
    shown = run(result_code(result, "figure", "groups").script(), tmp_path, data)[
        "_shown"
    ]
    assert len(shown) == 1 and traces(shown[0]) == traces(result.figure("groups"))


def test_viz_code_becomes_an_expression():
    result = eda.viz.scatter(frame(), x="value", y="other", color="group")
    api = viz_code(result.values["code"])
    assert api.expr.startswith("eda.viz.scatter(df, x='value'") and api.expr.endswith(
        ".figure()"
    )
    assert api.setup == [LOAD_PROCESSED]
    assert viz_code("import plotly.express as px\nfig.show()\n") is None


# -- Statistics page -------------------------------------------------------------------
def statistics_page():
    from edalens.views.statistics import statistics

    statistics()


def stats_app(data) -> AppTest:
    app = AppTest.from_function(statistics_page, default_timeout=60)
    app.session_state["filtered_df"] = data
    app.session_state["raw_df"] = data
    app.session_state["operations"] = []
    app.session_state["current_numeric_cols"] = ["value", "other", "noise"]
    app.session_state["current_categorical_cols"] = ["group", "kind"]
    return app


@pytest.mark.parametrize(
    "section",
    ["Summary", "Compare groups", "Correlations", "Outliers", "PCA", "Distributions"],
)
def test_statistics_code_runs_and_redraws_the_page(section, tmp_path):
    data = frame()
    app = stats_app(data)
    app.run()
    app.radio[0].set_value(section)
    app.run()
    assert not app.exception, app.exception[0].message
    codes = page_codes(app)
    assert codes, f"{section} shows no Python code"
    charts = page_charts(app)
    for code in codes:
        namespace = run(code, tmp_path, data)
        if "table = " in code:
            assert isinstance(namespace["table"], pd.DataFrame) and len(
                namespace["table"]
            )
        else:
            assert len(namespace["_shown"]) == 1
            assert traces(namespace["_shown"][0]) in charts, code


def test_probability_code_with_typed_parameters(tmp_path):
    data = frame()
    app = stats_app(data)
    app.run()
    app.radio[0].set_value("Distributions")
    app.run()
    next(r for r in app.radio if r.label == "Parameters").set_value("Typed")
    app.run()
    assert not app.exception
    code = next(c for c in page_codes(app) if "probability(" in c)
    assert "data=values" in code
    assert len(run(code, tmp_path, data)["_shown"]) == 1


# -- Time Series page ------------------------------------------------------------------
URL = "https://example.com/daily.csv"


def daily() -> pd.DataFrame:
    days = 500
    t = np.arange(days)
    rng = np.random.default_rng(5)
    return pd.DataFrame(
        {
            "date": pd.date_range("2022-01-01", periods=days, freq="D").strftime(
                "%d/%m/%Y"
            ),
            "load": 100
            + 0.05 * t
            + 10 * np.sin(2 * np.pi * t / 365)
            + rng.normal(0, 2, days),
            "temp": 15
            + 8 * np.sin(2 * np.pi * (t - 30) / 365)
            + rng.normal(0, 1, days),
        }
    )


def time_series_page():
    from edalens.views.time_series import time_series_analysis

    time_series_analysis()


def ts_app(monkeypatch) -> AppTest:
    import requests

    class Response:
        content = daily().to_csv(index=False).encode()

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
    app.text_input[0].set_value(URL)
    app.run()
    return app


@pytest.mark.parametrize(
    "section",
    [
        "Time Series Visualization",
        "Decomposition & ACF/PACF",
        "Anomaly Detection",
        "Temporal Profiles",
        "Calendar Heatmap",
        "Heatmap Profiles",
        "Trend Analysis",
    ],
)
@pytest.mark.parametrize(
    "several", [False, True], ids=["one variable", "two variables"]
)
def test_time_series_code_reads_the_link_and_redraws_the_page(
    monkeypatch, tmp_path, section, several
):
    app = ts_app(monkeypatch)

    def frequency():
        label = "Select summarization frequency"
        return next(s for s in app.sidebar.selectbox if s.label == label)

    # Chosen in a section that uses it: it is greyed in those that do not.
    app.sidebar.radio[0].set_value("Trend Analysis")
    app.run()
    frequency().set_value("Weekly")
    app.run()
    app.sidebar.radio[0].set_value(section)
    app.run()
    assert frequency().value == "Weekly"
    if several and section != "Calendar Heatmap":
        next(c for c in app.sidebar.checkbox if "multiple" in c.label).check()
        app.run()
        app.sidebar.multiselect[0].set_value(["load", "temp"])
        app.run()
    assert not app.exception, app.exception[0].message
    codes = page_codes(app)
    assert codes
    charts = page_charts(app)
    # Sections drawn from the original rows leave the frequency out of their code.
    uses_freq = section not in (
        "Temporal Profiles",
        "Calendar Heatmap",
        "Heatmap Profiles",
    )
    for code in codes:
        assert f"pd.read_csv({URL!r})" in code and "dayfirst=True" in code
        assert ("freq='weekly'" in code) == uses_freq
        assert ("freq" in code) == uses_freq
        namespace = run(code, tmp_path, urls={URL: daily()})
        if "table = " in code:
            assert len(namespace["table"])
        else:
            assert traces(namespace["_shown"][0]) in charts, code


@pytest.mark.parametrize("kind", ["Daily", "Hourly"])
def test_calendar_code_names_the_period_it_sums(monkeypatch, tmp_path, kind):
    app = ts_app(monkeypatch)
    app.sidebar.radio[0].set_value("Calendar Heatmap")
    app.run()
    next(r for r in app.radio if r.label == "Select heatmap type").set_value(kind)
    for label, value in (
        ("Select summarization frequency", "Weekly"),
        ("Aggregation Method", "Sum"),
    ):
        next(s for s in app.sidebar.selectbox if s.label == label).set_value(value)
        app.run()
    assert not app.exception
    (code,) = page_codes(app)
    assert f"freq='{kind.lower()}'" in code and "agg='sum'" in code
    namespace = run(code, tmp_path, urls={URL: daily()})
    assert traces(namespace["_shown"][0]) in page_charts(app)


def test_unused_options_are_greyed_and_keep_their_choice(monkeypatch):
    app = ts_app(monkeypatch)

    def frequency():
        return next(
            s
            for s in app.sidebar.selectbox
            if s.label == "Select summarization frequency"
        )

    app.sidebar.radio[0].set_value("Trend Analysis")
    app.run()
    frequency().set_value("Weekly")
    app.run()
    assert not frequency().disabled
    app.sidebar.radio[0].set_value("Temporal Profiles")
    app.run()
    assert not app.exception
    assert frequency().disabled and app.sidebar.number_input[0].disabled
    assert any("do not apply" in c.value for c in app.sidebar.caption)
    app.sidebar.radio[0].set_value("Trend Analysis")
    app.run()
    assert not frequency().disabled


# -- Report as Python ------------------------------------------------------------------
def test_report_script_recomputes_coded_items_and_keeps_the_others(tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = frame()
    report = Report("Groups <review>", columns=2)
    scatter = eda.viz.scatter(data, x="value", y="other", color="group")
    report.add(
        scatter.figure(),
        "Value vs other",
        note="Strongly related.",
        code=viz_code(scatter.values["code"]).to_dict(),
    )
    compare = eda.stats.compare(data, "value", "group")
    report.add_table(
        compare.table("groups"),
        "Value by group",
        code=result_code(compare, "table", "groups").to_dict(),
    )
    report.add_text("Conclusions", "Group c is higher.")
    report.add(px.bar(x=["a", "b"], y=[1, 2], title="Drawn elsewhere"))
    report.add_table(pd.DataFrame({"x": [1, 2]}), "Typed table")
    fig, ax = plt.subplots()
    ax.plot([1, 2])
    report.add(fig, "A matplotlib chart")
    plt.close(fig)

    script = report.to_python("groups")
    assert script.count(LOAD_PROCESSED) == 1
    run(script, tmp_path, data)
    html = (tmp_path / "groups.html").read_text(encoding="utf-8")
    for title in (
        "Value vs other",
        "Value by group",
        "Conclusions",
        "Drawn elsewhere",
        "Typed table",
        "A matplotlib chart",
        "Strongly related.",
        "Groups &lt;review&gt;",
    ):
        assert title in html


def test_report_from_an_older_session_has_no_code_and_still_rebuilds(tmp_path):
    report = Report("Old")
    report.add(px.scatter(x=[1, 2], y=[3, 4]), "Old chart")
    old = json.loads(report.to_json())
    del old["items"][0]["code"]  # Saved before items kept their code.
    restored = Report.from_json(json.dumps(old))
    assert restored.items[0].code is None
    run(restored.to_python("old"), tmp_path)
    assert "Old chart" in (tmp_path / "old.html").read_text(encoding="utf-8")


def test_add_to_report_keeps_the_code_and_the_report_page_offers_the_script(
    monkeypatch,
):
    data = frame()
    app = stats_app(data)
    app.run()
    app.radio[0].set_value("Compare groups")
    app.run()
    next(b for b in app.button if b.label == "➕ Add to report").click()
    app.run()
    next(b for b in app.button if b.label == "➕ Add table to report").click()
    app.run()
    kinds = [(item.kind, bool(item.code)) for item in app.session_state["report"].items]
    assert kinds == [(PLOTLY, True), (TABLE, True)]

    def page():
        from edalens.views.report import report_page

        report_page()

    monkeypatch.setattr(
        sys, "platform", "emscripten"
    )  # The download is a data: link there.
    report = AppTest.from_function(page, default_timeout=60)
    report.session_state["report"] = app.session_state["report"]
    report.run()
    next(b for b in report.button if b.label == "🐍 Python script").click()
    report.run()
    assert not report.exception
    assert any("download=" in m.value and ".py" in m.value for m in report.markdown)
    script = next(c.value for c in report.code if "report = eda.Report(" in c.value)
    assert "eda.stats.compare(" in script and "report.add_table(table" in script


def test_a_report_script_prepares_each_series_again_after_another_one(tmp_path):
    # Daily, hourly, daily: the third item needs its own series, not the one the second left.
    dates = pd.date_range("2024-01-01", periods=24 * 40, freq="h")
    frame = pd.DataFrame(
        {"date": dates, "a": np.sin(np.arange(len(dates)) / 5) + dates.dayofyear / 10}
    )
    frame.to_csv(tmp_path / "processed_dataset.csv", index=False)
    report = Report("mixed")
    for freq in ("daily", None, "daily", "daily"):
        series = eda.ts.prepare(frame, date="date", variables="a", freq=freq)
        setup = [
            LOAD_PROCESSED,
            call("ts.prepare", "df", dict(date="date", variables=["a"], freq=freq)),
        ]
        setup[1] = f"series = {setup[1]}"
        result = eda.ts.plot(series)
        report.add(
            result.figure(),
            code=result_code(result, name="a", first="series", setup=setup).to_dict(),
        )
    script = report.to_python("mixed")
    assert (
        script.count("series = ") == 3
    )  # Not again for the fourth item, which can use the third's.
    assert script.count("pd.read_csv") == 1  # The data did not change.
    space = {}
    cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        exec(script, space)
    finally:
        os.chdir(cwd)
    points = [len(item.plotly_figure().data[0].x) for item in space["report"].items]
    assert points == [len(item.plotly_figure().data[0].x) for item in report.items]


def test_a_report_script_loads_the_data_again_after_another_file(tmp_path):
    for name, value in (("one", 1), ("two", 2)):
        pd.DataFrame({"v": [value] * 3}).to_csv(tmp_path / f"{name}.csv", index=False)
    report = Report("files")
    for name in ("one", "two", "one"):
        path = str(tmp_path / f"{name}.csv")
        code = {
            "expr": "pd.DataFrame({'v': copy})",
            "comment": "",
            "setup": [f"df = pd.read_csv({path!r})", "copy = df['v']"],
        }
        report.add_table(pd.read_csv(path), name, code=code)
    space = {}
    cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        exec(report.to_python("files"), space)
    finally:
        os.chdir(cwd)
    assert [item.frame()["v"][0] for item in space["report"].items] == [1, 2, 1]
