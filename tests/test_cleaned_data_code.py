"""The exported code gives the app's charts after any cleaning step, starting from the raw data."""

import io
import json
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest
from streamlit.testing.v1 import AppTest

from test_visualization_plots import viz_app

import edalens as eda
from edalens.utils import source
from edalens.utils.apicode import literal
from edalens.utils.data_processing import (
    PRESET_DATA_LABEL,
    apply_operations,
    set_working_df,
)
from edalens.utils.session import export_session, restore_session

FILE = "cars.csv"


def raw() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 90
    frame = pd.DataFrame(
        {
            "cylinders": rng.choice([4, 6, 8], n),
            "code": rng.choice([1, 2, 10], n),
            "mpg": rng.normal(20, 5, n).round(2),
            "power": rng.normal(100, 20, n).round(1),
            "origin": rng.choice(["usa", "japan", "europe"], n),
            "size": rng.choice(["low", "mid", "high"], n),
            "day": pd.date_range("2024-01-01", periods=n).strftime("%d/%m/%Y"),
        }
    )
    frame["origin"] = frame["origin"].where(
        frame.index % 17 != 0, "-"
    )  # A missing value for the app.
    frame.loc[5:9, "mpg"] = np.nan
    return frame


def cast(column):
    return {"type": "cast_types", "numeric_cols": [], "categorical_cols": [column]}


def recode(column, **mapping):
    return {"type": "recode_values", "column": column, "mapping": mapping}


STEPS = {
    "none": [],
    "number to category": [cast("cylinders")],
    "label None": [recode("origin", usa="None")],
    "label NA": [recode("origin", usa="NA")],
    "codes with zeros": [cast("code"), recode("code", **{"1": "01", "2": "02"})],
    "category order": [
        {"type": "category_order", "column": "size", "order": ["low", "mid", "high"]}
    ],
    "dates": [{"type": "to_datetime", "column": "day", "dayfirst": True}],
    "date features": [
        {"type": "date_features", "date_column": "day", "dayfirst": True}
    ],
    "bins": [
        {
            "type": "bin_numeric",
            "column": "power",
            "bins": 3,
            "method": "quantile",
            "name": "power_bin",
        }
    ],
    "filter values": [
        {"type": "filter_rows", "column": "origin", "values": ["usa", "japan"]}
    ],
    "filter range": [
        {"type": "filter_rows", "column": "power", "min": np.float64(80), "max": 120.0}
    ],
    "impute": [{"type": "impute"}],
    "drop missing": [{"type": "remove_nan"}],
    "sample": [{"type": "subsample", "sample_pct": 50}],
    "rename": [{"type": "rename_columns", "mapping": {"power": "horse power"}}],
    "outliers": [
        {
            "type": "remove_outliers",
            "columns": ["power"],
            "method": "IQR",
            "threshold": 1.5,
        }
    ],
    "pca": [
        {
            "type": "pca_scores",
            "columns": ["mpg", "power"],
            "standardize": True,
            "n_components": 2,
        }
    ],
    "index": [{"type": "set_index", "column": "day"}],
    "melt": [{"type": "melt", "id_vars": ["origin", "size"]}],
}
STEPS["several"] = [
    *STEPS["filter values"],
    *STEPS["number to category"],
    *STEPS["category order"],
    *STEPS["bins"],
]


def state_with(steps, name=FILE) -> dict:
    data = eda.clean(io.StringIO(raw().to_csv(index=False)))
    state = {"raw_df": data, "last_uploaded_file": name, "data_loaded": True}
    set_working_df(state, apply_operations(data, steps), [dict(s) for s in steps])
    return state


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    raw().to_csv(FILE, index=False)
    return tmp_path


def run(code: str, monkeypatch, **names) -> dict:
    shown = []
    monkeypatch.setattr(go.Figure, "show", lambda self, *a, **k: shown.append(self))
    exec(compile(code, "generated", "exec"), names)
    return {**names, "_shown": shown}


def load(lines) -> str:
    return "\n".join(["import pandas as pd", "import edalens as eda", *lines])


# -- The data -----------------------------------------------------------------------------
@pytest.mark.parametrize("name", STEPS)
def test_code_repeats_the_steps_from_the_raw_file(name, folder, monkeypatch):
    state = state_with(STEPS[name])
    lines = source.load_lines(state)
    assert "processed_dataset" not in "".join(lines) and FILE in lines[0]
    got = run(load(lines), monkeypatch)["df"]
    pd.testing.assert_frame_equal(got, state["filtered_df"])


@pytest.mark.parametrize("name", STEPS)
def test_downloaded_table_is_read_back_with_its_types(name, folder, monkeypatch):
    app = state_with(STEPS[name])["filtered_df"]
    named = app.index.name is not None
    app.to_csv("processed_dataset.csv", index=named)
    got = run(load(source.processed_lines(app)), monkeypatch)["df"]
    app = app.reset_index(drop=not named)
    assert list(got) == list(app)
    for column in app:
        a, b = app[column], got[column]
        assert pd.api.types.is_numeric_dtype(a) == pd.api.types.is_numeric_dtype(b), (
            column
        )
        assert pd.api.types.is_datetime64_any_dtype(
            a
        ) == pd.api.types.is_datetime64_any_dtype(b), column
        assert (a.isna() == b.isna()).all(), column
        if isinstance(a.dtype, pd.CategoricalDtype):
            assert list(a.cat.categories) == list(b.cat.categories), column
        if not pd.api.types.is_numeric_dtype(a):
            assert a.dropna().astype(str).tolist() == b.dropna().astype(str).tolist(), (
                column
            )


def test_plain_data_keeps_the_short_line():
    assert source.processed_lines(state_with([])["filtered_df"]) == [
        source.LOAD_PROCESSED
    ]


def test_text_that_looks_like_something_else_stays_text(folder, monkeypatch):
    data = pd.DataFrame(
        {
            "flag": ["True", "False"],
            "n": ["1e5", "2"],
            "word": ["a", "b"],
            "gap": ["null", None],
        }
    ).astype(object)
    data.to_csv("processed_dataset.csv", index=False)
    lines = source.processed_lines(data)
    got = run(load(lines), monkeypatch)["df"]
    assert got["flag"].tolist() == ["True", "False"] and got["n"].tolist() == [
        "1e5",
        "2",
    ]
    assert got["gap"][0] == "null" and pd.isna(got["gap"][1])
    assert "'word'" not in lines[0]  # Only the columns that need it.


def test_where_the_data_came_from(folder, monkeypatch):
    url = "https://example.com/cars.csv"
    assert source.load_lines(state_with([], url))[0].startswith(
        f"df = eda.clean({url!r}"
    )
    indexed = source.load_lines(state_with([], FILE + source.INDEX_SUFFIX))[0]
    assert "index_first=True" in indexed
    # A DataFrame from a notebook: no file. Its steps never run twice on the same variable.
    state = state_with(STEPS["pca"], PRESET_DATA_LABEL)
    lines = source.load_lines(state)
    assert lines[0].startswith("df = eda.clean(raw,")
    namespace = {"raw": state["raw_df"]}
    for _ in range(2):
        namespace = run(
            load(lines),
            monkeypatch,
            **{k: v for k, v in namespace.items() if k != "_shown"},
        )
    pd.testing.assert_frame_equal(namespace["df"], state["filtered_df"])
    # Unknown (an old saved session): the downloaded table.
    assert source.load_lines(state_with(STEPS["bins"], "Restored session"))[
        0
    ].startswith("df = pd.read_csv(")


def test_clean_reads_files_as_the_app_does_and_explains_mistakes(folder):
    data = eda.clean(FILE)
    assert data["origin"].isna().sum() == (raw()["origin"] == "-").sum()
    before = data.copy()
    eda.clean(data, [cast("cylinders")])
    pd.testing.assert_frame_equal(data, before)  # Never changes its input.
    assert eda.clean(
        FILE, index_first=True
    ).index.name == "cylinders" or "cylinders" in eda.clean(FILE, index_first=True)
    with pytest.raises(eda.EDALensError, match="Step 1"):
        eda.clean(data, [cast("nothing")])
    with pytest.raises(eda.EDALensError, match="DataFrame"):
        eda.clean([1, 2])


def test_step_values_are_written_as_python():
    values = [
        np.float64(1.5),
        np.nan,
        pd.Timestamp("2024-01-02"),
        np.datetime64("2024-01-02"),
        "it's",
        None,
    ]
    back = eval(literal(values), {"pd": pd})
    assert (
        back[0] == 1.5
        and np.isnan(back[1])
        and back[2] == back[3] == pd.Timestamp("2024-01-02")
    )
    assert back[4:] == ["it's", None]


def test_a_restored_session_still_knows_its_file():
    text = export_session(state_with(STEPS["several"]))
    state: dict = {}
    restore_session(state, text)
    assert source.load_lines(state)[0].startswith(f"df = eda.clean({FILE!r}")


# -- The pages ------------------------------------------------------------------------------
def statistics_page():
    from edalens.views.statistics import statistics

    statistics()


def app_with(page, state) -> AppTest:
    app = AppTest.from_function(page, default_timeout=60)
    for key, value in state.items():
        app.session_state[key] = value
    return app


def drawn(fig) -> str:
    data = fig["data"] if isinstance(fig, dict) else json.loads(fig.to_json())["data"]
    keep = ("type", "name", "x", "y", "z", "text", "error_y")
    return json.dumps([{k: t.get(k) for k in keep} for t in data], sort_keys=True)


def page_charts(app) -> list:
    return [drawn(json.loads(c.proto.spec)) for c in app.get("plotly_chart")]


CHOICES = {  # plot, X, Y, color
    "number to category": ("bars", "cylinders", "None", "None"),
    "label None": ("boxes", "origin", "mpg", "None"),
    "codes with zeros": ("bars", "code", "None", "size"),
    "category order": ("boxes", "size", "power", "None"),
    "bins": ("bars", "power_bin", "None", "origin"),
    "several": ("boxes", "cylinders", "mpg", "size"),
}


@pytest.mark.parametrize("name", CHOICES)
def test_chart_page_code_redraws_the_chart(name, folder, monkeypatch):
    plot, x, y, color = CHOICES[name]
    state = state_with(STEPS[name])
    app = viz_app(
        state["filtered_df"],
        plot,
        x=x if x != "None" else None,
        y=y if y != "None" else None,
        color=color,
    )
    for key, value in state.items():
        app.session_state[key] = value
    app.run()
    assert not app.exception, app.exception[0].message
    charts = page_charts(app)
    codes = [c.value for c in app.code if ".show()" in c.value]
    ours = [c for c in codes if "import edalens as eda" in c]
    plotly = [c for c in codes if "import edalens as eda" not in c]
    assert ours and charts and plotly
    assert not os.path.exists("processed_dataset.csv")
    for code in ours:
        assert drawn(run(code, monkeypatch)["_shown"][0]) in charts, code
    working = state["filtered_df"]
    working.to_csv("processed_dataset.csv", index=False)
    used = [c for c in (x, y, color) if c != "None"]
    groups = set(working.dropna(subset=used)[x].astype(str))
    for code in plotly:  # The same groups, drawn by Plotly alone.
        assert "import edalens" not in code
        fig = run(code, monkeypatch)["_shown"][0]
        assert {
            str(v) for trace in fig.data for v in trace.x if pd.notna(v)
        } == groups, code


@pytest.mark.parametrize(
    "section", ["Summary", "Compare groups", "Correlations", "Distributions"]
)
def test_statistics_page_code_starts_from_the_raw_file(section, folder, monkeypatch):
    app = app_with(statistics_page, state_with(STEPS["several"]))
    app.run()
    app.radio(key="stats_section").set_value(section)
    app.run()
    assert not app.exception, app.exception[0].message
    codes = [c.value for c in app.code if "import edalens as eda" in c.value]
    charts = page_charts(app)
    assert codes
    for code in codes:
        assert f"eda.clean({FILE!r}" in code.replace("\n    ", "")
        result = run(code, monkeypatch)
        if "table = " not in code:
            assert drawn(result["_shown"][0]) in charts, code


def test_the_report_script_runs_from_the_raw_file(folder, monkeypatch):
    app = app_with(statistics_page, state_with(STEPS["several"]))
    app.run()
    app.radio(key="stats_section").set_value("Compare groups")
    app.run()
    for button in [b for b in app.button if "Add" in b.label and "report" in b.label][
        :2
    ]:
        button.click()
        app.run()
    report = app.session_state["report"]
    script = report.to_python()
    assert script.count("eda.clean(") == 1 and "processed_dataset" not in script
    run(script, monkeypatch)
    assert os.path.exists("edalens_report.html")


def time_series_page():
    from edalens.views.time_series import time_series_analysis

    time_series_analysis()


@pytest.mark.parametrize("name", ["none", "dates", "index", "dates and index"])
def test_time_series_code_starts_from_the_raw_file(name, folder, monkeypatch):
    import sys

    monkeypatch.setattr(
        sys, "platform", "emscripten"
    )  # Radio menu, drivable in AppTest.
    steps = (
        STEPS["dates"] + STEPS["index"] if name == "dates and index" else STEPS[name]
    )
    app = app_with(time_series_page, state_with(steps))
    app.run()
    if name == "index":  # Text index: the page has no date column to use.
        assert not app.exception
        return
    app.sidebar.radio[0].set_value("Trend Analysis")
    app.run()
    assert not app.exception, app.exception[0].message
    codes = [c.value for c in app.code if ".show()" in c.value]
    assert codes
    for code in codes:
        assert "eda.clean(" in code
        assert drawn(run(code, monkeypatch)["_shown"][0]) in page_charts(app), code
