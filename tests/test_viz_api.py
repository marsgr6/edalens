"""eda.viz: every plot as a function returning a Result, and the page drawn from them."""

import subprocess
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest
from streamlit.testing.v1 import AppTest

from edalens import viz
from edalens.result import EDALensError, Result


def frame(n=240) -> pd.DataFrame:
    rng = np.random.default_rng(4)
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    data = pd.DataFrame(
        {
            "day": rng.choice(["Thu", "Fri", "Sat", "Sun"], n),
            "sex": rng.choice(["M", "F"], n),
            "date": dates.strftime("%Y-%m-%d"),
            "tip": rng.normal(3, 1, n),
            "bill": rng.normal(20, 5, n),
            "party": rng.integers(1, 6, n).astype(float),
        }
    )
    data.loc[rng.choice(n, 20, replace=False), "tip"] = np.nan
    data.loc[rng.choice(n, 15, replace=False), "bill"] = np.nan
    return data


# The arguments each plot is checked with: its roles on frame().
CALLS = {
    "bars": dict(x="day"),
    "boxes": dict(x="day", y="tip", color="sex"),
    "lineplot": dict(x="date", y="tip", date_group="month"),
    "histogram": dict(x="tip", color="sex"),
    "density 1": dict(x="tip", color="sex"),
    "density 2": dict(x="tip", y="bill"),
    "scatter": dict(x="tip", y="bill", color="sex", size="party"),
    "catplot": dict(x="day", y="tip"),
    "missingno": dict(kind="bars"),
    "correlation": {},
    "clustermap": {},
    "pairplot": dict(color="sex"),
    "regression": dict(x="bill", y="tip", color="sex"),
    "heatmap": {},
    "ridges": dict(x="tip", y="day"),
    "candlestick": dict(x="date", y="tip"),
    "waterfall": dict(x="day", y="tip"),
}


def test_every_plot_has_a_call():
    assert set(CALLS) == set(viz.PLOTS)
    assert set(viz.__all__) >= {s.tool for s in viz.PLOTS.values()}


@pytest.mark.parametrize("plot", list(viz.PLOTS))
def test_each_tool_returns_a_result_with_a_chart_and_code(plot):
    spec = viz.PLOTS[plot]
    result = spec.func(frame(), **CALLS[plot])
    assert isinstance(result, Result) and result.tool == f"viz.{spec.tool}"
    assert isinstance(result.figure("chart"), go.Figure) and result.figure().data
    assert f"eda.viz.{spec.tool}(df" in result.values["code"]


@pytest.mark.parametrize("plot", list(viz.PLOTS))
def test_the_exported_code_draws_the_same_chart(plot, tmp_path, monkeypatch):
    spec = viz.PLOTS[plot]
    data = frame()
    result = spec.func(data, **CALLS[plot])
    data.to_csv(tmp_path / "processed_dataset.csv", index=False)
    monkeypatch.chdir(tmp_path)
    shown = []
    monkeypatch.setattr(go.Figure, "show", lambda fig, *a, **k: shown.append(fig))
    exec(result.values["code"], {})
    assert len(shown) == 1 and len(shown[0].data) == len(result.figure().data)


def test_tools_do_not_change_the_data():
    data = frame()
    before = data.copy()
    for plot, kwargs in CALLS.items():
        viz.PLOTS[plot].func(data, **kwargs)
    pd.testing.assert_frame_equal(data, before)


def test_viz_does_not_import_streamlit():
    code = "import sys, edalens.viz; assert 'streamlit' not in sys.modules"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]


# -- Roles ---------------------------------------------------------------------------------
def old_role_options(data, plot, risk, numeric_cols, categorical_cols):
    """The page's role_options before 0.4.0, kept here as the reference."""
    if risk:
        x_opts, y_opts = data.columns.tolist(), data.columns.tolist()
    else:
        if plot in [
            "bars",
            "boxes",
            "catplot",
            "lineplot",
            "heatmap",
            "waterfall",
            "candlestick",
        ]:
            x_opts = (
                categorical_cols.copy() if categorical_cols else data.columns.tolist()
            )
            if plot in ("bars", "lineplot"):
                x_opts += [
                    c
                    for c in data.columns
                    if pd.api.types.is_datetime64_any_dtype(data[c]) and c not in x_opts
                ]
            if plot == "lineplot":
                x_opts += [c for c in numeric_cols if c not in x_opts]
        else:
            x_opts = numeric_cols.copy() if numeric_cols else data.columns.tolist()
        if plot == "ridges":
            y_opts = (
                categorical_cols.copy() if categorical_cols else data.columns.tolist()
            )
        else:
            y_opts = numeric_cols.copy() if numeric_cols else data.columns.tolist()
    x_opts = x_opts or data.columns.tolist()
    y_opts = y_opts or data.columns.tolist()
    if plot in ["boxes", "heatmap"]:
        x_opts = ["None"] + [c for c in x_opts if c != "None"]
    if plot == "bars":
        y_opts = ["None"] + [c for c in y_opts if c != "None"]
    if plot in ["histogram", "density 1"]:
        y_opts = ["None"]
    return x_opts, y_opts


@pytest.mark.parametrize("risk", [False, True])
@pytest.mark.parametrize("plot", list(viz.PLOTS))
def test_allowed_columns_match_the_old_page(plot, risk):
    data = frame()
    data["when"] = pd.to_datetime(data["date"])
    numeric = data.select_dtypes("number").columns.tolist()
    categorical = ["day", "sex", "date"]
    expected = old_role_options(data, plot, risk, numeric, categorical)
    got = tuple(
        [
            "None" if c is None else c
            for c in viz.allowed_columns(
                plot, role, data, numeric, categorical, strict=not risk
            )
        ]
        for role in ("x", "y")
    )
    assert got == expected


def test_function_names_and_plot_names_both_work():
    assert (
        viz.plot_name("density") == "density 1"
        and viz.plot_name("missing") == "missingno"
    )
    assert viz.allowed_columns("density2d", "x", frame()) == viz.allowed_columns(
        "density 2", "x", frame()
    )
    with pytest.raises(EDALensError, match="Unknown plot"):
        viz.plot_name("pie")


def test_mapping_errors_name_the_problem():
    with pytest.raises(EDALensError, match="No column 'nope'"):
        viz.scatter(frame(), x="nope", y="tip")
    with pytest.raises(EDALensError, match="takes a numeric column for x"):
        viz.histogram(frame(), x="day")
    with pytest.raises(EDALensError, match="does not use facet"):
        viz.check_mapping("pairplot", frame(), facet_col="day")
    assert viz.histogram(frame(), x="party", strict=False).figure().data


# -- Options -------------------------------------------------------------------------------
def test_orders_set_the_order_and_drop_left_out_levels():
    result = viz.boxes(frame(), x="day", y="tip", orders={"day": ["Sun", "Sat"]})
    assert [t.name for t in result.figure().data] == ["Sun", "Sat"]
    assert result.values["category_orders"]["day"] == ["Sun", "Sat"]


def test_text_defaults_to_calendar_order():
    result = viz.bars(frame(), x="day")
    assert result.values["category_orders"]["day"] == ["Thu", "Fri", "Sat", "Sun"]


def test_category_dtype_order_is_where_the_order_starts():
    data = frame()
    data["day"] = pd.Categorical(data["day"], categories=["Sun", "Thu", "Fri", "Sat"])
    assert viz.bars(data, x="day").values["category_orders"]["day"] == [
        "Sun",
        "Thu",
        "Fri",
        "Sat",
    ]


def test_identifiers_and_app_labels_are_both_accepted():
    a = viz.bars(frame(), x="day", y="tip", agg="mean", error="ci95")
    b = viz.bars(frame(), x="day", y="tip", agg="Mean", error="95% CI")
    assert (
        a.values["aggregation"] == b.values["aggregation"] == "Mean"
        and a.values["error"] == b.values["error"]
    )
    with pytest.raises(EDALensError, match="Unknown agg"):
        viz.bars(frame(), x="day", y="tip", agg="mode")


def test_big_data_is_sampled_with_a_note_unless_asked():
    data = pd.concat([frame()] * 5, ignore_index=True)
    result = viz.scatter(data, x="tip", y="bill", max_rows=500)
    assert [n.code for n in result.notes] == ["sampled"]
    assert sum(len(t.x) for t in result.figure().data) == 500
    assert not viz.scatter(data, x="tip", y="bill", max_rows=None).notes


def test_regression_reports_a_fit_per_color():
    table = viz.regression(frame(), x="bill", y="tip", color="sex").table("summary")
    assert set(table["sex"]) == {"F", "M"} and {"Slope", "p-value"} <= set(
        table.columns
    )


def test_clustermap_linkage_choices():
    for method in viz.LINKAGE_METHODS:
        matrix = viz.clustermap(frame(), linkage=method).table("summary")
        assert sorted(matrix.columns) == ["bill", "party", "tip"]


def test_missing_bars_can_hide_complete_columns():
    result = viz.missing(frame(), kind="bars", hide_complete=True)
    assert set(result.figure().data[0].x) == {"tip", "bill"}
    assert result.table("summary").loc["tip", "missing"] == 20


def test_missing_heatmap_needs_two_columns_with_gaps():
    with pytest.raises(EDALensError, match="Not enough variables"):
        viz.missing(frame().fillna(0), kind="heatmap")


def test_scatter_3d_ignores_facets_with_a_note():
    result = viz.scatter(frame(), x="tip", y="bill", z="party", facet_col="day")
    assert [n.code for n in result.notes] == ["facets_3d"] and result.figure().data[
        0
    ].type == "scatter3d"


def test_candlestick_needs_a_value_or_four_columns():
    with pytest.raises(EDALensError, match="needs y"):
        viz.candlestick(frame(), x="date")
    with pytest.raises(EDALensError, match="four columns"):
        viz.candlestick(frame(), x="date", ohlc=["tip", "bill"])


def test_lineplot_interval_needs_the_mean():
    result = viz.lineplot(frame(), x="day", y="tip", agg="median", interval=0.95)
    assert result.values["interval"] == "None"


# -- The page ------------------------------------------------------------------------------
def visualization_page():
    from edalens.views.visualization import visualization

    visualization()


PAGE_ROLES = {
    "bars": dict(x="day", y="None"),
    "boxes": dict(x="day", y="tip"),
    "lineplot": dict(x="date", y="tip"),
    "histogram": dict(x="tip", y="None"),
    "density 1": dict(x="tip", y="None"),
    "density 2": dict(x="tip", y="bill"),
    "scatter": dict(x="tip", y="bill", color="sex"),
    "catplot": dict(x="day", y="tip"),
    "missingno": {},
    "correlation": {},
    "clustermap": {},
    "pairplot": dict(color="sex"),
    "regression": dict(x="bill", y="tip"),
    "heatmap": dict(x="None", y="tip"),
    "ridges": dict(x="tip", y="day"),
    "candlestick": dict(x="date", y="tip"),
    "waterfall": dict(x="day", y="tip"),
}


def page(plot: str) -> AppTest:
    data = frame()
    app = AppTest.from_function(visualization_page, default_timeout=60)
    app.session_state["filtered_df"] = data
    app.session_state["operations"] = []
    app.session_state["current_numeric_cols"] = data.select_dtypes(
        "number"
    ).columns.tolist()
    app.session_state["current_categorical_cols"] = ["day", "sex", "date"]
    app.session_state["viz_state"] = {
        "plot_type": plot,
        "x": None,
        "y": None,
        "color": "None",
        "facet_col": "None",
        "facet_row": "None",
        "size": "None",
        **PAGE_ROLES[plot],
    }
    app.session_state["_plot_type_selector"] = plot
    return app.run()


@pytest.mark.parametrize("plot", list(viz.PLOTS))
def test_the_page_draws_every_plot_with_its_code(plot):
    app = page(plot)
    assert not app.exception, app.exception
    assert app.get("plotly_chart"), [w.value for w in app.warning]
    codes = [c.value for c in app.code]
    assert any(f"eda.viz.{viz.PLOTS[plot].tool}(df" in c for c in codes), codes


def test_the_page_offers_plotly_code_too_where_it_has_it():
    codes = [c.value for c in page("bars").code]
    assert len(codes) == 2 and "eda.viz.bars" in codes[0] and "px.bar" in codes[1]


# -- Finer modules -------------------------------------------------------------------------
@pytest.mark.parametrize(
    "value, name, plots",
    [
        ("viz", "visualization", None),
        (
            "viz.distributions",
            "visualization.distributions",
            ("histogram", "density 1", "ridges", "boxes"),
        ),
        ("Viz.Histogram", "visualization.histogram", ("histogram",)),
        (
            "viz.scatter, density 1",
            "visualization.scatter,density",
            ("scatter", "density 1"),
        ),
        ("visualization.missing", "visualization.missing", ("missingno",)),
    ],
)
def test_finer_visualization_modules(value, name, plots):
    from edalens.utils.modules import module_name, module_plots

    assert module_name(value) == name and module_plots(name) == plots


def test_finer_module_mistakes_are_refused():
    from edalens.utils.modules import module_name

    with pytest.raises(ValueError, match="Unknown plot 'pie'"):
        module_name("viz.pie")
    with pytest.raises(ValueError, match="Only Visualization"):
        module_name("stats.pca")


def plots_page(plots):
    from edalens.views.visualization import visualization

    visualization(plots=plots)


def module_page(plots) -> AppTest:
    data = frame()
    app = AppTest.from_function(plots_page, args=(tuple(plots),), default_timeout=60)
    app.session_state["filtered_df"] = data
    app.session_state["operations"] = []
    app.session_state["current_numeric_cols"] = data.select_dtypes(
        "number"
    ).columns.tolist()
    app.session_state["current_categorical_cols"] = ["day", "sex", "date"]
    return app.run()


def test_one_plot_has_no_plot_dropdown_and_starts_with_fitting_columns():
    app = module_page(("scatter",))
    assert not app.exception
    assert "Plot" not in [s.label for s in app.selectbox]
    assert app.session_state["x_zone"] != app.session_state["y_zone"]
    assert any("eda.viz.scatter(df" in c.value for c in app.code)


def test_a_family_offers_only_its_plots():
    app = module_page(viz.FAMILIES["time"])
    plot = next(s for s in app.selectbox if s.label == "Plot")
    assert list(plot.options) == ["📈 lineplot", "🕯️ candlestick", "🌊 waterfall"]
    assert not app.exception and app.get("plotly_chart")
