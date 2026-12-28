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
    # Shortcuts show the call of the plot they open: scatter or heatmap.
    tool = SHORTCUT_OF.get(spec.tool, spec.tool)
    assert f"eda.viz.{tool}(df" in result.values["code"]


SHORTCUT_OF = {
    "density2d": "scatter",
    "regression": "scatter",
    "correlation": "heatmap",
    "clustermap": "heatmap",
}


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
@pytest.mark.parametrize(
    "plot",
    # Bars and boxes take categories and numbers on both axes: see test_orientation.py.
    [plot for plot in viz.PLOTS if plot not in ("bars", "boxes")],
)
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
    # Density 2 and regression open as scatter with their layer on; correlation and
    # clustermap as the heatmap's correlation view.
    layer = {
        "density 2": "density='hist'",
        "regression": "fit='polynomial'",
        "correlation": "show='correlation'",
        "clustermap": "cluster_columns=True",
    }.get(plot)
    tool = SHORTCUT_OF.get(viz.PLOTS[plot].tool, viz.PLOTS[plot].tool)
    assert any(f"eda.viz.{tool}(df" in c and (layer or "") in c for c in codes), codes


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


# -- scatter's layers ------------------------------------------------------------------------
def _types(result):
    return [t.type for t in result.figure().data]


def test_scatter_combines_sized_points_with_a_fit_per_colour():
    r = viz.scatter(
        frame(), x="tip", y="bill", color="sex", size="party", fit="polynomial", order=2
    )
    names = [t.name for t in r.figure().data]
    assert {"M", "F"} <= set(names)  # The points, one trace per colour.
    assert sum(str(n).startswith("Fit (order 2)") for n in names) == 2
    assert len(r.table("summary")) == 2 and "Adj. R²" in r.table("summary")
    assert r.values["layers"] == {
        "points": True,
        "density": None,
        "fit": ("Polynomial",),
        "margins": (None, None),
    }
    assert "px_kwargs" not in r.values  # Plotly Express cannot draw the fit's band.


def test_scatter_draws_contours_under_faded_points_with_one_overall_lowess():
    r = viz.scatter(
        frame(),
        x="tip",
        y="bill",
        color="sex",
        density="contours",
        fade=True,
        fit="lowess",
        per_color=False,
    )
    types = _types(r)
    assert types[:2] == ["histogram2dcontour"] * 2  # Under the points.
    assert [t.name for t in r.figure().data][-1] == "LOWESS (frac 0.66): All rows"
    faded = [t for t in r.figure().data if t.type == "scatter" and t.mode == "markers"]
    assert faded and not np.isscalar(faded[0].marker.opacity)


def test_scatter_can_be_a_pure_2d_histogram_with_margins():
    r = viz.scatter(
        frame(), x="tip", y="bill", points=False, density="hist", marginal_x="histogram"
    )
    types = _types(r)
    assert types.count("histogram2d") == 1 and "scatter" not in types
    assert types.count("histogram") == 2  # X and Y margins.
    assert r.values["points_drawn"] == 0


def test_scatter_moves_margins_to_rugs_beside_facets_and_drops_layers_in_3d():
    r = viz.scatter(frame(), x="tip", y="bill", facet_col="day", marginal_x="box")
    assert [n.code for n in r.notes] == ["margins_need_no_facets"]
    assert any(str(t.name).endswith(" rug") for t in r.figure().data)
    r3 = viz.scatter(
        frame(), x="tip", y="bill", z="party", fit="polynomial", density="contours"
    )
    assert [n.code for n in r3.notes] == ["layers_off_in_3d"] and _types(r3) == [
        "scatter3d"
    ]


def test_scatter_fits_every_row_but_samples_the_points():
    data = frame(400)
    r = viz.scatter(data, x="tip", y="bill", fit="polynomial", max_rows=100)
    assert r.values["points_drawn"] == 100
    assert r.table("summary")["n"].iloc[0] == len(data.dropna(subset=["tip", "bill"]))
    assert "sampled" in [n.code for n in r.notes]


def test_scatter_rejects_nothing_to_draw_and_a_bad_order():
    with pytest.raises(EDALensError, match="Nothing to draw"):
        viz.scatter(frame(), x="tip", y="bill", points=False)
    with pytest.raises(EDALensError, match="order must be 1, 2 or 3"):
        viz.scatter(frame(), x="tip", y="bill", fit="polynomial", order=4)


def test_shortcuts_are_scatter_with_layers():
    data = frame()
    reg = viz.regression(
        data, x="bill", y="tip", color="sex", methods=("polynomial", "lowess")
    )
    same = viz.scatter(
        data, x="bill", y="tip", color="sex", fit=("polynomial", "lowess")
    )
    assert reg.tool == "viz.regression" and _types(reg) == _types(same)
    pd.testing.assert_frame_equal(reg.table("summary"), same.table("summary"))
    kde = viz.density2d(
        data, x="tip", y="bill", kind="kde", scatter=True, gradient=True
    )
    assert (
        kde.values["layers"]["density"] == "Filled contours"
        and kde.values["layers"]["points"]
    )
    assert (
        viz.density2d(data, x="tip", y="bill").values["layers"]["density"]
        == "2D histogram"
    )


def test_scatter_shortcuts_switch_its_layers_and_the_dropdown_drops_merged_plots():
    app = page("scatter")
    assert "density 2" not in app.selectbox(key="_plot_type_selector").options
    assert "regression" not in app.selectbox(key="_plot_type_selector").options
    app.button(key="scatter_preset_Trend").click().run()
    assert not app.exception
    assert any("fit='polynomial'" in c.value for c in app.code)
    assert app.dataframe  # The regression table.
    app.button(key="scatter_preset_Density").click().run()
    assert any("points=False, density='hist'" in c.value for c in app.code)
    app.button(key="scatter_preset_Points").click().run()
    assert any(
        "eda.viz.scatter(df, x='tip', y='bill', color='sex')" in c.value
        for c in app.code
    )


def test_points_step_back_under_contours():
    def alpha(**kw):
        r = viz.scatter(frame(), x="tip", y="bill", color="sex", opacity=0.8, **kw)
        return np.max(
            next(t for t in r.figure().data if t.type == "scatter").marker.opacity
        )

    assert alpha() == 0.8 and alpha(density="hist") == 0.8
    assert alpha(density="contours") == pytest.approx(0.8 * viz.CONTOUR_POINT_DIM)
    assert alpha(density="filled", fade=True) < 0.3


def test_points_get_smaller_under_contours():
    def sizeref(**kw):
        r = viz.scatter(frame(), x="tip", y="bill", **kw)
        return next(t for t in r.figure().data if t.type == "scatter").marker.sizeref

    assert sizeref(density="contours") == pytest.approx(
        sizeref() / viz.CONTOUR_POINT_SHRINK**2
    )
    assert sizeref(density="hist") == sizeref()


def iris_scatter(**kwargs):
    import plotly.express as px

    return viz.scatter(
        px.data.iris(), "sepal_width", "sepal_length", color="species", **kwargs
    )


def test_a_density_margin_draws_a_filled_curve_per_colour():
    r = iris_scatter(marginal_x="density", marginal_y="histogram")
    fig = r.figure()
    top = [t for t in fig.data if t.xaxis != "x" and t.type == "scatter"]
    right = [t for t in fig.data if t.type == "histogram"]
    assert len(top) == 3 and {t.fill for t in top} == {"tozeroy"}
    assert len(right) == 3  # The other margin keeps its histograms.
    setosa = next(t for t in top if t.name == "setosa")
    assert setosa.y.max() > 0 and min(setosa.x) == 2.3 and max(setosa.x) == 4.4
    assert r.params["marginal_x"] == "density"
    assert "px_kwargs" not in r.values  # Plotly Express has no density margin.
    right_only = iris_scatter(marginal_x=None, marginal_y="density").figure()
    assert {t.fill for t in right_only.data if t.xaxis != "x"} == {"tozerox"}


def test_the_right_margin_is_narrower_than_plotly_express_makes_it():
    layout = iris_scatter(marginal_x="histogram").figure().layout
    right = [
        layout[n].domain
        for n in layout
        if n.startswith("xaxis") and layout[n].domain and layout[n].domain[0] > 0.5
    ]
    top = [
        layout[n].domain
        for n in layout
        if n.startswith("yaxis") and layout[n].domain and layout[n].domain[0] > 0.5
    ]
    assert right and all(d[1] - d[0] <= 0.15 + 1e-9 for d in right)
    assert top and all(d[1] - d[0] >= 0.28 - 1e-9 for d in top)
    boxes = iris_scatter(marginal_x="box").figure().layout
    assert any(
        boxes[n].domain[1] - boxes[n].domain[0] > 0.15
        for n in boxes
        if n.startswith("xaxis") and boxes[n].domain and boxes[n].domain[0] > 0.5
    )  # Boxes side by side get more room.


# -- Heatmap views -------------------------------------------------------------------------
def wine():
    from sklearn.datasets import load_wine

    return load_wine(as_frame=True).frame.drop(columns="target")


def test_clustered_correlations_follow_their_dendrogram():
    from scipy.cluster import hierarchy

    r = viz.heatmap(wine(), show="correlation", cluster_columns=True)
    fig, matrix = r.figure(), r.table("summary")
    heat, *trees = fig.data
    assert heat.type == "heatmap" and len(trees) == 2  # Beside and above.
    assert list(heat.x) == list(heat.y) == [str(c) for c in matrix.columns]
    assert list(matrix.index) == list(matrix.columns)  # Still square and symmetric.
    # The matrix is in the tree's leaf order: rebuild it from 1 - r.
    full = wine().corr()
    tree = hierarchy.linkage(
        __import__("scipy.spatial.distance", fromlist=["squareform"]).squareform(
            (1 - full).clip(lower=0).to_numpy(), checks=False
        ),
        method="average",
    )
    assert list(matrix.columns) == list(full.columns[hierarchy.leaves_list(tree)])
    # Leaves sit at 0..n-1 on axes the size of the matrix.
    n = len(matrix)
    assert fig.layout.xaxis3.range == (-0.5, n - 0.5)
    assert fig.layout.yaxis2.range == (n - 0.5, -0.5)  # Rows run top-down.
    leaves = {round(v, 6) for v in trees[0].x if v is not None and v == int(v)}
    assert leaves <= set(range(n)) and len(leaves) == n
    assert heat.zmin == -1 and heat.zmax == 1 and heat.colorscale[0][1] != "#440154"


def test_correlation_and_clustermap_are_heatmap_shortcuts():
    plain = viz.correlation(wine(), method="spearman")
    assert plain.tool == "viz.correlation" and len(plain.figure().data) == 1
    assert "show='correlation', method='spearman'" in plain.values["code"]
    clustered = viz.clustermap(wine(), linkage="complete")
    assert clustered.tool == "viz.clustermap" and len(clustered.figure().data) == 3
    assert "Ward" in " ".join(
        n.text for n in viz.clustermap(wine(), linkage="ward").notes
    )
    no_trees = viz.heatmap(
        wine(), show="correlation", cluster_columns=True, dendrograms=False
    )
    assert len(no_trees.figure().data) == 1
    absolute = viz.heatmap(
        wine(), show="correlation", cluster_columns=True, variable_distance="absolute"
    )
    assert "1 − |r|" in absolute.title
    with pytest.raises(EDALensError, match="1 − r"):
        viz.heatmap(
            wine(),
            show="correlation",
            cluster_columns=True,
            variable_distance="euclidean",
        )


def test_distances_between_variables_or_observations():
    data = wine()
    variables = viz.heatmap(data, show="distance", colorscale="Blues")
    matrix = variables.table("summary")
    assert matrix.shape == (13, 13) and np.allclose(np.diag(matrix), 0)
    assert np.allclose(matrix, matrix.T) and variables.figure().data[0].colorscale
    rows = viz.heatmap(
        data.iloc[:30], show="distance", between="observations", row_order="cluster"
    )
    assert rows.table("summary").shape == (30, 30) and len(rows.figure().data) == 3
    big = pd.concat([data] * 6, ignore_index=True)  # 1068 rows
    sampled = viz.heatmap(big, show="distance", between="observations")
    assert len(sampled.table("summary")) == viz.MAX_DISTANCE_ROWS
    assert "distance_sampled" in [n.code for n in sampled.notes]


def test_values_view_gets_a_tree_on_each_clustered_axis():
    data = wine().iloc[:40]
    both = viz.heatmap(data, row_order="cluster", cluster_columns=True)
    heat, *trees = both.figure().data
    assert len(trees) == 2 and heat.zmid == 0  # Z-scores on a diverging scale.
    one = viz.heatmap(data, row_order="cluster", variables_on="x").figure()
    assert len(one.data) == 2 and one.data[1].yaxis == "y2"  # Observations on y: left.
    assert viz.heatmap(data).figure().data[0].colorscale  # Unclustered: no trees.
    assert len(viz.heatmap(data).figure().data) == 1


def test_the_heatmap_page_shortcuts_and_views():
    import json

    app = page("heatmap")
    assert not app.exception and "correlation" not in [
        o for s in app.selectbox if s.label == "Plot" for o in s.options
    ]
    show = next(r for r in app.radio if r.label == "Show")
    assert show.value == "Correlation" and len(app.get("plotly_chart")) == 1

    def traces(app):
        return json.loads(app.get("plotly_chart")[0].proto.spec)["data"]

    next(b for b in app.button if b.label == "Clustered").click().run()
    assert next(r for r in app.radio if r.label == "Show").value == "Correlation"
    assert [t["type"] for t in traces(app)] == ["heatmap", "scatter", "scatter"]
    codes = [c.value for c in app.code]
    assert any("show='correlation', cluster_columns=True" in c for c in codes)

    next(b for b in app.button if b.label == "Correlation").click().run()
    assert len(traces(app)) == 1
    assert any("px.imshow" in c.value for c in app.code)  # Plotly code too.

    next(r for r in app.radio if r.label == "Show").set_value("Distance").run()
    next(r for r in app.radio if r.label == "Between").set_value("Observations").run()
    assert not app.exception and traces(app)[0]["type"] == "heatmap"


def test_an_old_clustermap_session_opens_the_clustered_heatmap():
    app = page("clustermap")
    assert not app.exception
    assert app.session_state["_plot_type_selector"] == "heatmap"
    assert next(r for r in app.radio if r.label == "Show").value == "Correlation"
    assert app.session_state["heatmap_cluster_variables"] is True


def test_clustering_many_observations_uses_a_sample():
    data = pd.concat([wine()] * 30, ignore_index=True)  # 5340 rows
    result = viz.heatmap(data, row_order="cluster")
    assert len(result.figure().data[0].x) == 5000
    assert "cluster_sampled" in [n.code for n in result.notes]
