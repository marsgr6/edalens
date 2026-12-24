"""Problems found by comparing EDALens with R and by running every page's exported code: a test or more for each."""

import numpy as np
import pandas as pd
import pytest

import edalens as eda
from edalens.utils import codegen


def penguin_like() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        {
            "species": pd.Series(list("ABC") * 20),
            "sex": pd.Series(["m", "f"] * 30),
            "mass": rng.normal(4000, 300, 60),
            "bill": rng.normal(40, 4, 60),
            "wing": rng.normal(200, 9, 60),
        }
    )
    frame.loc[[3, 4], "bill"] = np.nan
    frame.loc[[4, 9, 11], "wing"] = np.nan
    return frame


def short_series(n: int, freq: str = "MS") -> pd.DataFrame:
    dates = pd.date_range("2020-01-01", periods=n, freq=freq)
    return pd.DataFrame({"date": dates, "a": np.arange(n) % 5 + 0.1 * np.arange(n)})


# 1. PCA without standardizing
def test_unstandardized_pca_reports_real_correlations():
    frame = penguin_like().dropna()
    columns = ["mass", "bill", "wing"]
    result = eda.stats.pca(frame, columns, standardize=False)
    loadings = result.table("loadings").set_index("Variable")
    scores = result.table("scores")
    for variable in columns:
        for pc in loadings:
            real = np.corrcoef(frame[variable], scores[pc])[0, 1]
            assert loadings.loc[variable, pc] == pytest.approx(real, abs=1e-9)


# 2. Distribution fits with a spike on a repeated value
def test_a_log_normal_with_a_spike_on_the_zeros_is_not_the_best_by_aic():
    values = pd.Series(
        [0.0] * 12 + list(np.random.default_rng(1).gamma(1.2, 12, 130).round())
    )
    names = ["Normal", "Log-normal", "Exponential"]
    result = eda.stats.fit_distribution(
        values, candidates=names, discrete=False, metric="aic"
    )
    table = result.table("ranking").set_index("Distribution")
    assert set(table.index) == set(names) and table.index[-1] == "Log-normal"
    assert (
        table.loc["Log-normal", ["AIC", "BIC"]].isna().all()
        and table["KS D"].notna().all()
    )
    assert any(
        "Log-normal" in n.text and "one value (0)" in n.text for n in result.notes
    )


def test_ordinary_fits_are_all_kept():
    values = pd.Series(np.random.default_rng(1).lognormal(1, 0.5, 300))
    names = ["Normal", "Log-normal", "Gamma", "Weibull", "Exponential"]
    result = eda.stats.fit_distribution(values, candidates=names, discrete=False)
    table = result.table("ranking")
    assert set(table["Distribution"]) == set(names) and table["AIC"].notna().all()


# 3. Prophet's simulated bands
@pytest.mark.parametrize("tool", ["forecast", "changepoints"])
def test_prophet_gives_the_same_chart_twice_and_leaves_numpys_seed_alone(tool):
    pytest.importorskip("prophet")
    frame = short_series(60)
    np.random.seed(5)
    expected = np.random.random()
    np.random.seed(5)
    first = getattr(eda.ts, tool)(frame, date="date", variables="a")
    assert np.random.random() == expected
    second = getattr(eda.ts, tool)(frame, date="date", variables="a")
    assert first.figure().to_json() == second.figure().to_json()


# 4. Catplot with a Size column
@pytest.mark.parametrize("kind", ["strip", "swarm"])
@pytest.mark.parametrize("facet", [None, "sex"])
def test_catplot_sizes_points_on_one_scale(kind, facet):
    frame = penguin_like()
    fig = eda.viz.catplot(
        frame,
        x="species",
        y="mass",
        color="sex",
        size="bill",
        kind=kind,
        facet_col=facet,
    ).figure()
    assert sum(len(t.x) for t in fig.data) == frame["bill"].notna().sum()
    assert len({t.marker.sizeref for t in fig.data}) == 1
    largest = max(np.max(t.marker.size) for t in fig.data)
    assert np.sqrt(2 * largest / fig.data[0].marker.sizeref) == pytest.approx(15)
    assert fig.data[0].marker.sizemode == "area"


@pytest.mark.parametrize("facet", [None, "sex"])
def test_jittered_catplot_keeps_the_category_names(facet):
    fig = eda.viz.catplot(
        penguin_like(),
        x="species",
        y="mass",
        size="bill",
        kind="swarm",
        facet_col=facet,
    ).figure()
    assert list(fig.layout.xaxis.ticktext) == ["A", "B", "C"]
    assert list(fig.layout.xaxis.tickvals) == [0, 1, 2]


# 5. Missing-data charts with pandas 3 (read-only arrays)
@pytest.mark.parametrize("kind", ["heatmap", "dendrogram"])
def test_missingness_charts_do_not_write_into_pandas_arrays(kind):
    assert eda.viz.missing(penguin_like(), kind=kind).figure().data


# 6. A rolling window of 1
def test_a_rolling_window_of_one_is_no_smoothing():
    frame = short_series(40, "D")
    one = eda.ts.plot(frame, date="date", variables="a", smooth=1).figure()
    none = eda.ts.plot(frame, date="date", variables="a").figure()
    assert one.to_json() == none.to_json()


# 7. and 8. Too few periods
@pytest.mark.parametrize("n", [1, 2])
def test_changepoints_of_a_very_short_series_explain_the_problem(monkeypatch, n):
    monkeypatch.setenv("EDALENS_PROPHET", "lite")
    result = eda.ts.changepoints(short_series(n), date="date", variables="a")
    assert not result.figures and len(result.table("changepoints")) == 0
    assert any("at least 3" in note.text for note in result.notes)


def test_changepoints_keep_the_variables_that_can_be_fitted(monkeypatch):
    monkeypatch.setenv("EDALENS_PROPHET", "lite")
    frame = short_series(40)
    frame["b"] = frame["a"].where(frame.index < 2)
    result = eda.ts.changepoints(frame, date="date", variables=["a", "b"])
    assert result.figures and list(result.values["by_variable"]) == ["a"]
    assert any(note.text.startswith("b:") for note in result.notes)


@pytest.mark.parametrize("section", ["Forecasting", "Changepoint Analysis"])
def test_the_page_explains_a_series_too_short_for_the_section(monkeypatch, section):
    import sys

    import edalens.views.time_series  # noqa: F401  (before the platform is faked)
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("EDALENS_PROPHET", "lite")
    monkeypatch.setattr(
        sys, "platform", "emscripten"
    )  # The menu as a radio, which AppTest can use.

    def page():
        from edalens.views.time_series import time_series_analysis

        time_series_analysis()

    app = AppTest.from_function(page, default_timeout=60)
    app.session_state["filtered_df"] = short_series(2)
    app.session_state["data_loaded"] = True
    app.session_state["data_version"] = 1
    app.run()
    menu = next(r for r in app.sidebar.radio if section in r.options)
    menu.set_value(section).run()
    assert not app.exception
    assert any("at least" in w.value.lower() for w in app.warning)


# 9. The hourly calendar of many years
def test_the_hourly_calendar_draws_every_month_of_many_years():
    pytest.importorskip("plotly_calheatmap")
    dates = pd.date_range("2015-01-01", "2022-12-31 23:00", freq="h")
    frame = pd.DataFrame({"date": dates, "a": dates.hour + dates.month})
    fig = eda.ts.calendar(frame, date="date", variables="a", kind="hourly").figure()
    assert len(fig.data) == 8 * 12
    march = fig.data[2]  # Each cell is that hour of that day.
    assert np.asarray(march.z).shape == (24, 31) and np.asarray(march.z)[5, 10] == 5 + 3
    titles = [a.text for a in fig.layout.annotations]
    assert titles[0] == "Jan 2015" and titles[-1] == "Dec 2022"


# 10. The Plotly code of a scatter whose Size column has missing values
def test_scatter_code_drops_rows_without_a_size(tmp_path, monkeypatch):
    frame = penguin_like()
    frame["change"] = frame["bill"] - 40
    frame.to_csv(tmp_path / "processed_dataset.csv", index=False)
    monkeypatch.chdir(tmp_path)
    for size in ("bill", "change"):  # Missing values; missing and negative values.
        code = codegen.simple(
            "scatter",
            prep=codegen.size_block(frame, size),
            x="mass",
            y="wing",
            size=size,
        )
        space: dict = {}
        exec(code.replace("fig.show()", ""), space)
        assert len(space["fig"].data[0].x) == frame[size].notna().sum()
    assert (
        codegen.size_block(frame, "mass") is None
        and codegen.size_block(frame, None) is None
    )


# Found on a long hourly table, after 0.5.10
def test_a_long_missing_data_matrix_is_drawn_in_blocks():
    rows = 76_272  # Drawn row by row, browsers left this one blank.
    frame = pd.DataFrame(
        {"a": np.ones(rows), "b": np.ones(rows)},
        index=pd.date_range("2008", periods=rows, freq="h"),
    )
    frame.iloc[:32, 1] = np.nan
    fig = eda.viz.missing(frame).figure()
    z = np.asarray(fig.data[0].z)
    assert len(z) == 4767 and "each 16 rows" in fig.layout.title.text
    assert z[:3, 1].tolist() == [0, 0, 1] and z[:, 0].min() == 1
    assert pd.Timestamp(fig.data[0].y[1]) == frame.index[16]
    small = eda.viz.missing(frame.head(5000)).figure()
    assert len(small.data[0].z) == 5000 and "1 = Present" in small.layout.title.text
