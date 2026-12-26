"""Post-hoc comparisons, assumption checks, chi-square details, PCA and distribution fitting."""

import numpy as np
import pandas as pd
import plotly.express as px
import pytest
from scipy import stats as sps
from streamlit.testing.v1 import AppTest

from edalens.utils import fitting, stats
from edalens.utils.data_processing import OperationError, apply_operation
from edalens.utils.pca import pca

TIPS = px.data.tips()
IRIS = px.data.iris()
IRIS_COLUMNS = ["sepal_length", "sepal_width", "petal_length", "petal_width"]


def test_tukey_matches_statsmodels():
    from statsmodels.stats.multicomp import pairwise_tukeyhsd

    ours = stats.pairwise_comparisons(TIPS, "total_bill", "day", stats.TUKEY)
    reference = pd.DataFrame(
        pairwise_tukeyhsd(TIPS.total_bill, TIPS.day).summary().data[1:],
        columns=["g1", "g2", "diff", "p", "lower", "upper", "reject"],
    )
    for _, ref in reference.iterrows():
        row = ours[
            ours.Comparison.isin([f"{ref.g2} - {ref.g1}", f"{ref.g1} - {ref.g2}"])
        ].iloc[0]
        sign = 1 if row.Comparison == f"{ref.g2} - {ref.g1}" else -1
        assert row.Difference == pytest.approx(sign * ref["diff"], abs=1e-3)
        assert sorted([row.Lower, row.Upper]) == pytest.approx(
            sorted([sign * ref.lower, sign * ref.upper]), abs=1e-3
        )
        assert row["p-value (adj.)"] == pytest.approx(ref.p, abs=1e-3)


@pytest.mark.parametrize("method", stats.PAIRWISE_METHODS)
def test_every_method_gives_consistent_intervals(method):
    table = stats.pairwise_comparisons(TIPS, "total_bill", "day", method, 0.95)
    assert len(table) == 6
    assert ((table.Lower <= table.Difference) & (table.Difference <= table.Upper)).all()
    assert table["p-value (adj.)"].between(0, 1).all()
    assert (table.Significant == (table["p-value (adj.)"] < 0.05)).all()


def test_wider_intervals_at_higher_confidence():
    width = lambda c: (lambda t: (t.Upper - t.Lower).mean())(  # noqa: E731
        stats.pairwise_comparisons(TIPS, "total_bill", "day", stats.GAMES_HOWELL, c)
    )
    assert width(0.99) > width(0.95) > width(0.90)


def test_holm_matches_statsmodels():
    from statsmodels.stats.multitest import multipletests

    p = [0.01, 0.04, 0.03, 0.2]
    assert np.allclose(stats.holm(p), multipletests(p, method="holm")[1])


def test_penguin_flipper_differences_are_all_significant():
    rng = np.random.default_rng(1)
    frame = pd.DataFrame(
        {
            "species": np.repeat(["Adelie", "Chinstrap", "Gentoo"], 60),
            "flipper": np.concatenate(
                [rng.normal(190, 6, 60), rng.normal(196, 7, 60), rng.normal(217, 6, 60)]
            ),
        }
    )
    table = stats.pairwise_comparisons(frame, "flipper", "species")
    assert table.Significant.all()
    assert list(table.Comparison) == [
        "Chinstrap - Adelie",
        "Gentoo - Adelie",
        "Gentoo - Chinstrap",
    ]


def test_assumption_checks():
    table, w, p = stats.assumption_checks(TIPS, "total_bill", "day")
    assert (
        list(table.day) == ["Sun", "Sat", "Thur", "Fri"]
        and not table["Looks normal"].any()
    )
    expected = sps.levene(
        *[g.total_bill for _, g in TIPS.groupby("day", sort=False)], center="median"
    )
    assert w == pytest.approx(expected.statistic) and p == pytest.approx(
        expected.pvalue
    )


def test_chi_square_details():
    details = stats.chi_square_details(TIPS, "sex", "smoker")
    assert details["expected"].to_numpy().sum() == pytest.approx(len(TIPS))
    assert "fisher" in details and 0 <= details["fisher"][1] <= 1
    assert "fisher" not in stats.chi_square_details(TIPS, "day", "smoker")
    # For a 2 x 2 table, every adjusted residual has the same size: sqrt(chi² without correction).
    chi2 = sps.chi2_contingency(details["observed"], correction=False)[0]
    assert np.allclose(np.abs(details["residuals"].to_numpy()), np.sqrt(chi2))


def test_pca_matches_scikit_learn():
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    result = pca(IRIS, IRIS_COLUMNS)
    reference = PCA().fit(StandardScaler().fit_transform(IRIS[IRIS_COLUMNS]))
    assert np.allclose(result.explained, reference.explained_variance_ratio_)
    assert np.allclose(
        np.abs(result.loadings.to_numpy()), np.abs(reference.components_.T)
    )
    assert np.allclose((result.correlations() ** 2).sum(axis=1), 1)
    with pytest.raises(ValueError):
        pca(IRIS.assign(k=1.0), IRIS_COLUMNS + ["k"])


def test_pca_scores_step_adds_columns_and_refuses_duplicates():
    out = apply_operation(
        IRIS, {"type": "pca_scores", "columns": IRIS_COLUMNS, "n_components": 2}
    )
    assert list(out.columns[-2:]) == ["PC1", "PC2"]
    assert out.PC1.var() == pytest.approx(pca(IRIS, IRIS_COLUMNS).eigenvalues[0])
    with pytest.raises(OperationError):
        apply_operation(
            out, {"type": "pca_scores", "columns": IRIS_COLUMNS, "n_components": 2}
        )


def test_continuous_fits_match_scipy():
    rng = np.random.default_rng(0)
    x = rng.gamma(3, 2, 400)
    fits, problems = fitting.fit_continuous(x, ["Gamma", "Normal", "Exponential"])
    gamma = next(f for f in fits if f.name == "Gamma")
    params = sps.gamma.fit(x)
    assert gamma.metrics["KS p-value"] == pytest.approx(
        sps.kstest(x, sps.gamma.cdf, args=params).pvalue
    )
    assert fitting.ranking(fits, "AIC").iloc[0].Distribution == "Gamma"
    fixed, _ = fitting.fit_continuous(x, ["Gamma"], fix_loc_at_zero=True)
    assert fixed[0].params["loc"] == 0 and fixed[0].metrics["Parameters"] == 2


def test_discrete_fits_and_chi_square():
    rng = np.random.default_rng(0)
    x = rng.poisson(4, 500)
    assert fitting.is_discrete(pd.Series(x)) and not fitting.is_discrete(
        pd.Series(x + 0.5)
    )
    fits, problems = fitting.fit_discrete(x, fitting.DISCRETE)
    poisson = next(f for f in fits if f.name == "Poisson")
    assert poisson.params["λ"] == pytest.approx(x.mean())
    assert poisson.metrics["χ² p-value"] > 0.05
    assert any(p.startswith("Bernoulli") for p in problems)
    with pytest.raises(ValueError):
        fitting.fit_discrete(x + 0.5, ["Poisson"])


def test_probabilities_include_the_boundaries():
    dist = sps.poisson(5)
    assert fitting.probability(dist, "P(X ≤ a)", 5, discrete=True) == pytest.approx(
        dist.cdf(5)
    )
    assert fitting.probability(dist, "P(X ≥ a)", 5, discrete=True) == pytest.approx(
        1 - dist.cdf(4)
    )
    assert fitting.probability(
        dist, "P(a ≤ X ≤ b)", 5, 8, discrete=True
    ) == pytest.approx(dist.cdf(8) - dist.cdf(4))
    assert fitting.probability(
        sps.norm(), "P(a ≤ X ≤ b)", -1.96, 1.96
    ) == pytest.approx(0.95, abs=1e-3)
    assert fitting.empirical_probability([1, 2, 3, 4], "P(a ≤ X ≤ b)", 2, 3) == 0.5


def page():
    from edalens.views.statistics import statistics

    statistics()


def stats_app(frame) -> AppTest:
    app = AppTest.from_function(page, default_timeout=60)
    app.session_state["filtered_df"] = frame
    app.session_state["raw_df"] = frame
    app.session_state["operations"] = []
    app.session_state["current_numeric_cols"] = frame.select_dtypes(
        "number"
    ).columns.tolist()
    app.session_state["current_categorical_cols"] = frame.select_dtypes(
        exclude="number"
    ).columns.tolist()
    return app


@pytest.mark.parametrize("section", ["Compare groups", "PCA", "Distributions"])
def test_sections_run(section):
    app = stats_app(TIPS)
    app.run()
    app.radio(key="stats_section").set_value(section)
    app.run()
    assert not app.exception and app.get("plotly_chart")


def test_pca_leaves_ids_out_and_adds_scores():
    app = stats_app(IRIS)
    app.run()
    app.radio(key="stats_section").set_value("PCA")
    app.run()
    assert (
        "species_id" in app.multiselect(key="stats_pca_columns").value
    )  # Not an ID: values repeat.
    app.button(key="stats_pca_add").click()
    app.run()
    assert not app.exception and "PC2" in app.session_state["filtered_df"].columns


def test_distribution_calculator_with_typed_parameters():
    app = stats_app(TIPS)
    app.run()
    app.radio(key="stats_section").set_value("Distributions")
    app.run()
    app.selectbox(key="stats_fit_column").set_value("size")
    app.run()
    assert app.radio(key="stats_fit_kind_size").value.startswith("Discrete")
    app.selectbox(key="stats_prob_dist").set_value("Poisson")
    app.radio(key="stats_prob_source").set_value("Typed")
    app.run()
    app.number_input(key="stats_prob_param_size_Poisson_λ").set_value(2.0)
    app.number_input(key="stats_prob_a_size_True").set_value(2.0)
    app.run()
    assert not app.exception
    model = next(m for m in app.metric if m.label.endswith("model"))
    assert float(model.value) == pytest.approx(sps.poisson(2).cdf(2), abs=1e-4)


def test_fitted_curves_follow_the_kind_of_data():
    app = stats_app(TIPS)
    app.run()
    app.radio(key="stats_section").set_value("Distributions")
    app.run()

    def shown():
        picker = app.multiselect(key="stats_fit_shown")
        assert not app.exception and set(picker.value) <= set(picker.options)
        return picker.value

    assert len(shown()) == 3
    app.selectbox(key="stats_fit_column").set_value("size")  # Counts: other distributions.
    app.run()
    assert shown() == list(app.multiselect(key="stats_fit_shown").options)[:3]
    app.multiselect(key="stats_fit_shown").set_value(["Poisson"])
    app.run()
    app.selectbox(key="stats_prob_dist").set_value("Poisson")  # Another control keeps the choice.
    app.run()
    assert shown() == ["Poisson"]
    app.multiselect(key="stats_fit_shown").set_value([])  # No curves, when the user removes them.
    app.run()
    app.selectbox(key="stats_prob_dist").set_value("Binomial")
    app.run()
    assert shown() == []
    app.multiselect(key="stats_fit_shown").set_value(["Poisson"])
    app.run()
    app.multiselect(key="stats_fit_discrete").set_value(["Geometric"])
    app.run()
    assert shown() == ["Geometric"]


def test_pca_default_skips_row_numbers():
    app = stats_app(IRIS.assign(rowid=range(1, len(IRIS) + 1)))
    app.run()
    app.radio(key="stats_section").set_value("PCA")
    app.run()
    assert "rowid" not in app.multiselect(key="stats_pca_columns").value


def test_pickers_start_on_a_measurement_not_a_row_number():
    app = stats_app(TIPS.assign(rowid=range(len(TIPS)))[["rowid", *TIPS.columns]])
    app.run()
    app.radio(key="stats_section").set_value("Compare groups")
    app.run()
    assert app.selectbox(key="stats_value").value == "total_bill"
    app.radio(key="stats_section").set_value("Distributions")
    app.run()
    assert app.selectbox(key="stats_fit_column").value == "total_bill"
    app.radio(key="stats_section").set_value("Outliers")
    app.run()
    assert "rowid" not in app.multiselect(key="stats_outlier_columns").value
