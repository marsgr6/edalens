"""edalens.stats: the Statistics tools as plain functions (no Streamlit)."""

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from scipy import stats as scipy_stats

import edalens.stats as st
from edalens.result import EDALensError, Result


def frame() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    n = 240
    group = np.repeat(["a", "b", "c"], n // 3)
    shift = {"a": 0.0, "b": 0.0, "c": 2.0}
    x = rng.normal(0, 1, n) + np.array([shift[g] for g in group])
    return pd.DataFrame(
        {
            "id": np.arange(n),
            "x": x,
            "y": 2 * x + rng.normal(0, 0.5, n),
            "z": rng.normal(10, 2, n),
            "count": rng.poisson(3, n),
            "group": group,
            "flag": rng.choice(["yes", "no"], n),
        }
    )


def test_summary_counts_duplicates():
    df = pd.concat([frame(), frame().head(3)], ignore_index=True)
    r = st.summary(df)
    assert r.values["duplicate_rows"] == 3 and len(r.table("duplicates")) == 6
    assert [n.code for n in r.notes] == ["duplicates"]
    assert set(r.table("summary").iloc[:, 0]) >= {"x", "group"}


@pytest.mark.parametrize("test, name", [("parametric", "ANOVA"), ("rank", "Kruskal")])
def test_compare_finds_the_shifted_group(test, name):
    r = st.compare(frame(), "x", "group", test=test)
    assert name in r.values["result"].test and r.values["significant"]
    assert {"groups", "pairwise", "qq"} <= set(r.figures)
    pairs = r.table("pairwise").set_index("Comparison")
    assert (
        pairs["Significant"].sum() == 2
    )  # c differs from a and b; a and b do not differ.


def test_compare_two_groups_matches_welch():
    df = frame()[lambda d: d.group != "c"]
    r = st.compare(df, "x", "group", posthoc=None, assumptions=False)
    expected = scipy_stats.ttest_ind(
        df.x[df.group == "a"], df.x[df.group == "b"], equal_var=False
    )
    assert r.values["p_value"] == pytest.approx(expected.pvalue)
    assert list(r.figures) == ["groups"]


def test_compare_posthoc_auto_follows_the_test():
    assert st.compare(frame(), "x", "group").params["posthoc"] == "games-howell"
    assert (
        st.compare(frame(), "x", "group", test="rank").params["posthoc"] == "rank-pairs"
    )


def test_association_of_two_categorical_columns():
    r = st.association(frame(), "group", "flag")
    assert {"observed", "expected", "residuals"} <= set(
        r.tables
    ) and "residuals" in r.figures
    assert "fisher" not in r.values  # 3 × 2, not 2 × 2.
    two_by_two = frame().assign(big=lambda d: np.where(d.x > 0, "high", "low"))
    assert "fisher" in st.association(two_by_two, "flag", "big").values
    with pytest.raises(EDALensError, match="two different"):
        st.association(frame(), "flag", "flag")


def test_correlations_leave_ids_out_by_default():
    r = st.correlations(frame())
    assert "id" not in r.table("r").columns and r.table("r").loc["x", "y"] > 0.9
    top = r.table("top_pairs").iloc[0]
    assert {top.iloc[0], top.iloc[1]} == {"x", "y"} and top["Significant"]
    assert (
        st.correlations(frame(), ["x", "z"], method="spearman").params["method"]
        == "spearman"
    )


def test_cramers_v_picks_categorical_columns():
    r = st.cramers_v(frame())
    assert list(r.table().columns) == ["group", "flag"]


def test_outliers_flag_planted_values():
    df = frame()
    df.loc[5, "z"] = 100
    r = st.outliers(df, ["z"], method="zscore")
    assert 5 in r.table("flagged").index and r.values["rows_flagged"] >= 1
    assert r.params["threshold"] == 3.0


def test_pca_matches_scikit_learn():
    from sklearn.decomposition import PCA

    df = frame()
    r = st.pca(df, ["x", "y", "z"], standardize=False, color="group")
    expected = PCA().fit(df[["x", "y", "z"]]).explained_variance_ratio_
    assert r.table("variance")["Variance %"].to_numpy() / 100 == pytest.approx(expected)
    assert {"scree", "biplot", "loadings"} == set(r.figures)
    assert r.values["rule"] == "80% of the variance"


def test_pca_refuses_a_missing_component():
    with pytest.raises(EDALensError, match="No component 'PC9'"):
        st.pca(frame(), ["x", "y"], x="PC9")


def test_normal_data_ranks_normal_first_and_counts_are_discrete():
    rng = np.random.default_rng(3)
    r = st.fit_distribution(pd.Series(rng.normal(5, 1, 500), name="v"), metric="aic")
    assert r.table("ranking").loc[0, "Distribution"] == "Normal"
    assert {"density", "cdf", "qq"} == set(r.figures)
    counts = st.fit_distribution(frame(), "count")
    assert counts.values["discrete"] and counts.params["metric"] == "aic"


def test_unknown_distributions_are_refused():
    with pytest.raises(EDALensError, match="Unknown continuous distribution"):
        st.fit_distribution(frame(), "x", candidates=["Banana"])


def test_probability_from_a_fit_and_from_typed_parameters():
    fit = st.fit_distribution(frame(), "z", candidates=["Normal"])
    r = st.probability(fit, "le", 10)
    assert (
        r.values["p"] == pytest.approx(0.5, abs=0.06) and 0 < r.values["empirical"] < 1
    )
    typed = st.probability(
        "Normal", "between", -1.96, 1.96, params={"loc": 0, "scale": 1}
    )
    assert typed.values["p"] == pytest.approx(0.95, abs=1e-3)
    assert st.probability(
        "Normal", "quantile", q=0.975, params={"loc": 0, "scale": 1}
    ).values["x"] == pytest.approx(1.96, abs=1e-2)
    with pytest.raises(EDALensError, match="Give a"):
        st.probability(fit, "between", 1)


TOOLS = [
    ("summary", (), {}),
    ("compare", ("x", "group"), {}),
    ("association", ("group", "flag"), {}),
    ("correlations", (), {}),
    ("cramers_v", (), {}),
    ("outliers", (), {}),
    ("pca", (), {}),
    ("fit_distribution", ("z",), {}),
]


@pytest.mark.parametrize("name, args, kwargs", TOOLS, ids=[t[0] for t in TOOLS])
def test_every_tool_returns_a_result_that_renders(name, args, kwargs):
    result = getattr(st, name)(frame(), *args, **kwargs)
    assert isinstance(result, Result) and result.tool == f"stats.{name}"
    assert result.tables
    page = result.to_html(embed_plotly=False)
    assert page.count("plotly-graph-div") >= len(result.figures)
    assert len(result.to_report().items) == len(result.figures) + len(result.tables)


@pytest.mark.parametrize(
    "call, message",
    [
        (lambda: st.compare(frame(), "nope", "group"), "No column 'nope'"),
        (lambda: st.compare(frame(), "group", "flag"), "needs a numeric column"),
        (lambda: st.compare(frame(), "x", "group", test="bayes"), "Unknown test"),
        (lambda: st.summary(frame(), outliers="mad"), "Unknown outliers"),
        (lambda: st.correlations(frame(), ["x"]), "at least two"),
    ],
)
def test_bad_input_explains_itself(call, message):
    with pytest.raises(EDALensError, match=message):
        call()


def test_the_tools_do_not_import_streamlit():
    code = (
        "import sys, numpy as np, pandas as pd, edalens.stats as st\n"
        "df = pd.DataFrame({'x': np.arange(30.0) % 7, 'y': np.arange(30.0), 'g': list('ab') * 15})\n"
        "st.summary(df); st.compare(df, 'x', 'g'); st.pca(df, ['x', 'y']); st.fit_distribution(df, 'y')\n"
        "assert 'streamlit' not in sys.modules\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
