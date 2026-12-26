"""Group comparisons: tests that cannot be computed, unequal variances, significance and signs."""

import numpy as np
import pandas as pd
import plotly.express as px
import pytest
from scipy import stats as sps

import edalens as eda
from edalens.utils import stats

TIPS = px.data.tips()


def groups(k=2, n=20, shift=0.0, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    names = list("ABCD")[:k]
    values = np.concatenate([rng.normal(-shift * i, 1, n) for i in range(k)])
    return pd.DataFrame({"v": values, "g": np.repeat(names, n)})


# -- A test that cannot be computed is not "no difference" -------------------------------
@pytest.mark.parametrize("k", [2, 3])
@pytest.mark.parametrize("equal_var", [False, True])
@pytest.mark.parametrize(
    "change, reason",
    [
        (lambda d: d.assign(v=d.v.where(d.index != 3, np.inf)), "infinite"),
        (lambda d: d.assign(v=1.0), "same"),
        (lambda d: d.assign(v=d.g.map({"A": 1.0, "B": 2.0, "C": 3.0})), "vary within"),
    ],
    ids=["infinite", "constant", "constant-per-group"],
)
def test_a_test_without_a_p_value_says_so(k, equal_var, change, reason):
    r = eda.stats.compare(change(groups(k)), "v", "g", equal_var=equal_var)
    sentence = r.values["sentence"]
    assert "could not be computed" in sentence and reason in sentence
    assert "significant" not in sentence and "nan" not in sentence.lower()
    assert r.values["significant"] is None
    assert "nan" not in r.figure("groups").layout.title.text.lower()


@pytest.mark.parametrize("k", [2, 3])
def test_a_constant_column_in_a_rank_test_is_never_significant(k):
    r = eda.stats.compare(groups(k).assign(v=1.0), "v", "g", test="rank")
    assert not r.values["significant"] and "(large)" not in r.values["sentence"]


def test_pairs_without_variation_are_not_significant():
    for method in stats.PAIRWISE_METHODS:
        table = stats.pairwise_comparisons(groups(3).assign(v=1.0), "v", "g", method)
        assert not table["Significant"].any()
        assert not (table["p-value (adj.)"] < 0.05).any()


# -- Unequal variances -------------------------------------------------------------------
def test_welch_anova_matches_statsmodels():
    from statsmodels.stats.oneway import anova_oneway

    result = stats.compare_groups(TIPS, "total_bill", "day")
    samples = [g.total_bill for _, g in TIPS.groupby("day", sort=False)]
    expected = anova_oneway(samples, use_var="unequal", welch_correction=True)
    assert result.test == "Welch's ANOVA"
    assert result.statistic == pytest.approx(expected.statistic)
    assert result.p_value == pytest.approx(expected.pvalue)


def test_classic_tests_on_request():
    samples = [g.total_bill for _, g in TIPS.groupby("day", sort=False)]
    r = eda.stats.compare(TIPS, "total_bill", "day", equal_var=True)
    assert r.values["result"].test == "One-way ANOVA"
    assert r.values["p_value"] == pytest.approx(sps.f_oneway(*samples).pvalue)
    assert r.params["posthoc"] == "tukey"
    r = eda.stats.compare(groups(2), "v", "g", equal_var=True)
    a, b = (g.v for _, g in groups(2).groupby("g"))
    assert r.values["result"].test == "Student's t-test"
    assert r.values["p_value"] == pytest.approx(sps.ttest_ind(a, b).pvalue)


def test_default_keeps_false_positives_near_five_percent():
    rng = np.random.default_rng(0)
    hits = 0
    for _ in range(600):  # No real difference; the smallest group varies the most.
        parts = [rng.normal(0, 5, 10), rng.normal(0, 1, 50), rng.normal(0, 1, 50)]
        frame = pd.DataFrame(
            {"v": np.concatenate(parts), "g": np.repeat(list("ABC"), (10, 50, 50))}
        )
        hits += bool(stats.compare_groups(frame, "v", "g").significant)
    assert hits / 600 < 0.09  # The classic ANOVA gives about 0.38 here.


def test_a_note_when_levene_fails_and_equal_variances_are_assumed():
    rng = np.random.default_rng(0)
    parts = [rng.normal(0, 5, 40), rng.normal(0, 1, 40), rng.normal(0, 1, 40)]
    frame = pd.DataFrame({"v": np.concatenate(parts), "g": np.repeat(list("ABC"), 40)})
    codes = lambda **k: {n.code for n in eda.stats.compare(frame, "v", "g", **k).notes}  # noqa: E731
    assert "unequal_variances" in codes(equal_var=True)
    assert "unequal_variances" in codes(posthoc="tukey")
    assert "unequal_variances" not in codes()
    assert "unequal_variances" not in codes(test="rank")


# -- "Significant" agrees with the adjusted p-value ----------------------------------------
@pytest.mark.parametrize("confidence", [0.90, 0.95, 0.99])
@pytest.mark.parametrize("method", stats.PAIRWISE_METHODS)
def test_significant_follows_the_adjusted_p_value(method, confidence):
    # The rank-based method had the error; the other two are slow (SciPy's distribution).
    for seed in range(25 if method == stats.RANK_PAIRS else 6):
        frame = groups(4, 15, 0.35, seed)
        table = stats.pairwise_comparisons(frame, "v", "g", method, confidence)
        expected = table["p-value (adj.)"] < 1 - confidence
        assert (table["Significant"] == expected).all(), seed


# -- One direction for every effect size -----------------------------------------------------
@pytest.mark.parametrize("higher", ["A", "B"])
def test_effect_sizes_share_one_sign_and_name_the_higher_group(higher):
    frame = groups(2, 20, 3 if higher == "A" else -3)
    for test in ("parametric", "rank"):
        r = eda.stats.compare(frame, "v", "g", test=test)
        assert (r.values["result"].effect > 0) == (higher == "A")
        assert f"{higher} higher" in r.values["sentence"]


def test_a_negative_epsilon_squared_is_negligible():
    frame = pd.DataFrame(
        {"v": np.tile(np.arange(10.0), 3), "g": np.repeat(list("ABC"), 10)}
    )
    result = stats.compare_groups(frame, "v", "g", stats.NONPARAMETRIC)
    assert result.effect < 0 and result.effect_label == "negligible"


def test_many_groups_can_be_compared():
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        {"v": rng.normal(size=250), "g": [f"g{i}" for i in range(50)] * 5}
    )
    r = eda.stats.compare(frame, "v", "g", posthoc=None)
    assert len(r.figure("qq").data) == 100  # Points and a line per group.
