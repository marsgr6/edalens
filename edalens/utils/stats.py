"""Statistics behind the Statistics page; Streamlit-free so they can be unit-tested.

- ``summary_table``: one row per column (type, missing, unique, mean, median, sd,
  skew, outliers) and ``duplicate_rows``.
- ``compare_groups``: a numeric column across the levels of a categorical one
  (Welch's t-test / ANOVA or Mann-Whitney / Kruskal-Wallis, with an effect size).
- ``chi_square``: two categorical columns, with Cramér's V.
- ``correlations``: Pearson / Spearman / Kendall with p-values, top pairs, and
  ``cramers_v_matrix`` for categorical columns.
- ``outlier_mask``: rows flagged by the IQR rule or by z-scores.
- ``pairwise_comparisons``: post-hoc differences between every pair of groups with
  simultaneous confidence intervals (Tukey HSD, Games-Howell, or Mann-Whitney with
  Holm-adjusted p-values and Hodges-Lehmann shifts); ``assumption_checks``:
  Shapiro-Wilk per group and Levene's test; ``chi_square_details``: expected
  counts, adjusted residuals and Fisher's exact test for 2 x 2 tables.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from itertools import combinations
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from pandas.api import types as ptypes
from scipy import stats

ALPHA = 0.05
OUTLIER_METHODS = ("IQR", "Z-score")
DEFAULT_THRESHOLDS = {"IQR": 1.5, "Z-score": 3.0}
CORRELATION_METHODS = ("pearson", "spearman", "kendall")
PARAMETRIC = "Parametric (t-test / ANOVA)"
NONPARAMETRIC = "Rank-based (Mann-Whitney / Kruskal-Wallis)"
GROUP_TESTS = (PARAMETRIC, NONPARAMETRIC)


def _numeric(series: pd.Series) -> bool:
    return ptypes.is_numeric_dtype(series) and not ptypes.is_bool_dtype(series)


def column_kind(series: pd.Series) -> str:
    if ptypes.is_bool_dtype(series):
        return "boolean"
    if _numeric(series):
        return "numeric"
    if ptypes.is_datetime64_any_dtype(series):
        return "datetime"
    return "categorical"


def numeric_columns(frame: pd.DataFrame) -> list:
    return [c for c in frame.columns if _numeric(frame[c])]


def categorical_columns(frame: pd.DataFrame) -> list:
    return [c for c in frame.columns if column_kind(frame[c]) in ("categorical", "boolean")]


def looks_like_id(series: pd.Series) -> bool:
    """Whole numbers, all different, in steps of 1 once sorted: a row number or an ID."""
    values = pd.to_numeric(series, errors="coerce").dropna()
    if len(values) < 3 or not values.is_unique or not np.allclose(values, np.round(values)):
        return False
    return bool((np.diff(np.sort(values.to_numpy())) == 1).all())


def measure_columns(frame: pd.DataFrame, numeric: Optional[Sequence[str]] = None) -> list:
    """Numeric columns that are measurements, not row numbers or IDs (all of them if none is)."""
    numeric = numeric_columns(frame) if numeric is None else list(numeric)
    return [c for c in numeric if not looks_like_id(frame[c])] or list(numeric)


# -- Summary ----------------------------------------------------------------------
def outlier_mask(
    frame: pd.DataFrame,
    columns: Sequence[str],
    method: str = "IQR",
    threshold: Optional[float] = None,
) -> pd.DataFrame:
    """True where a value is an outlier in its column (one boolean column per column).

    IQR: below Q1 - k·IQR or above Q3 + k·IQR (k = 1.5 by default).
    Z-score: |value - mean| / sd above k (3 by default). Missing values are never outliers.
    """
    k = DEFAULT_THRESHOLDS[method] if threshold is None else threshold
    flags = {}
    for column in columns:
        values = pd.to_numeric(frame[column], errors="coerce")
        if method == "IQR":
            q1, q3 = values.quantile([0.25, 0.75])
            spread = q3 - q1
            flags[column] = (values < q1 - k * spread) | (values > q3 + k * spread)
        else:
            sd = values.std()
            flags[column] = (values - values.mean()).abs() / sd > k if sd and sd > 0 else values * False
        flags[column] = flags[column].fillna(False).astype(bool)
    return pd.DataFrame(flags, index=frame.index)


def summary_table(frame: pd.DataFrame, outlier_method: str = "IQR") -> pd.DataFrame:
    """One row per column: type, missing count and %, unique values, and for numbers
    mean, median, sd, min, max, skew and the outlier count (``outlier_method``)."""
    rows = []
    numeric = [c for c in frame.columns if _numeric(frame[c])]
    outliers = outlier_mask(frame, numeric, outlier_method).sum() if numeric else pd.Series(dtype=int)
    n = len(frame)
    for column in frame.columns:
        series = frame[column]
        missing = int(series.isna().sum())
        row = {
            "Column": str(column),
            "Type": column_kind(series),
            "Missing": missing,
            "Missing %": round(100 * missing / n, 2) if n else 0.0,
            "Unique": int(series.nunique(dropna=True)),
        }
        if column in numeric:
            values = series.astype("float64")
            row.update(
                {
                    "Mean": values.mean(),
                    "Median": values.median(),
                    "SD": values.std(),
                    "Min": values.min(),
                    "Max": values.max(),
                    "Skew": values.skew(),
                    "Outliers": int(outliers[column]),
                }
            )
        else:
            top = series.mode(dropna=True)
            row["Most common"] = str(top.iloc[0]) if not top.empty else None
        rows.append(row)
    columns = ["Column", "Type", "Missing", "Missing %", "Unique", "Mean", "Median", "SD",
               "Min", "Max", "Skew", "Outliers", "Most common"]
    table = pd.DataFrame(rows)
    return table.reindex(columns=[c for c in columns if c in table.columns])


def duplicate_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Every row that has an identical copy elsewhere (all copies shown)."""
    return frame[frame.duplicated(keep=False)]


# -- Group comparisons -----------------------------------------------------------------
@dataclass
class TestResult:
    test: str
    statistic: float
    p_value: float
    effect_name: str
    effect: float
    effect_label: str
    groups: pd.DataFrame = field(default_factory=pd.DataFrame)
    notes: list = field(default_factory=list)
    problem: str = ""  # Why the test could not be computed.
    higher: str = ""  # Two groups: the one with the higher values.

    @property
    def computed(self) -> bool:
        return bool(np.isfinite(self.statistic) and np.isfinite(self.p_value))

    @property
    def significant(self) -> Optional[bool]:
        """None when the test could not be computed: that is not "no difference"."""
        return bool(self.p_value < ALPHA) if self.computed else None

    def sentence(self) -> str:
        if not self.computed:
            return f"{self.test}: the test could not be computed, because {self.problem or 'its p-value is undefined'}."
        verdict = "a significant difference" if self.significant else "no significant difference"
        higher = f"; {self.higher} higher" if self.higher else ""
        return (
            f"{self.test}: statistic = {self.statistic:.3g}, {format_p(self.p_value)} → "
            f"{verdict} at α = {ALPHA}. Effect size {self.effect_name} = {self.effect:.3g} "
            f"({self.effect_label}{higher})."
        )


def format_p(p: float) -> str:
    """'p < 0.001', 'p = 0.034' or 'p not available'."""
    if np.isnan(p):
        return "p not available"
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def _label(value: float, cuts: Sequence[float]) -> str:
    """'negligible', 'small', 'medium' or 'large' by the conventional cut-offs."""
    value = abs(value)
    for name, cut in zip(("negligible", "small", "medium"), cuts):
        if value < cut:
            return name
    return "large"


def welch_anova(arrays: Sequence[np.ndarray]) -> tuple[float, float]:
    """Welch's ANOVA (F, p): do the means differ, without assuming equal variances?
    (SciPy has it only from 1.16, which needs Python 3.11.) NaN when a group does not vary."""
    n = np.array([len(a) for a in arrays], dtype=float)
    means = np.array([a.mean() for a in arrays])
    variances = np.array([a.var(ddof=1) for a in arrays])
    if not (np.isfinite(variances).all() and (variances > 0).all()):
        return np.nan, np.nan
    k = len(arrays)
    weights = n / variances
    grand = (weights * means).sum() / weights.sum()
    between = (weights * (means - grand) ** 2).sum() / (k - 1)
    spread = ((1 - weights / weights.sum()) ** 2 / (n - 1)).sum()
    f = between / (1 + 2 * (k - 2) / (k**2 - 1) * spread)
    return float(f), float(stats.f.sf(f, k - 1, (k**2 - 1) / (3 * spread)))


def _why_not_computed(samples: dict, value: str) -> str:
    """The reason a comparison of groups has no p-value."""
    values = np.concatenate(list(samples.values()))
    if not np.isfinite(values).all():
        return f"{value} has infinite values"
    if np.ptp(values) == 0:
        return f"every value of {value} is the same"
    still = [k for k, v in samples.items() if np.ptp(v) == 0]
    if still:
        return f"{value} does not vary within {', '.join(still)}"
    return "its p-value is undefined for these data"


def compare_groups(
    frame: pd.DataFrame, value: str, group: str, test: str = PARAMETRIC, min_size: int = 2,
    equal_var: bool = False,
) -> TestResult:
    """Does ``value`` differ across the levels of ``group``?

    Two groups: Welch's t-test with Cohen's d (parametric) or Mann-Whitney U with
    the rank-biserial correlation; both effects are positive when the first group (the
    first row of ``groups``) is higher. More: Welch's ANOVA with eta² or Kruskal-Wallis
    with epsilon², (H - k + 1) / (n - k). ``equal_var``: Student's t-test and the classic
    one-way ANOVA, which assume equal variances. Groups with fewer than ``min_size``
    values are left out. A test without a p-value gives the reason in ``problem``.
    """
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # Reported in ``problem`` instead.
        result, samples = _compare_groups(frame, value, group, test, min_size, equal_var)
    if not result.computed:
        result.problem = _why_not_computed(samples, value)
    elif len(samples) == 2 and result.effect:
        result.higher = list(samples)[0 if result.effect > 0 else 1]
    return result


def _compare_groups(frame, value, group, test, min_size, equal_var) -> tuple[TestResult, dict]:
    data = frame[[value, group]].copy()
    data[value] = pd.to_numeric(data[value], errors="coerce")
    data = data.dropna()
    samples = {str(k): g[value].to_numpy(float) for k, g in data.groupby(group, observed=True, sort=False)}
    notes = []
    small = [k for k, v in samples.items() if len(v) < min_size]
    if small:
        notes.append(f"Left out (fewer than {min_size} values): {', '.join(small)}.")
    samples = {k: v for k, v in samples.items() if len(v) >= min_size}
    if len(samples) < 2:
        raise ValueError(f"Comparing needs at least two groups of {group} with {min_size}+ values of {value}.")
    groups = pd.DataFrame(
        {
            group: list(samples),
            "n": [len(v) for v in samples.values()],
            "Mean": [v.mean() for v in samples.values()],
            "SD": [v.std(ddof=1) for v in samples.values()],
            "Median": [np.median(v) for v in samples.values()],
        }
    )
    arrays = list(samples.values())
    n_total = sum(len(v) for v in arrays)
    if len(arrays) == 2:
        a, b = arrays
        if test == PARAMETRIC:
            result = stats.ttest_ind(a, b, equal_var=equal_var)
            pooled = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
            d = (a.mean() - b.mean()) / pooled if pooled > 0 else 0.0
            name = "Student's t-test" if equal_var else "Welch's t-test"
            return TestResult(name, result.statistic, result.pvalue, "Cohen's d", d,
                              _label(d, (0.2, 0.5, 0.8)), groups, notes), samples
        result = stats.mannwhitneyu(a, b, alternative="two-sided")
        r = 2 * result.statistic / (len(a) * len(b)) - 1  # Positive when the first group is higher, like d.
        return TestResult("Mann-Whitney U", result.statistic, result.pvalue, "rank-biserial r", r,
                          _label(r, (0.1, 0.3, 0.5)), groups, notes), samples
    k = len(arrays)
    if test == PARAMETRIC:
        if equal_var:
            name, (f, p) = "One-way ANOVA", stats.f_oneway(*arrays)
        else:
            name, (f, p) = "Welch's ANOVA", welch_anova(arrays)
        grand = np.concatenate(arrays).mean()
        between = sum(len(v) * (v.mean() - grand) ** 2 for v in arrays)
        total = ((np.concatenate(arrays) - grand) ** 2).sum()
        eta = between / total if total > 0 else 0.0
        return TestResult(name, f, p, "η²", eta, _label(eta, (0.01, 0.06, 0.14)), groups, notes), samples
    if np.ptp(np.concatenate(arrays)) == 0:  # Some SciPy versions raise here.
        return TestResult("Kruskal-Wallis H", np.nan, np.nan, "ε²", np.nan, "", groups, notes), samples
    result = stats.kruskal(*arrays)
    epsilon = (result.statistic - k + 1) / (n_total - k) if n_total > k else 0.0
    return TestResult("Kruskal-Wallis H", result.statistic, result.pvalue, "ε²", epsilon,
                      _label(max(epsilon, 0.0), (0.01, 0.06, 0.14)), groups, notes), samples


def cramers_v(a: pd.Series, b: pd.Series) -> float:
    table = pd.crosstab(a, b)
    if min(table.shape) < 2:
        return 0.0
    chi2 = stats.chi2_contingency(table, correction=False)[0]
    return float(np.sqrt(chi2 / (table.to_numpy().sum() * (min(table.shape) - 1))))


def chi_square(frame: pd.DataFrame, a: str, b: str) -> tuple[TestResult, pd.DataFrame]:
    """Chi-square test of independence of two categorical columns, with Cramér's V.
    Returns the result and the contingency table."""
    data = frame[[a, b]].dropna()
    table = pd.crosstab(data[a], data[b])
    if min(table.shape) < 2:
        raise ValueError(f"The chi-square test needs at least two values in both {a} and {b}.")
    chi2, p, dof, expected = stats.chi2_contingency(table)
    v = cramers_v(data[a], data[b])
    notes = []
    if (expected < 5).mean() > 0.2:
        notes.append("More than 20% of the expected counts are below 5, so the p-value is approximate.")
    k = min(table.shape) - 1
    cuts = tuple(c / np.sqrt(k) for c in (0.1, 0.3, 0.5))
    result = TestResult(f"Chi-square (df = {dof})", chi2, p, "Cramér's V", v, _label(v, cuts), notes=notes)
    return result, table


# -- Correlations -----------------------------------------------------------------------
def correlations(frame: pd.DataFrame, columns: Sequence[str], method: str = "pearson") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Correlation matrix and the matching matrix of p-values (pairwise complete rows)."""
    test = {"pearson": stats.pearsonr, "spearman": stats.spearmanr, "kendall": stats.kendalltau}[method]
    columns = list(columns)
    r = pd.DataFrame(np.eye(len(columns)), index=columns, columns=columns)
    p = pd.DataFrame(np.zeros((len(columns), len(columns))), index=columns, columns=columns)
    for x, y in combinations(columns, 2):
        pair = frame[[x, y]].apply(pd.to_numeric, errors="coerce").dropna()
        if len(pair) < 3 or pair[x].nunique() < 2 or pair[y].nunique() < 2:
            value, pvalue = np.nan, np.nan
        else:
            value, pvalue = test(pair[x], pair[y])[:2]
        r.loc[x, y] = r.loc[y, x] = value
        p.loc[x, y] = p.loc[y, x] = pvalue
    return r, p


def top_pairs(r: pd.DataFrame, p: pd.DataFrame, limit: int = 10) -> pd.DataFrame:
    """The ``limit`` strongest pairs (by |r|), with p-values."""
    rows = [
        {"Variable 1": x, "Variable 2": y, "r": r.loc[x, y], "p-value": p.loc[x, y]}
        for x, y in combinations(r.columns, 2)
        if pd.notna(r.loc[x, y])
    ]
    table = pd.DataFrame(rows, columns=["Variable 1", "Variable 2", "r", "p-value"])
    return table.reindex(table["r"].abs().sort_values(ascending=False).index).head(limit).reset_index(drop=True)


def cramers_v_matrix(frame: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    columns = list(columns)
    matrix = pd.DataFrame(np.eye(len(columns)), index=columns, columns=columns)
    for a, b in combinations(columns, 2):
        data = frame[[a, b]].dropna()
        matrix.loc[a, b] = matrix.loc[b, a] = cramers_v(data[a], data[b]) if len(data) else np.nan
    return matrix


# -- Post-hoc comparisons and assumptions ---------------------------------------------------
TUKEY = "Tukey HSD (equal variances)"
GAMES_HOWELL = "Games-Howell (unequal variances)"
RANK_PAIRS = "Mann-Whitney, Holm-adjusted (rank-based)"
PAIRWISE_METHODS = (TUKEY, GAMES_HOWELL, RANK_PAIRS)
MAX_PAIR_DIFFERENCES = 4_000_000  # Hodges-Lehmann uses every pairwise difference; larger groups are sampled.
SHAPIRO_MAX = 5000  # scipy's Shapiro-Wilk p-value is only accurate up to here.


def group_samples(frame: pd.DataFrame, value: str, group: str, min_size: int = 2) -> dict:
    """``{group label: values}`` in the group's order, groups of ``min_size``+ values only."""
    data = frame[[value, group]].copy()
    data[value] = pd.to_numeric(data[value], errors="coerce")
    data = data.dropna()
    samples = {str(k): g[value].to_numpy(float) for k, g in data.groupby(group, observed=True, sort=False)}
    if isinstance(data[group].dtype, pd.CategoricalDtype):  # Keep the category order.
        order = [str(c) for c in data[group].cat.categories]
        samples = {k: samples[k] for k in order if k in samples}
    return {k: v for k, v in samples.items() if len(v) >= min_size}


def holm(p_values: Sequence[float]) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (step-down, kept monotone)."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[index]))
        adjusted[index] = running
    return adjusted


def _hodges_lehmann(a: np.ndarray, b: np.ndarray, confidence: float, rng: np.random.Generator):
    """Median of all differences b - a, with its (normal-approximation) confidence interval."""
    if len(a) * len(b) > MAX_PAIR_DIFFERENCES:
        size = int(np.sqrt(MAX_PAIR_DIFFERENCES))
        a = rng.choice(a, min(len(a), size), replace=False)
        b = rng.choice(b, min(len(b), size), replace=False)
    diffs = np.sort(np.subtract.outer(b, a).ravel())
    n1, n2 = len(a), len(b)
    z = stats.norm.ppf(1 - (1 - confidence) / 2)
    k = int(np.floor(n1 * n2 / 2 - z * np.sqrt(n1 * n2 * (n1 + n2 + 1) / 12)))
    k = min(max(k, 0), len(diffs) - 1)
    return float(np.median(diffs)), float(diffs[k]), float(diffs[len(diffs) - 1 - k])


def pairwise_comparisons(
    frame: pd.DataFrame, value: str, group: str, method: str = TUKEY, confidence: float = 0.95
) -> pd.DataFrame:
    """Every pair of groups: the difference (later group minus earlier), its simultaneous
    ``confidence`` interval and the adjusted p-value.

    Tukey HSD and Games-Howell compare means (Games-Howell does not assume equal
    variances); the rank-based method uses Mann-Whitney U with Holm-adjusted p-values
    and the Hodges-Lehmann shift with a Bonferroni-adjusted interval.
    "Significant" means an adjusted p-value below 1 - ``confidence``. For the first two
    methods that is an interval without 0; the Bonferroni intervals of the rank-based one
    are wider than its Holm p-values need, so an interval that just reaches 0 can still be
    significant. A pair of groups without any variation has no p-value.
    """
    samples = group_samples(frame, value, group)
    if len(samples) < 2:
        raise ValueError(f"Pairwise comparisons need at least two groups of {group} with 2+ values.")
    names, arrays = list(samples), list(samples.values())
    k = len(arrays)
    pairs = list(combinations(range(k), 2))
    rows = []
    if method == TUKEY:
        result = stats.tukey_hsd(*arrays)
        interval = result.confidence_interval(confidence)
        for i, j in pairs:  # statistic[j, i] is mean_j - mean_i.
            rows.append((names[j], names[i], result.statistic[j, i], interval.low[j, i], interval.high[j, i],
                         result.pvalue[j, i]))
    elif method == GAMES_HOWELL:
        for i, j in pairs:
            a, b = arrays[i], arrays[j]
            va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
            se = np.sqrt(va + vb)
            df = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1)) if se > 0 else np.inf
            diff = b.mean() - a.mean()
            if not (np.isfinite(se) and se > 0):  # Nothing varies (or a value is infinite): no test.
                rows.append((names[j], names[i], diff, np.nan, np.nan, np.nan))
                continue
            half = stats.studentized_range.ppf(confidence, k, df) / np.sqrt(2) * se
            q = abs(diff) / se * np.sqrt(2)
            rows.append((names[j], names[i], diff, diff - half, diff + half, float(stats.studentized_range.sf(q, k, df))))
    elif method == RANK_PAIRS:
        rng = np.random.default_rng(0)
        level = 1 - (1 - confidence) / len(pairs)  # Bonferroni: simultaneous coverage.
        raw = []
        for i, j in pairs:
            a, b = arrays[i], arrays[j]
            shift, low, high = _hodges_lehmann(a, b, level, rng)
            raw.append(stats.mannwhitneyu(b, a, alternative="two-sided").pvalue)
            rows.append((names[j], names[i], shift, low, high, None))
        rows = [(*row[:5], p) for row, p in zip(rows, holm(raw))]
    else:
        raise ValueError(f"Unknown method {method!r}. Use one of {', '.join(PAIRWISE_METHODS)}.")
    table = pd.DataFrame(rows, columns=["Group", "vs", "Difference", "Lower", "Upper", "p-value (adj.)"])
    table.insert(0, "Comparison", table["Group"] + " - " + table["vs"])
    table["Significant"] = table["p-value (adj.)"] < 1 - confidence
    return table.drop(columns=["Group", "vs"])


def assumption_checks(frame: pd.DataFrame, value: str, group: str) -> tuple[pd.DataFrame, float, float]:
    """Shapiro-Wilk normality per group, and Levene's test (median-centred) of equal variances.

    Returns the per-group table, Levene's statistic and its p-value.
    """
    samples = group_samples(frame, value, group, min_size=3)
    if len(samples) < 1:
        raise ValueError(f"Assumption checks need groups with 3+ values of {value}.")
    rng = np.random.default_rng(0)
    rows = []
    for name, values in samples.items():
        test_values = rng.choice(values, SHAPIRO_MAX, replace=False) if len(values) > SHAPIRO_MAX else values
        w, p = stats.shapiro(test_values) if np.ptp(test_values) > 0 else (np.nan, np.nan)
        rows.append({group: name, "n": len(values), "Shapiro-Wilk W": w, "p-value": p,
                     "Looks normal": bool(p >= ALPHA) if not np.isnan(p) else False})
    table = pd.DataFrame(rows)
    if len(samples) >= 2:
        levene = stats.levene(*samples.values(), center="median")
        return table, float(levene.statistic), float(levene.pvalue)
    return table, np.nan, np.nan


def qq_points(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Normal QQ plot: theoretical quantiles, ordered values, and the reference line's slope and intercept."""
    (theoretical, ordered), (slope, intercept, _) = stats.probplot(np.asarray(values, float), dist="norm")
    return theoretical, ordered, slope, intercept


def chi_square_details(frame: pd.DataFrame, a: str, b: str) -> dict:
    """Expected counts, adjusted (standardized) residuals and, for a 2 x 2 table, Fisher's exact test.

    An adjusted residual beyond ±1.96 marks a cell with notably more (or fewer) rows
    than independence would give.
    """
    data = frame[[a, b]].dropna()
    table = pd.crosstab(data[a], data[b])
    _, _, _, expected = stats.chi2_contingency(table)
    expected = pd.DataFrame(expected, index=table.index, columns=table.columns)
    n = table.to_numpy().sum()
    row = table.sum(axis=1).to_numpy()[:, None] / n
    col = table.sum(axis=0).to_numpy()[None, :] / n
    adjusted = (table - expected) / np.sqrt(expected * (1 - row) * (1 - col))
    details = {"observed": table, "expected": expected, "residuals": adjusted}
    if table.shape == (2, 2):
        odds, p = stats.fisher_exact(table.to_numpy())
        details["fisher"] = (float(odds), float(p))
    return details
