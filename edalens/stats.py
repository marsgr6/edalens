"""Statistics as plain functions: no server, no Streamlit.

>>> import edalens as eda
>>> eda.stats.summary(df)
>>> eda.stats.compare(df, "flipper_length_mm", "species", test="rank")
>>> r = eda.stats.pca(df, color="species")
>>> r.figure("biplot")
>>> fit = eda.stats.fit_distribution(df, "body_mass_g")
>>> eda.stats.probability(fit, "le", 4000)

Each function returns a :class:`~edalens.result.Result`. ``columns=None`` means
every numeric column except row numbers and IDs.
"""

from __future__ import annotations

from typing import Optional, Sequence, Union

import numpy as np
import pandas as pd

from edalens.result import EDALensError, Result
from edalens.utils import fitting
from edalens.utils import stats as core
from edalens.utils import stats_figures as figs
from edalens.utils.pca import biplot_figure, loadings_figure, scree_figure
from edalens.utils.pca import pca as fit_pca

__all__ = [
    "summary",
    "compare",
    "association",
    "correlations",
    "cramers_v",
    "outliers",
    "pca",
    "fit_distribution",
    "probability",
]

OUTLIER_METHODS = {"iqr": "IQR", "zscore": "Z-score"}
TESTS = {"parametric": core.PARAMETRIC, "rank": core.NONPARAMETRIC}
POSTHOC = {
    "tukey": core.TUKEY,
    "games-howell": core.GAMES_HOWELL,
    "rank-pairs": core.RANK_PAIRS,
}
METRICS = {
    "ks": "KS statistic",
    "ks-p": "KS p-value",
    "mse": "MSE",
    "aic": "AIC",
    "bic": "BIC",
    "chi2-p": "Chi-square p-value",
}
PROBABILITIES = dict(zip(("le", "ge", "between", "quantile"), fitting.PROB_KINDS))
MAX_CRAMER_LEVELS = (
    50  # Categorical columns with more levels are left out of Cramér's V.
)


# -- Checks ----------------------------------------------------------------------------------
def _frame(data) -> pd.DataFrame:
    if not isinstance(data, pd.DataFrame):
        raise EDALensError(f"Expected a DataFrame, not {type(data).__name__}.")
    return data


def _choice(name: str, value, choices: dict) -> str:
    key = str(value).strip().lower()
    if key not in choices:
        raise EDALensError(
            f"Unknown {name} {value!r}; choose one of: {', '.join(choices)}."
        )
    return key


def _column(df: pd.DataFrame, column, role: str, numeric: bool = False) -> str:
    if column not in df.columns:
        choices = core.numeric_columns(df) if numeric else list(df.columns)
        raise EDALensError(
            f"No column {column!r} for {role}; choose one of: {', '.join(map(str, choices))}."
        )
    if numeric and column not in core.numeric_columns(df):
        raise EDALensError(
            f"{role.capitalize()} needs a numeric column; {column!r} is not. Numeric columns: "
            f"{', '.join(map(str, core.numeric_columns(df))) or 'none'}."
        )
    return column


def _columns(df: pd.DataFrame, columns, role: str = "columns") -> list:
    """Numeric columns: the ones given, or the measurements (no row numbers or IDs)."""
    if columns is None:
        return core.measure_columns(df)
    columns = [columns] if isinstance(columns, str) else list(columns)
    return [_column(df, c, role, numeric=True) for c in columns]


def _wrap(error: ValueError) -> EDALensError:
    return error if isinstance(error, EDALensError) else EDALensError(str(error))


# -- Tools -----------------------------------------------------------------------------------
def summary(data: pd.DataFrame, *, outliers: str = "iqr") -> Result:
    """One row per column (type, missing, unique values, and for numbers the usual statistics
    and outliers counted by ``outliers``: "iqr" or "zscore"), plus the duplicated rows."""
    df = _frame(data)
    method = _choice("outliers", outliers, OUTLIER_METHODS)
    result = Result("stats.summary", "Summary statistics", params=dict(outliers=method))
    result.tables["summary"] = core.summary_table(df, OUTLIER_METHODS[method])
    duplicates = core.duplicate_rows(df)
    extra = int(df.duplicated().sum())
    result.tables["duplicates"] = duplicates
    result.values.update(
        rows=len(df),
        columns=df.shape[1],
        duplicate_rows=extra,
        rows_involved=len(duplicates),
    )
    if extra:
        result.note(
            "warning",
            f"{extra} row{'s are' if extra != 1 else ' is'} an exact copy of an earlier row "
            f"({len(duplicates)} rows involved).",
            "duplicates",
        )
    return result


def compare(
    data: pd.DataFrame,
    value: str,
    group: str,
    *,
    test: str = "parametric",
    posthoc: Optional[str] = "auto",
    confidence: float = 0.95,
    assumptions: bool = True,
) -> Result:
    """Does numeric ``value`` differ across the levels of ``group``?

    ``test``: "parametric" (Welch's t-test / ANOVA) or "rank" (Mann-Whitney /
    Kruskal-Wallis). ``posthoc``: pairwise comparisons, "tukey", "games-howell",
    "rank-pairs", "auto" (Tukey, or rank pairs for a rank test) or None.
    ``assumptions``: normality per group and Levene's test, with QQ plots.
    """
    df = _frame(data)
    _column(df, value, "value", numeric=True)
    _column(df, group, "groups")
    test = _choice("test", test, TESTS)
    if posthoc == "auto":
        posthoc = "rank-pairs" if test == "rank" else "tukey"
    if posthoc is not None:
        posthoc = _choice("posthoc", posthoc, POSTHOC)
    result = Result(
        "stats.compare",
        f"{value} by {group}",
        params=dict(
            value=value,
            group=group,
            test=test,
            posthoc=posthoc,
            confidence=confidence,
            assumptions=assumptions,
        ),
    )
    try:
        outcome = core.compare_groups(df, value, group, TESTS[test])
    except ValueError as exc:
        raise _wrap(exc) from exc
    result.values.update(
        result=outcome,
        sentence=outcome.sentence(),
        p_value=outcome.p_value,
        significant=outcome.significant,
    )
    for note in outcome.notes:
        result.note("note", note, "test_note")
    result.tables["groups"] = outcome.groups
    result.figures["groups"] = figs.groups_figure(df, value, group, outcome)
    if posthoc is not None:
        try:
            pairs = core.pairwise_comparisons(
                df, value, group, POSTHOC[posthoc], confidence
            )
        except ValueError as exc:
            result.note("warning", str(exc), "pairwise_failed")
        else:
            result.tables["pairwise"] = pairs
            result.figures["pairwise"] = figs.pairwise_figure(
                pairs, value, POSTHOC[posthoc], confidence
            )
    if assumptions:
        try:
            table, levene, levene_p = core.assumption_checks(df, value, group)
        except ValueError as exc:
            result.note("info", str(exc), "assumptions_failed")
        else:
            result.tables["assumptions"] = table
            result.values.update(
                levene=levene,
                levene_p=levene_p,
                all_normal=bool(table["Looks normal"].all()),
            )
            result.figures["qq"] = figs.qq_grid_figure(
                core.group_samples(df, value, group, min_size=3), value
            )
    return result


def association(data: pd.DataFrame, a: str, b: str) -> Result:
    """Are two categorical columns related? Chi-square test with Cramér's V, Fisher's exact
    test for a 2 × 2 table, and the adjusted residuals of every cell."""
    df = _frame(data)
    _column(df, a, "the first column")
    _column(df, b, "the second column")
    if a == b:
        raise EDALensError("Choose two different columns.")
    try:
        outcome, table = core.chi_square(df, a, b)
    except ValueError as exc:
        raise _wrap(exc) from exc
    details = core.chi_square_details(df, a, b)
    result = Result("stats.association", f"{a} × {b}", params=dict(a=a, b=b))
    result.values.update(
        result=outcome,
        sentence=outcome.sentence(),
        p_value=outcome.p_value,
        significant=outcome.significant,
    )
    if "fisher" in details:
        result.values["fisher"] = details["fisher"]
    for note in outcome.notes:
        result.note("note", note, "test_note")
    result.tables.update(
        observed=table, expected=details["expected"], residuals=details["residuals"]
    )
    result.figures["residuals"] = figs.residuals_figure(details["residuals"], a, b)
    return result


def correlations(
    data: pd.DataFrame,
    columns: Optional[Sequence[str]] = None,
    *,
    method: str = "pearson",
    top: int = 10,
) -> Result:
    """Correlation matrix with p-values and the ``top`` strongest pairs.
    ``method``: "pearson" (linear), "spearman" or "kendall" (any monotonic relation)."""
    df = _frame(data)
    method = _choice("method", method, {m: m for m in core.CORRELATION_METHODS})
    columns = _columns(df, columns)
    if len(columns) < 2:
        raise EDALensError("Correlations need at least two numeric columns.")
    r, p = core.correlations(df, columns, method)
    pairs = core.top_pairs(r, p, top)
    pairs["Significant"] = pairs["p-value"] < core.ALPHA
    result = Result(
        "stats.correlations",
        f"{method.capitalize()} correlation",
        params=dict(columns=columns, method=method, top=top),
    )
    result.figures["matrix"] = figs.correlation_figure(r, method)
    result.tables.update(top_pairs=pairs, r=r, p=p)
    return result


def cramers_v(data: pd.DataFrame, columns: Optional[Sequence[str]] = None) -> Result:
    """Cramér's V between categorical columns (0: unrelated, 1: one determines the other).
    ``columns=None``: the categorical columns with 2 to 50 levels."""
    df = _frame(data)
    if columns is None:
        columns = [
            c
            for c in core.categorical_columns(df)
            if 1 < df[c].nunique() <= MAX_CRAMER_LEVELS
        ]
    else:
        columns = [
            _column(df, c, "columns")
            for c in ([columns] if isinstance(columns, str) else columns)
        ]
    if len(columns) < 2:
        raise EDALensError("Cramér's V needs at least two categorical columns.")
    matrix = core.cramers_v_matrix(df, columns)
    result = Result("stats.cramers_v", "Cramér's V", params=dict(columns=list(columns)))
    result.figures["matrix"] = figs.cramers_v_figure(matrix)
    result.tables["matrix"] = matrix
    return result


def outliers(
    data: pd.DataFrame,
    columns: Optional[Sequence[str]] = None,
    *,
    method: str = "iqr",
    threshold: Optional[float] = None,
) -> Result:
    """Outlying values per column: "iqr" (beyond ``threshold`` × IQR from the quartiles,
    1.5 by default) or "zscore" (more than ``threshold`` SD from the mean, 3 by default)."""
    df = _frame(data)
    method = _choice("method", method, OUTLIER_METHODS)
    columns = _columns(df, columns)
    name = OUTLIER_METHODS[method]
    threshold = core.DEFAULT_THRESHOLDS[name] if threshold is None else float(threshold)
    flags = core.outlier_mask(df, columns, name, threshold)
    counts = flags.sum().rename("Outliers").to_frame()
    counts["%"] = (100 * counts["Outliers"] / max(len(df), 1)).round(2)
    rows = flags.any(axis=1)
    result = Result(
        "stats.outliers",
        f"Outliers ({name}, k = {threshold:g})",
        params=dict(columns=columns, method=method, threshold=threshold),
    )
    result.tables.update(counts=counts, flagged=df[rows])
    result.values.update(mask=flags, rows_flagged=int(rows.sum()))
    return result


def pca(
    data: pd.DataFrame,
    columns: Optional[Sequence[str]] = None,
    *,
    standardize: bool = True,
    color: Optional[str] = None,
    x: str = "PC1",
    y: str = "PC2",
    points: bool = True,
    arrows: bool = True,
    components: int = 6,
) -> Result:
    """Principal components of numeric ``columns``: a scree plot, a biplot of ``x`` and ``y``
    (rows coloured by ``color``), and the variables' loadings on the first ``components``.
    ``standardize``: a correlation-matrix PCA (columns scaled to SD 1)."""
    df = _frame(data)
    columns = _columns(df, columns)
    if color is not None:
        _column(df, color, "color")
    try:
        fitted = fit_pca(df, columns, standardize)
    except ValueError as exc:
        raise _wrap(exc) from exc
    pcs = list(fitted.scores.columns)
    for axis, name in (("x", x), ("y", y)):
        if name not in pcs:
            raise EDALensError(
                f"No component {name!r} for {axis}; choose one of: {', '.join(pcs)}."
            )
    result = Result(
        "stats.pca",
        "Principal component analysis",
        params=dict(
            columns=columns,
            standardize=standardize,
            color=color,
            x=x,
            y=y,
            points=points,
            arrows=arrows,
            components=components,
        ),
    )
    dropped = len(df) - len(fitted.scores)
    if dropped:
        result.note(
            "note",
            f"{dropped} rows with a missing value in these columns are left out.",
            "rows_dropped",
        )
    keep = (
        int((fitted.eigenvalues >= 1).sum())
        if standardize
        else int(np.searchsorted(fitted.cumulative, 0.8) + 1)
    )
    result.values.update(
        pca=fitted,
        keep=max(keep, 1),
        rule="Eigenvalue ≥ 1 (Kaiser)" if standardize else "80% of the variance",
        rows_dropped=dropped,
    )
    result.figures["scree"] = scree_figure(fitted)
    result.figures["biplot"] = biplot_figure(
        fitted, x, y, df[color] if color else None, points, arrows
    )
    result.figures["loadings"] = loadings_figure(fitted, min(int(components), len(pcs)))
    result.tables.update(
        variance=fitted.variance_table(),
        loadings=fitted.correlations().reset_index(names="Variable"),
        scores=fitted.scores,
    )
    return result


def fit_distribution(
    data: Union[pd.DataFrame, pd.Series],
    column: Optional[str] = None,
    *,
    discrete: Optional[bool] = None,
    candidates: Optional[Sequence[str]] = None,
    metric: Optional[str] = None,
    binomial_n: Optional[int] = None,
    fix_loc: bool = False,
    show: Union[int, Sequence[str]] = 3,
    qq: Optional[str] = None,
    label: Optional[str] = None,
) -> Result:
    """Fit candidate distributions to one column (or a Series) and rank them.

    ``discrete``: counts (None: guessed). ``candidates``: distribution names (None:
    the usual ones). ``metric``: "ks", "ks-p", "mse", "aic", "bic" or "chi2-p" (None:
    KS for measurements, AIC for counts). ``show``: how many of the best fits (or
    which) to draw; ``qq``: the fit for the QQ plot (the best when None).
    """
    if isinstance(data, pd.Series):
        values, label = data, label or str(data.name if data.name is not None else "x")
    else:
        df = _frame(data)
        if column is None:
            column = core.measure_columns(df)[0] if core.numeric_columns(df) else None
        if column is None:
            raise EDALensError("The data has no numeric column to fit.")
        values, label = (
            df[_column(df, column, "fitting", numeric=True)],
            label or str(column),
        )
    values = pd.to_numeric(values, errors="coerce").dropna()
    if len(values) < 5:
        raise EDALensError("Fitting needs at least 5 values.")
    discrete = fitting.is_discrete(values) if discrete is None else bool(discrete)
    known = fitting.DISCRETE if discrete else tuple(fitting.CONTINUOUS)
    if candidates is None:
        names = list(
            fitting.DEFAULT_DISCRETE if discrete else fitting.DEFAULT_CONTINUOUS
        )
    else:
        lookup = {n.lower(): n for n in known}
        unknown = [c for c in candidates if str(c).lower() not in lookup]
        if unknown:
            raise EDALensError(
                f"Unknown {'discrete' if discrete else 'continuous'} distribution(s) "
                f"{', '.join(map(repr, unknown))}; choose from: {', '.join(known)}."
            )
        names = [lookup[str(c).lower()] for c in candidates]
    metric = (
        _choice("metric", metric, METRICS)
        if metric is not None
        else ("aic" if discrete else "ks")
    )
    result = Result(
        "stats.fit_distribution",
        f"Distribution fits for {label}",
        params=dict(
            column=label,
            discrete=discrete,
            candidates=names,
            metric=metric,
            binomial_n=binomial_n,
            fix_loc=fix_loc,
            show=show,
            qq=qq,
        ),
    )
    try:
        if discrete:
            if "Binomial" in names and binomial_n is None:
                binomial_n = int(values.max())
            fits, problems = fitting.fit_discrete(values, names, binomial_n)
        else:
            fits, problems = fitting.fit_continuous(values, names, fix_loc)
    except ValueError as exc:
        raise _wrap(exc) from exc
    for problem in problems:
        result.note("warning", f"Not fitted — {problem}.", "not_fitted")
    for fit in fits:
        if fit.spike is not None:
            result.note(
                "warning",
                f"{fit.name}: no AIC or BIC, because the fit puts a spike on one value ({fit.spike:g}). "
                "Compare it by KS or MSE.",
                "spike",
            )
    result.values.update(values=values, discrete=discrete, label=label, fits=[])
    if not fits:
        result.note("info", "None of the distributions fits these values.", "no_fits")
        return result
    table = fitting.ranking(fits, METRICS[metric])
    by_name = {f.name: f for f in fits}
    ordered = [by_name[n] for n in table["Distribution"]]
    shown = (
        [by_name[n] for n in show if n in by_name]
        if not isinstance(show, int)
        else ordered[:show]
    )
    qq_fit = by_name.get(qq, ordered[0]) if qq else ordered[0]
    result.values.update(fits=ordered, best=ordered[0])
    result.tables["ranking"] = table
    result.figures["density"] = fitting.density_figure(values, shown, label)
    result.figures["cdf"] = fitting.cdf_figure(values, shown, label)
    result.figures["qq"] = fitting.qq_figure(values, qq_fit, label)
    return result


def probability(
    fit,
    kind: str = "le",
    a: Optional[float] = None,
    b: Optional[float] = None,
    *,
    q: float = 0.5,
    name: Optional[str] = None,
    params: Optional[dict] = None,
    discrete: Optional[bool] = None,
    data=None,
    label: Optional[str] = None,
) -> Result:
    """A probability under a fitted (or typed) distribution, next to the data's share.

    ``fit``: a ``fit_distribution`` Result (its best fit, or ``name``), a fitting.Fit,
    or a distribution name with ``params`` (e.g. ``"Normal", params={"loc": 0, "scale": 1}``).
    ``kind``: "le" P(X ≤ a), "ge" P(X ≥ a), "between" P(a ≤ X ≤ b), "quantile" (x with P(X ≤ x) = q).
    """
    kind = _choice("kind", kind, PROBABILITIES)
    values = data
    if isinstance(fit, Result):
        if not fit.values.get("fits"):
            raise EDALensError("This result has no fitted distribution.")
        values = fit.values["values"] if values is None else values
        label = label or fit.values.get("label")
        chosen = {f.name: f for f in fit.values["fits"]}
        if name is not None and name not in chosen:
            raise EDALensError(f"No fit {name!r}; choose one of: {', '.join(chosen)}.")
        fit = chosen[name] if name else fit.values["best"]
    elif isinstance(fit, str):
        is_discrete = (
            bool(discrete) if discrete is not None else fit in fitting.DISCRETE
        )
        try:
            fit = fitting.custom_fit(fit, dict(params or {}), is_discrete)
            fit.dist.cdf(0.0)
        except Exception as exc:
            raise EDALensError(
                f"These parameters are not valid for {fit}: {exc}"
            ) from exc
    elif not isinstance(fit, fitting.Fit):
        raise EDALensError(
            "fit must be a fit_distribution Result, a fitting.Fit or a distribution name."
        )
    if values is not None:
        values = pd.to_numeric(pd.Series(values), errors="coerce").dropna()
    if label is None:
        label = (
            str(values.name) if values is not None and values.name is not None else "x"
        )
    result = Result(
        "stats.probability",
        f"{PROBABILITIES[kind]} under {fit.name}",
        params=dict(distribution=fit.name, kind=kind, a=a, b=b, q=q),
    )
    if kind == "quantile":
        result.values["x"] = float(fit.dist.ppf(q))
        if values is not None:
            result.values["data_quantile"] = float(values.quantile(q))
        return result
    if a is None or (kind == "between" and b is None):
        raise EDALensError("Give a (and b for 'between').")
    result.values["p"] = fitting.probability(
        fit.dist, PROBABILITIES[kind], a, b, fit.discrete
    )
    if values is not None:
        result.values["empirical"] = fitting.empirical_probability(
            values, PROBABILITIES[kind], a, b
        )
        if not values.min() <= a <= values.max():
            result.note(
                "note",
                "a is outside the data's range: only the model can say how likely that is.",
                "outside_range",
            )
    result.figures["probability"] = fitting.probability_figure(
        fit, PROBABILITIES[kind], a, b, label, values
    )
    return result
