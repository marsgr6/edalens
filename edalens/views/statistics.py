"""Statistics page: summary table, group comparisons, correlations and outliers."""

import numpy as np
import pandas as pd
import streamlit as st

from edalens import stats as tools
from edalens.result import EDALensError
from edalens.utils import fitting, keep, stats
from edalens.utils.data_processing import OperationError, run_operation
from edalens.utils.apicode import LOAD_PROCESSED, ApiCode, Source, call, literal, result_code
from edalens.utils.ui import code_expander, plotly_chart, report, reset_buttons, show_notes, start_charts, with_session_data

MAX_CRAMER_LEVELS = 50  # Categorical columns with more levels are left out of Cramér's V.
FLAGGED_ROWS_SHOWN = 500
SECTIONS = ["Summary", "Compare groups", "Correlations", "Outliers", "PCA", "Distributions"]


def _add_table(frame: pd.DataFrame, title: str, note: str = "", api=None) -> None:
    report().add_table(frame, title, note, code=api.to_dict() if api else None)
    st.toast(f"Added “{title}” to the report.", icon="➕")


def _table_to_report(frame: pd.DataFrame, title: str, key: str, note: str = "", api=None) -> None:
    """"Add table to report" and, with ``api``, the table's Python code."""
    api = with_session_data(api)
    st.button("➕ Add table to report", key=key, type="tertiary", on_click=_add_table,
              args=(frame, title, note, api))
    code_expander(api, title, key)


def _fig(result, name=None, **kwargs) -> None:
    """One of a result's figures, with its Python code."""
    plotly_chart(result.figure(name), api=result_code(result, "figure", name, **kwargs))


def _tab(result, name=None, **kwargs) -> ApiCode:
    return result_code(result, "table", name, **kwargs)


def _run(operation: dict, message: str) -> None:
    try:
        run_operation(st.session_state, operation)
    except OperationError as exc:
        st.error(f"{exc} The data was left unchanged.")
        return
    st.success(message)


def _numbers(table: pd.DataFrame) -> dict:
    """Column formats for st.dataframe: 4 significant digits for floats."""
    return {c: st.column_config.NumberColumn(format="%.4g") for c in table.columns
            if pd.api.types.is_float_dtype(table[c])}


def _measures(df: pd.DataFrame, numeric: list) -> list:
    """Numeric columns that are measurements, not row numbers or IDs (all of them if none is)."""
    return stats.measure_columns(df, numeric)


def _first_measure(df: pd.DataFrame, numeric: list) -> int:
    """Index of the first measurement in ``numeric``, the default pick."""
    return numeric.index(_measures(df, numeric)[0]) if numeric else 0


def _summary(df: pd.DataFrame) -> None:
    method = st.radio("Outliers counted by", stats.OUTLIER_METHODS, horizontal=True, key="stats_summary_outliers",
                      help="IQR: beyond 1.5 × IQR from the quartiles. Z-score: more than 3 SD from the mean.")
    result = tools.summary(df, outliers="iqr" if method == "IQR" else "zscore")
    table = result.table("summary")
    st.dataframe(table, hide_index=True, column_config=_numbers(table))
    _table_to_report(table, "Summary statistics", "stats_summary_report",
                     f"{len(df)} rows × {df.shape[1]} columns. Outliers by {method}.", _tab(result, "summary"))

    st.markdown("#### Duplicate rows")
    extra = result.values["duplicate_rows"]
    if not extra:
        st.success("No duplicate rows.")
        return
    show_notes(result.notes, wording={"duplicates": lambda text: text})
    with st.expander("Show the duplicated rows"):
        st.dataframe(result.table("duplicates").head(FLAGGED_ROWS_SHOWN))
    if st.button("Remove duplicate rows (keep the first copy)"):
        _run({"type": "drop_duplicates"}, f"Removed {extra} duplicate rows.")
        st.rerun()


def _verdict(result) -> None:
    """A test's sentence (green when significant) and its notes."""
    found = result.values["significant"]  # None: the test could not be computed.
    (st.warning if found is None else st.success if found else st.info)(result.values["sentence"])
    show_notes([n for n in result.notes if n.code in ("test_note", "unequal_variances")])


PAIRED, WEEKDAYS = "Paired measurements", "Weekdays and weekends"


def _paired(df: pd.DataFrame, numeric: list, categorical: list, weekdays: bool) -> None:
    """Differences within pairs, or between the weekdays and the weekend of each week."""
    if not numeric:
        st.info("This needs a numeric column (set types on the Load data page).")
        return
    values = st.multiselect("Numeric columns", numeric, default=_measures(df, numeric)[:1], key="stats_paired_values")
    left, mid, right = st.columns(3)
    if weekdays:
        dates = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
        if not dates:
            st.info("This needs a column of dates: use **Parse dates** on the Load data page.")
            return
        options = {
            "date": left.selectbox("Dates", dates, key="stats_paired_date"),
            "min_per_day": int(mid.number_input(
                "Values needed per day", 1, 1440, 1, key="stats_paired_min",
                help="Days with fewer values are left out. For hourly data, 18 keeps days that are 75% complete.")),
        }
        st.caption("Each week gives one difference: the mean of its weekdays minus the mean of its weekend. A week "
                   "counts if it has at least 4 weekdays and both weekend days.")
    else:
        groups = [c for c in categorical if df[c].nunique() > 1]
        if not groups:
            st.info("This needs a categorical column with the two conditions (set types on the Load data page).")
            return
        group = left.selectbox("Conditions", groups, key="stats_paired_group",
                               index=next((i for i, c in enumerate(groups) if df[c].nunique() == 2), 0))
        others = [c for c in df.columns if c != group and c not in values]
        if not others:
            st.info("This needs another column, which says which rows belong together.")
            return
        pair = mid.selectbox("Rows belong together by", others, key="stats_paired_pair",
                             index=next((i for i, c in enumerate(others) if stats.looks_like_id(df[c])), 0),
                             help="What the two conditions share, such as the patient, the student or the date.")
        found = tools.pair_levels(df, group)
        first = left.selectbox("First", found, key=f"stats_paired_first_{group}")
        second = mid.selectbox("minus second", [v for v in found if v != first], key=f"stats_paired_second_{group}")
        options = {"group": group, "pair": pair, "levels": (first, second)}
    block = right.number_input(
        "Weeks per block" if weekdays else "Pairs per block", 1, 52, 4 if weekdays else 1,
        key=f"stats_paired_block_{weekdays}",
        help="1: the paired t-test, which takes the differences as independent. More: a block bootstrap, for "
             "differences that follow each other in time and may be alike.")
    confidence = right.selectbox("Confidence", CONFIDENCE_LEVELS, index=1, format_func="{:.0%}".format,
                                 key="stats_paired_conf")
    if not values:
        st.info("Pick at least one numeric column.")
        return
    try:
        result = tools.paired(df, values, **options, block=int(block), confidence=confidence)
    except EDALensError as exc:
        st.warning(str(exc))
        return
    if len(values) == 1:
        found = result.values["significant"]
        (st.warning if found is None else st.success if found else st.info)(result.values["sentence"])
    show_notes(result.notes)
    table = result.table("summary")
    st.dataframe(table, hide_index=True, column_config=_numbers(table))
    _table_to_report(table, result.title, "stats_paired_report",
                     f"{result.values['method']}, {confidence:.0%} intervals.", _tab(result, "summary"))
    _fig(result, "intervals")
    st.caption("Orange: the interval leaves out zero. Effect size dz: the mean difference divided by the standard "
               "deviation of the differences.")
    _fig(result, "differences")


PAIRWISE_IDS = dict(zip(stats.PAIRWISE_METHODS, ("tukey", "games-howell", "rank-pairs")))


def _compare(df: pd.DataFrame, numeric: list, categorical: list) -> None:
    kind = st.radio("Compare", ["A numeric column across groups", "Two categorical columns", PAIRED, WEEKDAYS], horizontal=True,
                    key="stats_compare_kind")
    if kind.startswith("A numeric"):
        if not numeric or not categorical:
            st.info("This needs a numeric column and a categorical one (set types on the Load data page).")
            return
        left, right, test_col = st.columns([1, 1, 1.4])
        value = left.selectbox("Numeric column", numeric, index=_first_measure(df, numeric), key="stats_value")
        group = right.selectbox("Groups", categorical, key="stats_group")
        test = test_col.radio("Test", stats.GROUP_TESTS, key="stats_test",
                              help="Parametric tests compare means and assume roughly normal data; rank-based "
                                   "tests compare distributions and suit skewed data or outliers.")
        equal_var = test == stats.PARAMETRIC and test_col.checkbox(
            "Assume equal variances", key="stats_equal_var",
            help="Off: Welch's tests, which hold whether or not the groups vary equally. "
                 "On: Student's t-test and the classic one-way ANOVA.")
        top = st.container()  # The test's results, drawn once the pairwise options below are known.
        st.markdown("#### Pairwise comparisons")
        p_left, p_right = st.columns([2, 1])
        default = 2 if test == stats.NONPARAMETRIC else 0 if equal_var else 1
        method = p_left.selectbox("Method", stats.PAIRWISE_METHODS, index=default,
                                  key=f"stats_pairwise_method_{test}{'_equal' if equal_var else ''}",
                                  help="Tukey HSD: means, equal variances. Games-Howell: means, no equal-variance "
                                       "assumption. Mann-Whitney: medians/ranks, Holm-adjusted p-values and "
                                       "Hodges-Lehmann shifts. All intervals hold together at the chosen level.")
        confidence = p_right.selectbox("Confidence", CONFIDENCE_LEVELS, index=1, format_func="{:.0%}".format,
                                       key="stats_pairwise_conf")
        try:
            result = tools.compare(df, value, group, test="parametric" if test == stats.PARAMETRIC else "rank", equal_var=equal_var,
                                   posthoc=PAIRWISE_IDS[method], confidence=confidence)
        except EDALensError as exc:
            top.warning(str(exc))
            return
        with top:
            _verdict(result)
            groups = result.table("groups")
            st.dataframe(groups, hide_index=True, column_config=_numbers(groups))
            _table_to_report(groups, f"{value} by {group}", "stats_groups_report", result.values["sentence"],
                             _tab(result, "groups"))
            _fig(result, "groups")
        if "pairwise" in result.tables:
            table = result.table("pairwise")
            _fig(result, "pairwise")
            st.caption("Orange: the two groups differ significantly (by the adjusted p-value). Each difference "
                       "is the first group minus the second."
                       + (" The intervals are more cautious than the p-values, so an orange one can just reach zero."
                          if method == stats.RANK_PAIRS else ""))
            st.dataframe(table, hide_index=True, column_config=_numbers(table))
            _table_to_report(table, f"Pairwise comparisons of {value} by {group}", "stats_pairwise_report",
                             f"{method}, {confidence:.0%} simultaneous intervals.", _tab(result, "pairwise"))
        else:
            show_notes([n for n in result.notes if n.code == "pairwise_failed"])
        _assumptions(result)
        return
    if kind in (PAIRED, WEEKDAYS):
        _paired(df, numeric, categorical, kind == WEEKDAYS)
        return
    if len(categorical) < 2:
        st.info("This needs two categorical columns.")
        return
    left, right = st.columns(2)
    a = left.selectbox("First column", categorical, key="stats_chi_a")
    b = right.selectbox("Second column", [c for c in categorical if c != a], key="stats_chi_b")
    try:
        result = tools.association(df, a, b)
    except EDALensError as exc:
        st.warning(str(exc))
        return
    _verdict(result)
    table = result.table("observed")
    st.dataframe(table)
    _table_to_report(table.reset_index(), f"{a} × {b}", "stats_chi_report", result.values["sentence"],
                     ApiCode(_tab(result, "observed").expr + ".reset_index()"))
    if "fisher" in result.values:
        odds, p = result.values["fisher"]
        st.info(f"Fisher's exact test (2 × 2): odds ratio = {odds:.3g}, {stats.format_p(p)} — exact, so "
                "reliable even with small counts.")
    _fig(result, "residuals")
    st.caption("Beyond ±1.96 (dark cells): notably more (red) or fewer (blue) rows than if the two columns "
               "were unrelated.")
    with st.expander("Expected counts under independence"):
        st.dataframe(result.table("expected").round(2))


def _correlations(df: pd.DataFrame, numeric: list, categorical: list) -> None:
    left, right = st.columns([1, 2])
    method = left.selectbox("Method", stats.CORRELATION_METHODS, key="stats_corr_method",
                            format_func=str.capitalize,
                            help="Pearson: linear relation. Spearman and Kendall: any monotonic relation, "
                                 "robust to outliers.")
    columns = right.multiselect("Numeric columns", numeric, default=_measures(df, numeric)[:12], key="stats_corr_columns")
    if len(columns) >= 2:
        result = tools.correlations(df, columns, method=method)
        _fig(result, "matrix")
        pairs = result.table("top_pairs")
        st.markdown("**Strongest pairs**")
        st.dataframe(pairs, hide_index=True, column_config=_numbers(pairs))
        _table_to_report(pairs, f"Strongest {method} correlations", "stats_pairs_report",
                         api=_tab(result, "top_pairs"))
    else:
        st.info("Pick at least two numeric columns.")

    usable = [c for c in categorical if 1 < df[c].nunique() <= MAX_CRAMER_LEVELS]
    if len(usable) >= 2:
        st.markdown("**Categorical columns: Cramér's V** (0 = unrelated, 1 = one determines the other)")
        chosen = st.multiselect("Categorical columns", usable, default=usable[:10], key="stats_cramer_columns")
        if len(chosen) >= 2:
            _fig(tools.cramers_v(df, chosen))


def _outliers(df: pd.DataFrame, numeric: list) -> None:
    if not numeric:
        st.info("No numeric columns.")
        return
    left, mid, _ = st.columns([1, 1, 2])
    method = left.radio("Method", stats.OUTLIER_METHODS, key="stats_outlier_method")
    default = stats.DEFAULT_THRESHOLDS[method]
    threshold = mid.number_input("Threshold (k)", 0.5, 10.0, default, 0.5, key=f"stats_outlier_k_{method}",
                                 help="IQR: k × IQR beyond the quartiles (1.5 usual, 3 extreme). "
                                      "Z-score: k standard deviations from the mean.")
    # Full width: in a narrow column the chosen names stack into a tall box.
    columns = st.multiselect("Columns", numeric, default=_measures(df, numeric), key="stats_outlier_columns")
    if not columns:
        return
    result = tools.outliers(df, columns, method="iqr" if method == "IQR" else "zscore", threshold=threshold)
    flags = result.values["mask"]
    st.dataframe(result.table("counts").T)
    code_expander(_tab(result, "counts"), "outlier_counts", "stats_outlier_counts")
    flagged = result.values["rows_flagged"]
    if not flagged:
        st.success("No outliers with these settings.")
        return
    st.warning(f"{flagged} row{'s have' if flagged != 1 else ' has'} at least one outlier "
               f"({100 * flagged / len(df):.1f}% of the data). Outlying values are highlighted.")
    shown = result.table("flagged").head(FLAGGED_ROWS_SHOWN)
    marks = flags.loc[shown.index]
    st.dataframe(shown.style.apply(
        lambda col: ["background-color: rgba(214, 39, 40, 0.25)" if marks.at[i, col.name] else "" for i in col.index]
        if col.name in marks.columns else [""] * len(col), axis=0))
    if flagged > FLAGGED_ROWS_SHOWN:
        st.caption(f"First {FLAGGED_ROWS_SHOWN} of {flagged} rows.")
    if st.button(f"Exclude these {flagged} rows from the data", type="primary",
                 help="Applies to every page, like the Load data operations; undo it there."):
        _run({"type": "remove_outliers", "columns": columns, "method": method, "threshold": threshold},
             f"Excluded {flagged} rows with outliers.")
        st.rerun()


CONFIDENCE_LEVELS = (0.90, 0.95, 0.99)


def _assumptions(result) -> None:
    with st.expander("🔎 Check the assumptions (normality per group, equal variances)"):
        if "assumptions" not in result.tables:
            show_notes([n for n in result.notes if n.code == "assumptions_failed"])
            return
        table = result.table("assumptions")
        st.dataframe(table, hide_index=True, column_config=_numbers(table))
        levene, levene_p = result.values["levene"], result.values["levene_p"]
        if not np.isnan(levene_p):
            same = levene_p >= stats.ALPHA
            (st.info if same else st.warning)(
                f"Levene's test: W = {levene:.3g}, {stats.format_p(levene_p)} → variances "
                f"{'look equal' if same else 'differ'}"
                f"{'' if same else '; prefer Games-Howell or the rank-based method'}.")
        if not result.values["all_normal"]:
            st.caption("ℹ️ Some groups do not look normal. With 30+ values per group the mean-based tests are "
                       "still fairly robust; with fewer, or strong skew, prefer the rank-based method.")
        _fig(result, "qq")


# -- PCA --------------------------------------------------------------------------------
def _pca(df: pd.DataFrame, numeric: list, categorical: list) -> None:
    if len(numeric) < 2:
        st.info("PCA needs at least two numeric columns.")
        return
    left, right = st.columns([3, 1], vertical_alignment="bottom")
    columns = left.multiselect("Numeric columns", numeric, default=_measures(df, numeric)[:12], key="stats_pca_columns",
                               help="Row numbers and IDs are left out by default: they carry no information.")
    standardize = right.checkbox("Standardize", value=True, key="stats_pca_standardize",
                                 help="Scale every column to SD 1 (a correlation-matrix PCA). Leave on unless "
                                      "the columns share one unit and their spread matters.")
    top = st.container()  # Scree plot and variance, drawn once the biplot options below are known.
    st.markdown("#### Biplot")
    pcs = [f"PC{i + 1}" for i in range(max(len(columns), 2))]
    c1, c2, c3 = st.columns(3)
    x = c1.selectbox("X axis", pcs, index=0, key="stats_pca_x")
    y = c2.selectbox("Y axis", pcs, index=1, key="stats_pca_y")
    color = c3.selectbox("Color by", ["None", *categorical], key="stats_pca_color")
    p1, p2 = st.columns(2)
    points = p1.checkbox("Show rows (scores)", value=True, key="stats_pca_points")
    arrows = p2.checkbox("Show variables (loadings)", value=True, key="stats_pca_arrows")
    try:
        result = tools.pca(df, columns, standardize=standardize, color=None if color == "None" else color,
                           x=x, y=y, points=points, arrows=arrows)
    except EDALensError as exc:
        top.warning(str(exc))
        return
    with top:
        show_notes(result.notes)
        _fig(result, "scree")
        variance = result.table("variance")
        st.dataframe(variance, hide_index=True, column_config=_numbers(variance))
        keep = result.values["keep"]
        st.caption(f"{result.values['rule']}: keep about {keep} component{'s' if keep != 1 else ''}.")
        _table_to_report(variance, "PCA: variance explained", "stats_pca_variance_report",
                         f"{len(columns)} columns, {'standardized' if standardize else 'centred'}.",
                         _tab(result, "variance"))
    _fig(result, "biplot")
    st.caption("Points close together are similar rows. Arrows point where a variable grows; arrows at a small "
               "angle are positively correlated, opposite ones negatively, at right angles unrelated.")
    _fig(result, "loadings")
    _table_to_report(result.table("loadings"), "PCA: variable–component correlations", "stats_pca_loadings_report",
                     api=_tab(result, "loadings"))

    st.markdown("#### Use the components")
    n_pcs = len(result.table("variance"))
    a, b = st.columns([1, 2], vertical_alignment="bottom")
    n = a.number_input("Components to add", 1, n_pcs, min(2, n_pcs), key="stats_pca_n")
    if b.button(f"➕ Add PC1–PC{int(n)} as columns of the data", key="stats_pca_add",
                help="New numeric columns for every page (scatter, regression...); a step on the Load data page."):
        _run({"type": "pca_scores", "columns": columns, "standardize": standardize, "n_components": int(n)},
             f"Added PC1–PC{int(n)} to the data.")
        st.rerun()


# -- Distribution fitting -----------------------------------------------------------------
METRIC_IDS = {name: key for key, name in tools.METRICS.items()}


def _distributions(df: pd.DataFrame, numeric: list, categorical: list) -> None:
    if not numeric:
        st.info("No numeric columns.")
        return
    c1, c2, c3 = st.columns(3)
    column = c1.selectbox("Column", numeric, index=_first_measure(df, numeric), key="stats_fit_column")
    subset_by = c2.selectbox("Only rows where", ["All rows", *categorical], key="stats_fit_subset",
                             help="Fit one group, e.g. Age of the employees who left.")
    values = df[column]
    label = column
    setup = [LOAD_PROCESSED, f"values = df[{column!r}].dropna()"]
    if subset_by != "All rows":
        level = c3.selectbox(f"{subset_by} is", [str(v) for v in pd.unique(df[subset_by].dropna())],
                             key=f"stats_fit_level_{subset_by}")
        values = df.loc[df[subset_by].astype(str) == level, column]
        label = f"{column} ({subset_by} = {level})"
        setup[1] = f"values = df.loc[df[{subset_by!r}].astype(str) == {level!r}, {column!r}].dropna()"
    values = pd.to_numeric(values, errors="coerce").dropna()
    if len(values) < 5:
        st.warning("Fitting needs at least 5 values.")
        return
    guess = fitting.is_discrete(values)
    kind = st.radio("Data", ["Continuous", "Discrete (counts)"], index=1 if guess else 0, horizontal=True,
                    key=f"stats_fit_kind_{column}", help="Counts (whole numbers 0, 1, 2...) use probability mass "
                                                         "functions; measurements use densities.")
    discrete = kind.startswith("Discrete")
    binomial_n, fix = None, False
    if discrete:
        names = st.multiselect("Distributions to test", fitting.DISCRETE, default=list(fitting.DEFAULT_DISCRETE),
                               key="stats_fit_discrete")
        if "Binomial" in names:
            binomial_n = st.number_input("Binomial n (number of trials)", int(values.max()), 10_000,
                                         int(values.max()), key=f"stats_fit_binom_n_{column}",
                                         help="Defaults to the largest value; p is estimated as mean / n.")
        metric_default = "AIC"
    else:
        names = st.multiselect("Distributions to test", list(fitting.CONTINUOUS),
                               default=list(fitting.DEFAULT_CONTINUOUS), key="stats_fit_continuous")
        fix = st.checkbox("Start positive distributions at 0 (fix location)", value=False, key="stats_fit_floc",
                          help="Log-normal, gamma, Weibull... in their usual two-parameter form. Off: a fitted "
                               "shift is allowed, usually a closer fit.")
        metric_default = "KS statistic"
    problems = st.container()  # "Not fitted" notes, above the ranking.
    metrics = [m for m in fitting.METRICS if not (discrete and m == "KS p-value")
               and not (not discrete and m == "Chi-square p-value")]
    metric = st.selectbox("Rank by", metrics, index=metrics.index(metric_default), key=f"stats_fit_metric_{discrete}")
    try:
        with st.spinner("Fitting..."):
            result = tools.fit_distribution(values, discrete=discrete, candidates=names, metric=METRIC_IDS[metric],
                                            binomial_n=binomial_n, fix_loc=fix, label=label)
    except EDALensError as exc:
        st.warning(str(exc))
        return
    for note in result.notes:
        if note.code == "not_fitted":
            problems.caption(f"⚠️ {note.text}")
    if not result.values["fits"]:
        st.info("Pick at least one distribution that fits these values.")
        return
    table = result.table("ranking")
    st.dataframe(table, hide_index=True, column_config=_numbers(table))
    st.caption(
        "KS D: largest gap between the data's and the model's CDF (smaller is better). MSE: mean squared gap "
        f"between the {'observed frequencies and the PMF' if discrete else 'histogram and the PDF'}. AIC/BIC: "
        "likelihood penalized by the number of parameters (lower is better). "
        + ("χ² p-value: chi-square goodness of fit, bins merged to expect 5+ values; above 0.05 the "
           "distribution is not rejected." if discrete else
           "KS p-value above 0.05: not rejected; it is optimistic because the parameters come from the same data."))
    fit_params = {**result.params, "label": label}

    def fit_call(**extra) -> str:
        return call("stats.fit_distribution", "values", {**fit_params, **extra})

    _table_to_report(table, f"Distribution fits for {label}", "stats_fit_report", f"Ranked by {metric}.",
                     ApiCode(fit_call() + ".table('ranking')", setup))

    ordered = result.values["fits"]
    by_name = {f.name: f for f in ordered}
    fitted = list(table["Distribution"])
    best = fitted[:3]
    # Counts and measurements have other distributions, so each kind has its own choice. The best three
    # follow the data until the user picks others; their choice stays while one of them is in the list.
    key = f"stats_fit_shown_{'counts' if discrete else 'measures'}"
    held, auto = st.session_state.get(key), st.session_state.get(f"{key}_auto")
    kept = [name for name in held or [] if name in fitted]
    if held is None or list(held) == auto or (held and not kept):
        st.session_state[key] = st.session_state[f"{key}_auto"] = best
    elif kept != list(held):
        st.session_state[key] = kept
    shown = st.multiselect("Show in the plots", fitted, key=key)
    shown_fits = [by_name[n] for n in shown]
    show = 3 if shown == list(table["Distribution"][:3]) else shown
    # The plots follow the choices made here, with the tool's own figure builders.
    tabs = st.tabs(["PMF" if discrete else "Histogram + PDF", "CDF vs ECDF", "QQ plot"])
    with tabs[0]:
        plotly_chart(fitting.density_figure(values, shown_fits, label),
                     api=ApiCode(fit_call(show=show) + ".figure('density')", setup))
    with tabs[1]:
        plotly_chart(fitting.cdf_figure(values, shown_fits, label),
                     api=ApiCode(fit_call(show=show) + ".figure('cdf')", setup))
    with tabs[2]:
        qq_name = st.selectbox("Distribution", [f.name for f in ordered], key="stats_fit_qq")
        plotly_chart(fitting.qq_figure(values, by_name[qq_name], label),
                     api=ApiCode(fit_call(qq=None if qq_name == ordered[0].name else qq_name) + ".figure('qq')",
                                 setup))

    _probability_calculator(result, ordered, discrete, label, setup + [f"fit = {fit_call()}"])


PROBABILITY_IDS = {label: key for key, label in tools.PROBABILITIES.items()}


def _probability_calculator(fitted, fits: list, discrete: bool, label: str, setup: list) -> None:
    """``setup``: the code that loads the values and fits them (``fit = ...``)."""
    values = fitted.values["values"]
    st.markdown("#### 🔢 Probability calculator")
    c1, c2 = st.columns(2)
    name = c1.selectbox("Distribution", [f.name for f in fits], key="stats_prob_dist")
    source = c2.radio("Parameters", ["Fitted", "Typed"], horizontal=True, key="stats_prob_source",
                      help="Typed: any parameters, to compute probabilities of a textbook model.")
    fit = next(f for f in fits if f.name == name)
    typed = None
    if source == "Typed":
        cols = st.columns(len(fit.params))
        typed = {}
        for col, (param, val) in zip(cols, fit.params.items()):
            integer = param in ("n", "low", "high")
            typed[param] = col.number_input(param, value=int(val) if integer else float(val),
                                            step=1 if integer else None, format=None if integer else "%.6g",
                                            key=f"stats_prob_param_{label}_{name}_{param}")
    kind = st.radio("Probability", fitting.PROB_KINDS, horizontal=True, key="stats_prob_kind")
    step = 1.0 if discrete else None
    a = b = None
    q = 0.5
    if kind == fitting.PROB_KINDS[3]:
        q = st.slider("q", 0.001, 0.999, 0.5, 0.001, key="stats_prob_q")
    else:
        a_col, b_col = st.columns(2)
        a = a_col.number_input("a", value=float(np.floor(values.median())) if discrete else float(values.median()),
                               step=step, key=f"stats_prob_a_{label}_{discrete}")
        if kind == fitting.PROB_KINDS[2]:
            b = b_col.number_input("b", value=float(np.ceil(values.quantile(0.75))) if discrete
                                   else float(values.quantile(0.75)), step=step, key=f"stats_prob_b_{label}_{discrete}")
    try:
        if typed is None:
            result = tools.probability(fitted, PROBABILITY_IDS[kind], a, b, q=q, name=name)
        else:
            result = tools.probability(name, PROBABILITY_IDS[kind], a, b, q=q, params=typed, discrete=discrete,
                                       data=values, label=label)
    except EDALensError as exc:
        st.warning(str(exc))
        return
    if kind == fitting.PROB_KINDS[3]:
        st.metric(f"x with P(X ≤ x) = {q:g}", f"{result.values['x']:.4g}",
                  help=f"Data's {q:.0%} quantile: {values.quantile(q):.4g}")
        return
    model, share = result.values["p"], result.values["empirical"]
    m1, m2 = st.columns(2)
    m1.metric(f"{kind} — model", f"{model:.4f}")
    m2.metric("Share of the data", f"{share:.4f}", delta=f"{share - model:+.4f} vs model", delta_color="off")
    options = {"kind": PROBABILITY_IDS[kind], "a": a, "b": b, "q": q}
    if typed is None:
        expr = call("stats.probability", "fit", {**options, "name": name})
    else:
        expr = call("stats.probability", literal(name), {**options, "params": typed, "discrete": discrete,
                                                         "data": Source("values"), "label": label})
    plotly_chart(result.figure("probability"), api=ApiCode(expr + ".figure('probability')", setup))
    show_notes(result.notes)


def statistics() -> None:
    start_charts("statistics")
    st.subheader("📐 Statistics")
    if "filtered_df" not in st.session_state:
        st.warning("Please upload and process a dataset in the Load data section first.")
        return
    df = st.session_state["filtered_df"]
    numeric = [c for c in st.session_state.get("current_numeric_cols", []) if c in df.columns]
    categorical = [c for c in st.session_state.get("current_categorical_cols", []) if c in df.columns]
    section = st.radio("Section", SECTIONS, horizontal=True, key="stats_section", label_visibility="collapsed")
    keep.set_scope(f"stats:{section}")
    reset_buttons(f"stats:{section}", label="section")
    if section == "Summary":
        _summary(df)
    elif section == "Compare groups":
        _compare(df, numeric, categorical)
    elif section == "Correlations":
        _correlations(df, numeric, categorical)
    elif section == "Outliers":
        _outliers(df, numeric)
    elif section == "PCA":
        _pca(df, numeric, categorical)
    else:
        _distributions(df, numeric, categorical)
