"""Statistics page: summary table, group comparisons, correlations and outliers."""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from edalens.utils import fitting, stats
from edalens.utils.pca import biplot_figure, loadings_figure, pca, scree_figure
from edalens.utils.data_processing import OperationError, run_operation
from edalens.utils.ui import plotly_chart, report, start_charts

MAX_CRAMER_LEVELS = 50  # Categorical columns with more levels are left out of Cramér's V.
FLAGGED_ROWS_SHOWN = 500
SECTIONS = ["Summary", "Compare groups", "Correlations", "Outliers", "PCA", "Distributions"]


def _add_table(frame: pd.DataFrame, title: str, note: str = "") -> None:
    report().add_table(frame, title, note)
    st.toast(f"Added “{title}” to the report.", icon="➕")


def _table_to_report(frame: pd.DataFrame, title: str, key: str, note: str = "") -> None:
    st.button("➕ Add table to report", key=key, type="tertiary", on_click=_add_table, args=(frame, title, note))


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


def _looks_like_id(series: pd.Series) -> bool:
    """Whole numbers, all different, in steps of 1 once sorted: a row number or an ID."""
    values = pd.to_numeric(series, errors="coerce").dropna()
    if len(values) < 3 or not values.is_unique or not np.allclose(values, np.round(values)):
        return False
    return bool((np.diff(np.sort(values.to_numpy())) == 1).all())


def _measures(df: pd.DataFrame, numeric: list) -> list:
    """Numeric columns that are measurements, not row numbers or IDs (all of them if none is)."""
    return [c for c in numeric if not _looks_like_id(df[c])] or list(numeric)


def _first_measure(df: pd.DataFrame, numeric: list) -> int:
    """Index of the first measurement in ``numeric``, the default pick."""
    return numeric.index(_measures(df, numeric)[0]) if numeric else 0


def _summary(df: pd.DataFrame) -> None:
    method = st.radio("Outliers counted by", stats.OUTLIER_METHODS, horizontal=True, key="stats_summary_outliers",
                      help="IQR: beyond 1.5 × IQR from the quartiles. Z-score: more than 3 SD from the mean.")
    table = stats.summary_table(df, method)
    st.dataframe(table, hide_index=True, column_config=_numbers(table))
    _table_to_report(table, "Summary statistics", "stats_summary_report",
                     f"{len(df)} rows × {df.shape[1]} columns. Outliers by {method}.")

    st.markdown("#### Duplicate rows")
    duplicates = stats.duplicate_rows(df)
    extra = int(df.duplicated().sum())
    if not extra:
        st.success("No duplicate rows.")
        return
    st.warning(f"{extra} row{'s are' if extra != 1 else ' is'} an exact copy of an earlier row "
               f"({len(duplicates)} rows involved).")
    with st.expander("Show the duplicated rows"):
        st.dataframe(duplicates.head(FLAGGED_ROWS_SHOWN))
    if st.button("Remove duplicate rows (keep the first copy)"):
        _run({"type": "drop_duplicates"}, f"Removed {extra} duplicate rows.")
        st.rerun()


def _result(result: stats.TestResult) -> None:
    (st.success if result.significant else st.info)(result.sentence())
    for note in result.notes:
        st.caption(f"ℹ️ {note}")


def _compare(df: pd.DataFrame, numeric: list, categorical: list) -> None:
    kind = st.radio("Compare", ["A numeric column across groups", "Two categorical columns"], horizontal=True,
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
        try:
            result = stats.compare_groups(df, value, group, test)
        except ValueError as exc:
            st.warning(str(exc))
            return
        _result(result)
        st.dataframe(result.groups, hide_index=True, column_config=_numbers(result.groups))
        _table_to_report(result.groups, f"{value} by {group}", "stats_groups_report", result.sentence())
        fig = px.box(df, x=group, y=value, color=group, points="outliers",
                     title=f"{value} by {group}: {result.test}, {stats.format_p(result.p_value)}",
                     color_discrete_sequence=px.colors.qualitative.Set2)
        fig.update_layout(showlegend=False)
        plotly_chart(fig)
        _pairwise(df, value, group, test)
        _assumptions(df, value, group)
        return
    if len(categorical) < 2:
        st.info("This needs two categorical columns.")
        return
    left, right = st.columns(2)
    a = left.selectbox("First column", categorical, key="stats_chi_a")
    b = right.selectbox("Second column", [c for c in categorical if c != a], key="stats_chi_b")
    try:
        result, table = stats.chi_square(df, a, b)
    except ValueError as exc:
        st.warning(str(exc))
        return
    _result(result)
    st.dataframe(table)
    _table_to_report(table.reset_index(), f"{a} × {b}", "stats_chi_report", result.sentence())
    _chi_square_details(df, a, b)


def _correlations(df: pd.DataFrame, numeric: list, categorical: list) -> None:
    left, right = st.columns([1, 2])
    method = left.selectbox("Method", stats.CORRELATION_METHODS, key="stats_corr_method",
                            format_func=str.capitalize,
                            help="Pearson: linear relation. Spearman and Kendall: any monotonic relation, "
                                 "robust to outliers.")
    columns = right.multiselect("Numeric columns", numeric, default=_measures(df, numeric)[:12], key="stats_corr_columns")
    if len(columns) >= 2:
        r, p = stats.correlations(df, columns, method)
        fig = px.imshow(r, text_auto=".2f", zmin=-1, zmax=1, color_continuous_scale="RdBu_r", aspect="auto",
                        title=f"{method.capitalize()} correlation")
        plotly_chart(fig)
        pairs = stats.top_pairs(r, p)
        pairs["Significant"] = pairs["p-value"] < stats.ALPHA
        st.markdown("**Strongest pairs**")
        st.dataframe(pairs, hide_index=True, column_config=_numbers(pairs))
        _table_to_report(pairs, f"Strongest {method} correlations", "stats_pairs_report")
    else:
        st.info("Pick at least two numeric columns.")

    usable = [c for c in categorical if 1 < df[c].nunique() <= MAX_CRAMER_LEVELS]
    if len(usable) >= 2:
        st.markdown("**Categorical columns: Cramér's V** (0 = unrelated, 1 = one determines the other)")
        chosen = st.multiselect("Categorical columns", usable, default=usable[:10], key="stats_cramer_columns")
        if len(chosen) >= 2:
            fig = px.imshow(stats.cramers_v_matrix(df, chosen), text_auto=".2f", zmin=0, zmax=1,
                            color_continuous_scale="Blues", aspect="auto", title="Cramér's V")
            plotly_chart(fig)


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
    flags = stats.outlier_mask(df, columns, method, threshold)
    counts = flags.sum().rename("Outliers").to_frame()
    counts["%"] = (100 * counts["Outliers"] / max(len(df), 1)).round(2)
    st.dataframe(counts.T)
    rows = flags.any(axis=1)
    flagged = int(rows.sum())
    if not flagged:
        st.success("No outliers with these settings.")
        return
    st.warning(f"{flagged} row{'s have' if flagged != 1 else ' has'} at least one outlier "
               f"({100 * flagged / len(df):.1f}% of the data). Outlying values are highlighted.")
    shown = df[rows].head(FLAGGED_ROWS_SHOWN)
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


def pairwise_figure(table: pd.DataFrame, value: str, method: str, confidence: float) -> go.Figure:
    """Forest plot of the pairwise differences with their simultaneous intervals and a zero line."""
    rows = table.iloc[::-1]  # First comparison on top.
    colors = np.where(rows["Significant"], "#d95f02", "#1f5f8b")
    fig = go.Figure(go.Scatter(
        x=rows["Difference"], y=rows["Comparison"], mode="markers", marker=dict(size=10, color=colors),
        error_x=dict(type="data", symmetric=False, array=rows["Upper"] - rows["Difference"],
                     arrayminus=rows["Difference"] - rows["Lower"], color="#555", thickness=1.5, width=8),
        customdata=np.stack([rows["Lower"], rows["Upper"], rows["p-value (adj.)"]], axis=1),
        hovertemplate="%{y}<br>Difference %{x:.4g}<br>CI [%{customdata[0]:.4g}, %{customdata[1]:.4g}]"
                      "<br>adjusted p = %{customdata[2]:.3g}<extra></extra>",
    ))
    fig.add_vline(x=0, line=dict(color="#2ca02c", dash="dash"))
    what = "medians (Hodges-Lehmann shift)" if method == stats.RANK_PAIRS else "means"
    name = method.split(" (")[0].split(",")[0]
    fig.update_layout(title=dict(text=f"{name} simultaneous {confidence:.0%} CIs<br><sub>Differences of {what} "
                                      f"for {value}</sub>"),
                      height=max(260, 70 * len(rows) + 140), xaxis_title="Difference", showlegend=False)
    return fig


def _pairwise(df: pd.DataFrame, value: str, group: str, test: str) -> None:
    st.markdown("#### Pairwise comparisons")
    left, right = st.columns([2, 1])
    default = 2 if test == stats.NONPARAMETRIC else 0
    method = left.selectbox("Method", stats.PAIRWISE_METHODS, index=default, key=f"stats_pairwise_method_{test}",
                            help="Tukey HSD: means, equal variances. Games-Howell: means, no equal-variance "
                                 "assumption. Mann-Whitney: medians/ranks, Holm-adjusted p-values and "
                                 "Hodges-Lehmann shifts. All intervals hold together at the chosen level.")
    confidence = right.selectbox("Confidence", CONFIDENCE_LEVELS, index=1, format_func="{:.0%}".format,
                                 key="stats_pairwise_conf")
    try:
        table = stats.pairwise_comparisons(df, value, group, method, confidence)
    except ValueError as exc:
        st.warning(str(exc))
        return
    plotly_chart(pairwise_figure(table, value, method, confidence))
    st.caption("If an interval does not contain zero, the two groups differ significantly "
               "(orange); each difference is the first group minus the second.")
    st.dataframe(table, hide_index=True, column_config=_numbers(table))
    _table_to_report(table, f"Pairwise comparisons of {value} by {group}", "stats_pairwise_report",
                     f"{method}, {confidence:.0%} simultaneous intervals.")


def _assumptions(df: pd.DataFrame, value: str, group: str) -> None:
    with st.expander("🔎 Check the assumptions (normality per group, equal variances)"):
        try:
            table, levene, levene_p = stats.assumption_checks(df, value, group)
        except ValueError as exc:
            st.info(str(exc))
            return
        st.dataframe(table, hide_index=True, column_config=_numbers(table))
        if not np.isnan(levene_p):
            same = levene_p >= stats.ALPHA
            (st.info if same else st.warning)(
                f"Levene's test: W = {levene:.3g}, {stats.format_p(levene_p)} → variances "
                f"{'look equal' if same else 'differ'}"
                f"{'' if same else '; prefer Games-Howell or the rank-based method'}.")
        if not table["Looks normal"].all():
            st.caption("ℹ️ Some groups do not look normal. With 30+ values per group the mean-based tests are "
                       "still fairly robust; with fewer, or strong skew, prefer the rank-based method.")
        samples = stats.group_samples(df, value, group, min_size=3)
        cols = min(4, len(samples))
        rows = int(np.ceil(len(samples) / cols))
        fig = make_subplots(rows=rows, cols=cols, subplot_titles=list(samples), horizontal_spacing=0.06,
                            vertical_spacing=0.12)
        for i, values in enumerate(samples.values()):
            theoretical, ordered, slope, intercept = stats.qq_points(values)
            row, col = i // cols + 1, i % cols + 1
            fig.add_trace(go.Scatter(x=theoretical, y=ordered, mode="markers", marker=dict(size=5, color="#1f5f8b"),
                                     showlegend=False), row=row, col=col)
            ends = np.array([theoretical.min(), theoretical.max()])
            fig.add_trace(go.Scatter(x=ends, y=slope * ends + intercept, mode="lines",
                                     line=dict(color="#d95f02", dash="dash"), showlegend=False), row=row, col=col)
        fig.update_layout(title=f"Normal QQ plots of {value} (points on the line: normal)", height=280 * rows + 80)
        plotly_chart(fig)


def _chi_square_details(df: pd.DataFrame, a: str, b: str) -> None:
    details = stats.chi_square_details(df, a, b)
    if "fisher" in details:
        odds, p = details["fisher"]
        st.info(f"Fisher's exact test (2 × 2): odds ratio = {odds:.3g}, {stats.format_p(p)} — exact, so "
                "reliable even with small counts.")
    residuals = details["residuals"]
    fig = go.Figure(go.Heatmap(
        z=residuals.to_numpy(), x=[str(c) for c in residuals.columns], y=[str(r) for r in residuals.index],
        colorscale="RdBu_r", zmid=0, text=np.round(residuals.to_numpy(), 2), texttemplate="%{text}",
        colorbar=dict(title="Adj. residual"),
    ))
    fig.update_layout(title=f"Adjusted residuals: where {a} and {b} depart from independence",
                      xaxis_title=b, yaxis_title=a, height=max(320, 45 * len(residuals) + 160))
    plotly_chart(fig)
    st.caption("Beyond ±1.96 (dark cells): notably more (red) or fewer (blue) rows than if the two columns "
               "were unrelated.")
    with st.expander("Expected counts under independence"):
        st.dataframe(details["expected"].round(2))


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
    try:
        result = pca(df, columns, standardize)
    except ValueError as exc:
        st.warning(str(exc))
        return
    dropped = len(df) - len(result.scores)
    if dropped:
        st.caption(f"{dropped} rows with a missing value in these columns are left out.")
    plotly_chart(scree_figure(result))
    variance = result.variance_table()
    st.dataframe(variance, hide_index=True, column_config=_numbers(variance))
    keep = int((result.eigenvalues >= 1).sum()) if standardize else int(np.searchsorted(result.cumulative, 0.8) + 1)
    st.caption(f"{'Eigenvalue ≥ 1 (Kaiser)' if standardize else '80% of the variance'}: keep about "
               f"{max(keep, 1)} component{'s' if keep != 1 else ''}.")
    _table_to_report(variance, "PCA: variance explained", "stats_pca_variance_report",
                     f"{len(columns)} columns, {'standardized' if standardize else 'centred'}.")

    st.markdown("#### Biplot")
    pcs = list(result.scores.columns)
    c1, c2, c3 = st.columns(3)
    x = c1.selectbox("X axis", pcs, index=0, key="stats_pca_x")
    y = c2.selectbox("Y axis", pcs, index=1, key="stats_pca_y")
    color = c3.selectbox("Color by", ["None", *categorical], key="stats_pca_color")
    p1, p2 = st.columns(2)
    points = p1.checkbox("Show rows (scores)", value=True, key="stats_pca_points")
    arrows = p2.checkbox("Show variables (loadings)", value=True, key="stats_pca_arrows")
    plotly_chart(biplot_figure(result, x, y, df[color] if color != "None" else None, points, arrows))
    st.caption("Points close together are similar rows. Arrows point where a variable grows; arrows at a small "
               "angle are positively correlated, opposite ones negatively, at right angles unrelated.")
    plotly_chart(loadings_figure(result, min(6, len(pcs))))
    loadings = result.correlations().reset_index(names="Variable")
    _table_to_report(loadings, "PCA: variable–component correlations", "stats_pca_loadings_report")

    st.markdown("#### Use the components")
    a, b = st.columns([1, 2], vertical_alignment="bottom")
    n = a.number_input("Components to add", 1, len(pcs), min(2, len(pcs)), key="stats_pca_n")
    if b.button(f"➕ Add PC1–PC{int(n)} as columns of the data", key="stats_pca_add",
                help="New numeric columns for every page (scatter, regression...); a step on the Load data page."):
        _run({"type": "pca_scores", "columns": columns, "standardize": standardize, "n_components": int(n)},
             f"Added PC1–PC{int(n)} to the data.")
        st.rerun()


# -- Distribution fitting -----------------------------------------------------------------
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
    if subset_by != "All rows":
        level = c3.selectbox(f"{subset_by} is", [str(v) for v in pd.unique(df[subset_by].dropna())],
                             key=f"stats_fit_level_{subset_by}")
        values = df.loc[df[subset_by].astype(str) == level, column]
        label = f"{column} ({subset_by} = {level})"
    values = pd.to_numeric(values, errors="coerce").dropna()
    if len(values) < 5:
        st.warning("Fitting needs at least 5 values.")
        return
    guess = fitting.is_discrete(values)
    kind = st.radio("Data", ["Continuous", "Discrete (counts)"], index=1 if guess else 0, horizontal=True,
                    key=f"stats_fit_kind_{column}", help="Counts (whole numbers 0, 1, 2...) use probability mass "
                                                         "functions; measurements use densities.")
    discrete = kind.startswith("Discrete")
    if discrete:
        names = st.multiselect("Distributions to test", fitting.DISCRETE, default=list(fitting.DEFAULT_DISCRETE),
                               key="stats_fit_discrete")
        binomial_n = None
        if "Binomial" in names:
            binomial_n = st.number_input("Binomial n (number of trials)", int(values.max()), 10_000,
                                         int(values.max()), key=f"stats_fit_binom_n_{column}",
                                         help="Defaults to the largest value; p is estimated as mean / n.")
        try:
            fits, problems = fitting.fit_discrete(values, names, binomial_n)
        except ValueError as exc:
            st.warning(str(exc))
            return
        metric_default = "AIC"
    else:
        names = st.multiselect("Distributions to test", list(fitting.CONTINUOUS),
                               default=list(fitting.DEFAULT_CONTINUOUS), key="stats_fit_continuous")
        fix = st.checkbox("Start positive distributions at 0 (fix location)", value=False, key="stats_fit_floc",
                          help="Log-normal, gamma, Weibull... in their usual two-parameter form. Off: a fitted "
                               "shift is allowed, usually a closer fit.")
        try:
            with st.spinner("Fitting..."):
                fits, problems = fitting.fit_continuous(values, names, fix)
        except ValueError as exc:
            st.warning(str(exc))
            return
        metric_default = "KS statistic"
    for problem in problems:
        st.caption(f"⚠️ Not fitted — {problem}.")
    if not fits:
        st.info("Pick at least one distribution that fits these values.")
        return
    metrics = [m for m in fitting.METRICS if not (discrete and m == "KS p-value")
               and not (not discrete and m == "Chi-square p-value")]
    metric = st.selectbox("Rank by", metrics, index=metrics.index(metric_default), key=f"stats_fit_metric_{discrete}")
    table = fitting.ranking(fits, metric)
    st.dataframe(table, hide_index=True, column_config=_numbers(table))
    st.caption(
        "KS D: largest gap between the data's and the model's CDF (smaller is better). MSE: mean squared gap "
        f"between the {'observed frequencies and the PMF' if discrete else 'histogram and the PDF'}. AIC/BIC: "
        "likelihood penalized by the number of parameters (lower is better). "
        + ("χ² p-value: chi-square goodness of fit, bins merged to expect 5+ values; above 0.05 the "
           "distribution is not rejected." if discrete else
           "KS p-value above 0.05: not rejected; it is optimistic because the parameters come from the same data."))
    _table_to_report(table, f"Distribution fits for {label}", "stats_fit_report", f"Ranked by {metric}.")

    by_name = {f.name: f for f in fits}
    ordered = [by_name[n] for n in table["Distribution"]]
    shown = st.multiselect("Show in the plots", list(table["Distribution"]), default=list(table["Distribution"][:3]),
                           key="stats_fit_shown")
    shown_fits = [by_name[n] for n in shown]
    tabs = st.tabs(["PMF" if discrete else "Histogram + PDF", "CDF vs ECDF", "QQ plot"])
    with tabs[0]:
        plotly_chart(fitting.density_figure(values, shown_fits, label))
    with tabs[1]:
        plotly_chart(fitting.cdf_figure(values, shown_fits, label))
    with tabs[2]:
        qq_name = st.selectbox("Distribution", [f.name for f in ordered], key="stats_fit_qq")
        plotly_chart(fitting.qq_figure(values, by_name[qq_name], label))

    _probability_calculator(values, ordered, discrete, label)


def _probability_calculator(values: pd.Series, fits: list, discrete: bool, label: str) -> None:
    st.markdown("#### 🔢 Probability calculator")
    c1, c2 = st.columns(2)
    name = c1.selectbox("Distribution", [f.name for f in fits], key="stats_prob_dist")
    source = c2.radio("Parameters", ["Fitted", "Typed"], horizontal=True, key="stats_prob_source",
                      help="Typed: any parameters, to compute probabilities of a textbook model.")
    fit = next(f for f in fits if f.name == name)
    if source == "Typed":
        cols = st.columns(len(fit.params))
        typed = {}
        for col, (param, val) in zip(cols, fit.params.items()):
            integer = param in ("n", "low", "high")
            typed[param] = col.number_input(param, value=int(val) if integer else float(val),
                                            step=1 if integer else None, format=None if integer else "%.6g",
                                            key=f"stats_prob_param_{label}_{name}_{param}")
        try:
            fit = fitting.custom_fit(name, typed, discrete)
            fit.dist.cdf(0.0)
        except Exception as exc:
            st.warning(f"These parameters are not valid for {name}: {exc}")
            return
    kind = st.radio("Probability", fitting.PROB_KINDS, horizontal=True, key="stats_prob_kind")
    lo, hi = float(values.min()), float(values.max())
    step = 1.0 if discrete else None
    if kind == fitting.PROB_KINDS[3]:
        q = st.slider("q", 0.001, 0.999, 0.5, 0.001, key="stats_prob_q")
        x = float(fit.dist.ppf(q))
        st.metric(f"x with P(X ≤ x) = {q:g}", f"{x:.4g}", help=f"Data's {q:.0%} quantile: {values.quantile(q):.4g}")
        return
    a_col, b_col = st.columns(2)
    a = a_col.number_input("a", value=float(np.floor(values.median())) if discrete else float(values.median()),
                           step=step, key=f"stats_prob_a_{label}_{discrete}")
    b = None
    if kind == fitting.PROB_KINDS[2]:
        b = b_col.number_input("b", value=float(np.ceil(values.quantile(0.75))) if discrete
                               else float(values.quantile(0.75)), step=step, key=f"stats_prob_b_{label}_{discrete}")
    model = fitting.probability(fit.dist, kind, a, b, discrete)
    share = fitting.empirical_probability(values, kind, a, b)
    m1, m2 = st.columns(2)
    m1.metric(f"{kind} — model", f"{model:.4f}")
    m2.metric("Share of the data", f"{share:.4f}", delta=f"{share - model:+.4f} vs model", delta_color="off")
    plotly_chart(fitting.probability_figure(fit, kind, a, b, label, values))
    if not lo <= a <= hi:
        st.caption("ℹ️ a is outside the data's range: only the model can say how likely that is.")

def statistics() -> None:
    start_charts()
    st.subheader("📐 Statistics")
    if "filtered_df" not in st.session_state:
        st.warning("Please upload and process a dataset in the Load data section first.")
        return
    df = st.session_state["filtered_df"]
    numeric = [c for c in st.session_state.get("current_numeric_cols", []) if c in df.columns]
    categorical = [c for c in st.session_state.get("current_categorical_cols", []) if c in df.columns]
    section = st.radio("Section", SECTIONS, horizontal=True, key="stats_section", label_visibility="collapsed")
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
