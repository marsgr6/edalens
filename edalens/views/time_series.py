import io

import pandas as pd
import requests
import streamlit as st

from edalens import ts
from edalens.result import EDALensError
from edalens.utils import keep
from edalens.utils.data_processing import NA_VALUES, date_columns, guess_dayfirst
from edalens.utils.prophet_lite import prophet_class
from edalens.utils.apicode import LOAD_PROCESSED, call, literal, result_code
from edalens.utils.remember import remembered
from edalens.utils.source import clean_line, load_lines
from edalens.utils.ui import code_expander, plotly_chart, reset_buttons, show_notes, sidebar_menu, start_charts

# Real Prophet where installed; in browser mode (Stan cannot run in WebAssembly) a numpy
# model with Prophet's trend, changepoints and seasonality. The tools pick it when they run.
Prophet, PROPHET_LITE = prophet_class()
FREQ = ts.FREQ
GRANULARITIES = ["None", "Hourly", "Daily", "Weekly", "Monthly", "Quarterly", "Yearly"]


LAYOUTS = ("Tabs", "One panel per variable", "One chart")
LAYOUT_IDS = dict(zip(LAYOUTS, ts.LAYOUTS))  # App label -> the tools' layout.
LAYOUT_SAVED = "_ts_layout"  # The last "Show as" choice, so every section starts from it.


def _control_row():
    """Controls side by side from the left (one per line on Streamlit < 1.46)."""
    try:
        return st.container(horizontal=True, vertical_alignment="bottom", gap="medium")
    except TypeError:
        return st.container()


SINGLE_VARIABLE_SECTIONS = ("Calendar Heatmap",)
# Sections drawn from the original rows: the frequency, aggregation and window do not apply.
RAW_SECTIONS = ("Temporal Profiles", "Heatmap Profiles")
MULTI_VARS_KEPT = "ts_multi_vars_kept"
SINGLE_FROM = "ts_single_from"  # The chosen variables the single-variable dropdown started from.


def _beside_options(row):
    """A slot as tall as a horizontal radio's options (40 px), centring its content side by
    side, so checkboxes line up with the options rather than the bottom of the row."""
    try:
        return row.container(height=40, border=False, horizontal=True, vertical_alignment="center",
                             gap="medium")
    except TypeError:
        return row


def _layout_choice(variables, extra=None):
    """The same "Show as" control in every section with several variables: tabs, one panel
    per variable, or one chart; and whether panels share a Y axis. The choice carries over
    from section to section. ``extra(slot)`` adds a section's own checkbox after "Same
    Y-axis"; with it, the result is ``(layout, same_y, extra's value)``."""
    if len(variables) < 2:
        result = (LAYOUTS[2], False)
        return result + (extra(st.container()),) if extra else result
    saved, saved_y = st.session_state.get(LAYOUT_SAVED, (LAYOUTS[1], False))
    # Fixed keys (a default that changed would make Streamlit see a new widget and drop the
    # click); a section without the control drops their state, so restore it from the saved choice.
    st.session_state.setdefault("ts_show_as", saved)
    st.session_state.setdefault("ts_same_y", saved_y)
    with keep.scope("ts"):
        row = _control_row()
        layout = row.radio("Show as", LAYOUTS, horizontal=True, key="ts_show_as",
                           help="Tabs: one full-size chart per variable. One panel per variable: stacked, sharing "
                                "the date axis. One chart: all series together, easy to compare.")
        slot = _beside_options(row)
        same_y = slot.checkbox("Same Y-axis", key="ts_same_y", disabled=layout != LAYOUTS[1],
                               help="Panels on one scale, to compare levels; off: each panel fits its series.")
    st.session_state[LAYOUT_SAVED] = (layout, same_y)
    result = (layout, same_y and layout == LAYOUTS[1])
    return result + (extra(slot),) if extra else result


def _by_layout(layout, variables, draw_each, draw_together):
    """Tabs: ``draw_each(variable)`` in a tab per variable; otherwise ``draw_together()``."""
    if layout == LAYOUTS[0]:
        for variable, tab in zip(variables, st.tabs(list(variables))):
            with tab:
                draw_each(variable)
    else:
        draw_together()


LOADED_SOURCE = "Data from the Load data page"
DAY_FIRST, MONTH_FIRST = "DD/MM/YYYY (Day First)", "MM/DD/YYYY (Month First)"
ORIGIN_KEY = "ts_origin"  # Where st.session_state["df"] came from, to refresh it when that data changes.
_NO_DATES = {
    True: "📅 The dataset on the Load data page has no date column, so it is not a time series. "
          "If a column holds dates that were not recognised, parse it on the Load data page "
          "(Data Cleaning → 📆 Parse a column as dates), or load a time-series CSV here.",
    False: "📅 This file has no column whose values read as dates, so it cannot be used as a time series.",
}
# Streamlit forgets a widget's value once its page is left. The Load Data choices are kept
# here too, so data loaded on this page is not replaced by the Load data page's on the way back.
KEPT_KEY = "ts_load_choices"
PRELOADED = "Preloaded data"  # LOADED_SOURCE's label in the Time Series module (no Load data page).


def _loaded_frame():
    """The Load data page's dataset, with a date row index turned back into a column."""
    df = st.session_state.get("filtered_df")
    if df is None or not st.session_state.get("data_loaded", True):
        return None
    if isinstance(df.index, pd.DatetimeIndex):
        return df.rename_axis(df.index.name or "date").reset_index()
    return df.reset_index(drop=True)


def _origin(source_type, name=""):
    if source_type == LOADED_SOURCE:
        return ("loaded", st.session_state.get("data_version", 0))
    return ("file", name)


def _restore(key, allowed=None):
    """Give a Load Data widget back the value it had before the page was left."""
    kept = st.session_state.get(KEPT_KEY, {})
    if key not in st.session_state and key in kept and (allowed is None or kept[key] in allowed):
        st.session_state[key] = kept[key]


def _keep(key, value):
    st.session_state.setdefault(KEPT_KEY, {})[key] = value
    return value


def _prepare(df, date_col, dayfirst, show=True):
    """Parse the dates, drop the rows without one and index the data by date."""
    try:
        frame, notes = ts.index_by_date(df, date_col, dayfirst)
    except EDALensError as exc:
        if show:
            st.error(f"❌ {exc}")
        return None
    if show:
        other = MONTH_FIRST if dayfirst else DAY_FIRST
        show_notes(notes, wording={
            "other_order": f"More dates parse with **{other}**; the dates may be in that order.",
            "duplicate_dates": lambda text: text.replace(
                "Choose a summarization frequency to combine them, or keep one series.",
                "Choose a summarization frequency in the sidebar to combine them, or filter one series "
                "on the Load data page."),
        })
    return frame


def _use_loaded_data():
    """Start from the Load data page's dataset when it has dates, and follow its changes."""
    origin = st.session_state.get(ORIGIN_KEY)
    if origin is not None and origin[0] == "file":
        return  # A file loaded on this page stays until another one is loaded.
    loaded = _loaded_frame()
    version = st.session_state.get("data_version", 0)
    if loaded is None or origin == ("loaded", version):
        return
    st.session_state.pop("df", None)
    candidates = date_columns(loaded)
    if not candidates:
        st.session_state[ORIGIN_KEY] = ("loaded", version)
        st.info(_NO_DATES[True])
        return
    column = candidates[0]
    series = _prepare(loaded, column, guess_dayfirst(loaded[column]), show=False)
    st.session_state[ORIGIN_KEY] = ("loaded", version)
    if series is not None:
        st.session_state["df"] = series
        _remember_source(LOAD_PROCESSED, column, guess_dayfirst(loaded[column]))
        st.toast(f"Using the Load data dataset, with {column} as dates.", icon="📅")


ANOMALY_MODES = ("Each variable on its own", "Jointly (all variables together)")
CODE_SOURCE = "ts_code_source"  # How the Python code loads this page's data: read line, date column, day first.


def _remember_source(read: str, date: str, dayfirst: bool) -> None:
    st.session_state[CODE_SOURCE] = {"read": read, "date": date, "dayfirst": bool(dayfirst)}


def _code_setup(variables, freq, agg, smooth) -> list:
    """The lines that load the data and prepare the series, as the page did."""
    source = st.session_state.get(CODE_SOURCE) or {"read": LOAD_PROCESSED, "date": None, "dayfirst": None}
    params = {"date": source["date"], "variables": list(variables), "freq": freq.lower() if freq else None,
              "agg": agg, "smooth": smooth, "dayfirst": source["dayfirst"]}
    read = [source["read"]]
    if read == [LOAD_PROCESSED]:  # The Load data page's dataset, with its cleaning steps.
        read = load_lines(st.session_state, by_date=True)
    return [*read, f"series = {call('ts.prepare', 'df', params)}"]


def _api(result, name=None, setup=None, pick="figure"):
    return result_code(result, pick, name, first="series", setup=setup) if setup else None


def _show(result, each=None, together=None, setup=None):
    """Draw a tool's figures: one chart, or a tab per variable. ``each(variable)`` adds what
    goes under a variable's own chart; ``together()`` what goes under a chart of them all.
    ``setup``: the code that prepares the series, for each chart's Python code."""
    figures = result.figures
    if not figures:  # Nothing could be fitted: the tool's notes say why.
        return
    if len(figures) == 1:
        name, fig = next(iter(figures.items()))
        plotly_chart(fig, api=_api(result, name, setup))
        if name == "chart" and len(result.params["variables"]) > 1:
            if together:
                together()
        elif each:
            each(name)
        return
    for name, tab in zip(figures, st.tabs(list(figures))):
        with tab:
            plotly_chart(figures[name], api=_api(result, name, setup))
            if each:
                each(name)


def time_series_analysis(title="Analysis Section", extra_sections=(), sidebar=None, standalone=False):
    """The Time Series page. ``extra_sections`` are more menu entries (the Time Series module
    adds "Report"): picking one returns its name for the caller to show. ``sidebar(section)``
    adds the caller's sidebar tools under the menu. ``standalone``: the Time Series module,
    where there is no Load data page to refer to."""
    start_charts("time_series")

    with st.sidebar:
        analysis_section = sidebar_menu(
            title,
            [
                "Load Data",
                "Time Series Visualization",
                "Decomposition & ACF/PACF",
                "Anomaly Detection",
                "Temporal Profiles",
                "Calendar Heatmap",
                "Heatmap Profiles",
                "Forecasting",
                "Changepoint Analysis",
                "Trend Analysis",
                *extra_sections,
            ],
            icons=["upload", "bar-chart", "graph-up", "exclamation-triangle", "clock", "calendar", "heatmap",
                   "predict", "pin-angle", "trending-up"] + ["journal-richtext"] * len(extra_sections),
            menu_icon="clock",
        )
        if sidebar:
            sidebar(analysis_section)
    if analysis_section in extra_sections:
        return analysis_section

    if analysis_section == "Load Data":
        df = None

        loaded = _loaded_frame()
        sources = ([LOADED_SOURCE] if loaded is not None else []) + ["Upload CSV", "GitHub Link"]
        _restore("ts_source_type", sources)
        source_type = st.radio("Select data source", sources, key="ts_source_type",
                               format_func=lambda s: PRELOADED if standalone and s == LOADED_SOURCE else s,
                               help="The data the app was started with (edalens.show(df), --data)."
                               if standalone else "The Load data page's dataset includes its cleaning "
                                                  "steps (filters, parsed dates, recoding...).")
        _keep("ts_source_type", source_type)
        origin = st.session_state.get(ORIGIN_KEY)
        name = ""
        read = LOAD_PROCESSED

        if source_type == LOADED_SOURCE:
            df = loaded
            st.caption(f"{len(df)} rows × {df.shape[1]} columns "
                       + ("preloaded." if standalone else "from the Load data page."))
        elif source_type == "Upload CSV":
            uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])
            if uploaded_file is None and origin is not None and origin[0] == "file" and "df" in st.session_state:
                # The upload box empties when the page is left; the data read from it stays.
                kept = st.session_state["df"]
                st.info(f"Using **{origin[1] or 'the file loaded here'}** ({len(kept):,} rows). "
                        "Upload another file to replace it.")
            if uploaded_file:
                name = uploaded_file.name
                read = clean_line(literal(name), comment="The file uploaded on the Time Series page.")
                try:
                    df = pd.read_csv(uploaded_file, na_values=NA_VALUES)
                    st.success("✅ File successfully uploaded!")
                except Exception as e:
                    st.error(f"❌ Failed to load CSV: {e}")
                    st.stop()

        else:
            _restore("ts_github_url")
            github_url = _keep("ts_github_url", st.text_input("Paste GitHub CSV URL", key="ts_github_url"))
            if github_url:
                name = github_url.strip().rsplit("/", 1)[-1]
                try:
                    github_url = github_url.strip()
                    if "github.com" in github_url and "raw.githubusercontent.com" not in github_url:
                        github_url = github_url.replace("github.com", "raw.githubusercontent.com").replace("/blob/", "/")
                    if not github_url.lower().split("?")[0].endswith('.csv'):
                        st.error("❌ The provided link does not point to a CSV file.")
                        st.stop()
                    read = clean_line(literal(github_url))
                    response = requests.get(github_url, timeout=10)
                    response.raise_for_status()
                    csv_content = response.content.decode('utf-8')
                    df = pd.read_csv(io.StringIO(csv_content), na_values=NA_VALUES)
                    st.success("✅ File successfully loaded from GitHub!")
                except Exception as e:
                    st.error(f"❌ Failed to load CSV: {e}")
                    st.stop()

        if df is not None:
            candidates = date_columns(df)
            if not candidates:
                st.warning(_NO_DATES[source_type == LOADED_SOURCE and not standalone])
                st.stop()
            col_key = f"ts_date_col_{source_type}"
            _restore(col_key, candidates)
            date_col = _keep(col_key, st.selectbox("Select the date column", candidates, key=col_key,
                                                   help="Only columns whose values read as dates are listed."))
            if pd.api.types.is_datetime64_any_dtype(df[date_col]):
                dayfirst = True  # Already dates: the order does not matter.
            else:
                detected = guess_dayfirst(df[date_col])
                format_key = f"ts_date_format_{source_type}_{date_col}"
                kept = st.session_state.get(KEPT_KEY, {}).get(format_key)  # Through index: it has one.
                date_format = st.radio(
                    "Select date format",
                    options=[DAY_FIRST, MONTH_FIRST],
                    index=(0 if detected else 1) if kept is None else [DAY_FIRST, MONTH_FIRST].index(kept),
                    key=format_key,
                    help="Preselected from the data: the order that reads the most dates and, "
                         "when both do, gives evenly spaced dates.",
                )
                dayfirst = _keep(format_key, date_format) == DAY_FIRST
            series = _prepare(df, date_col, dayfirst)
            if series is None:
                st.stop()
            st.session_state['df'] = series
            st.session_state[ORIGIN_KEY] = _origin(source_type, name)
            _remember_source(read, date_col, dayfirst)
            st.success(f"✅ Data loaded successfully! {len(series)} rows processed.")
            st.write("**Preview of Loaded Data (First 5 Rows):**")
            st.write(series.head())
        st.stop()

    _use_loaded_data()
    if 'df' not in st.session_state:
        st.warning("Please load data first using the 'Load Data' section.")
        return

    df = st.session_state['df']

    st.sidebar.header("Options")
    keep.set_scope("ts")  # Shared by every section, up to the section's own controls.

    numerical_cols = ts.numeric_columns(df)

    # Pages that draw one variable only: the checkbox stays (greyed) and keeps its choice.
    single_only = analysis_section in SINGLE_VARIABLE_SECTIONS
    use_multi = st.sidebar.checkbox(
        "🔢 Use multiple variables", value=False, key="ts_use_multi", disabled=single_only,
        help=f"{analysis_section} shows one variable." if single_only else
        "Enables multi-var support (Time Series Viz, Anomaly, Temporal Profiles, Heatmap Profiles, "
        "Forecasting, Changepoint, Trend)")
    # The multiselect is not drawn on single-variable pages, which would drop its choice: keep a copy.
    kept = [c for c in st.session_state.get(MULTI_VARS_KEPT, []) if c in numerical_cols]

    if use_multi and not single_only:
        selected_vars = st.sidebar.multiselect(
            "Selected Variables (click ❌ to remove • order = legend order)",
            options=numerical_cols,
            default=kept or numerical_cols[:1],
            key="multi_var_select"
        )
        st.session_state[MULTI_VARS_KEPT] = selected_vars
        if not selected_vars:
            st.error("Select at least one variable")
            st.stop()
    else:
        if not use_multi:
            st.session_state.pop(SINGLE_FROM, None)
        elif kept and (st.session_state.get(SINGLE_FROM) != kept or "ts_variable" not in st.session_state):
            # A single-variable page starts on the first of the chosen variables. Only once per
            # choice: setting it on every run would undo what is picked in the dropdown.
            st.session_state["ts_variable"] = kept[0]
            st.session_state[SINGLE_FROM] = kept
        selected_col = st.sidebar.selectbox("Select a variable to analyze", numerical_cols, key="ts_variable")
        selected_vars = [selected_col]

    selected_col = selected_vars[0]

    # Greyed where they do nothing, so neither the page nor its code suggests they do.
    raw_only = analysis_section in RAW_SECTIONS
    calendar = analysis_section == "Calendar Heatmap"
    not_used = f"{analysis_section} uses the data as recorded, so this does not apply."
    time_granularity = st.sidebar.selectbox(
        "Select summarization frequency",
        GRANULARITIES,
        index=0,
        disabled=raw_only,
        help=not_used if raw_only else
        "The calendar always groups by day or hour; choose any frequency to pick Mean or Sum." if calendar else
        "One value per period: the mean or the sum of its rows. None: the data as recorded.",
    )
    aggregation_method = st.sidebar.selectbox(
        "Aggregation Method",
        ["Mean", "Sum"],
        index=0,
        disabled=raw_only,
    ) if time_granularity != "None" else "Raw"
    window = st.sidebar.number_input("Rolling Window (set 0 for no smoothing)", min_value=0, max_value=60, value=0,
                                     disabled=raw_only or calendar)

    keep.set_scope(f"ts:{analysis_section}")
    reset_buttons(f"ts:{analysis_section}", "ts",
                  "The controls every section shares: the variables, frequency, aggregation, rolling window, "
                  "Show as and Same Y-axis. Changes the other sections too.",
                  on_shared=lambda: keep.reset("ts", MULTI_VARS_KEPT, SINGLE_FROM, LAYOUT_SAVED))

    options = {"freq": None if time_granularity == "None" else time_granularity,
               "agg": aggregation_method.lower() if time_granularity != "None" else "mean", "smooth": window}
    if raw_only or calendar:  # The calendar sets its own, below.
        options = {"freq": None, "agg": "mean", "smooth": 0}
    try:
        series = ts.prepare(df, variables=selected_vars, **options)
    except EDALensError as exc:
        st.error(str(exc))
        return
    setup = _code_setup(selected_vars, **options)
    if raw_only:
        st.sidebar.caption(f"{analysis_section} uses the data as recorded: the frequency, aggregation and "
                           "rolling window do not apply.")

    # ====================== ANALYSIS SECTIONS ======================

    if analysis_section == "Time Series Visualization":
        st.subheader("📈 Time Series Visualization")
        def bands_box(slot):
            return slot.checkbox("±1 SD bands", value=True, key="ts_sd_bands",
                                 help="Show or hide every variable's band of ±1 rolling standard deviation (of "
                                      "the unsmoothed values; window: the rolling window, or 7 points). Each band "
                                      "also has its own legend entry, to show or hide it alone.")

        layout, same_y, bands = _layout_choice(selected_vars, extra=bands_box)
        _show(ts.plot(series, layout=LAYOUT_IDS[layout], same_y=same_y, bands=bands), setup=setup)

    elif analysis_section == "Decomposition & ACF/PACF":
        st.subheader("📉 Seasonal Decomposition")
        if len(selected_vars) > 1:
            st.caption("Each variable is decomposed on its own (trend, seasons and residual are already panels), "
                       "so several variables are shown in tabs.")

        decomposition_method = st.selectbox(
            "Select Decomposition Method", ["Statsmodels", "Prophet"], index=0
        )
        window_dec = st.slider("Seasonal window for decomposition", 2, 60, 12,
                               help="Points in one season, at the summarization frequency chosen: 12 for monthly "
                                    "data with a yearly season, 7 for daily data with a weekly one, 24 for hourly "
                                    "data with a daily one.") \
            if decomposition_method == "Statsmodels" else 12

        def decompose(col):
            result = ts.decompose(series, method=decomposition_method.lower(), period=window_dec, variable=col)
            show_notes(result.notes)
            if "decomposition" in result.figures:
                plotly_chart(result.figure("decomposition"), api=_api(result, "decomposition", setup))
            if "acf_pacf" in result.figures:
                st.subheader("🔁 ACF and PACF")
                plotly_chart(result.figure("acf_pacf"), api=_api(result, "acf_pacf", setup))

        if len(selected_vars) == 1:
            decompose(selected_col)
        else:
            _by_layout(LAYOUTS[0], selected_vars, decompose, None)

    elif analysis_section == "Anomaly Detection":
        st.subheader("🚨 Anomaly Detection (Isolation Forest)")
        contamination = st.slider("Contamination", 0.01, 0.5, 0.05, 0.01,
                                  help="Expected share of anomalous points.")
        multi = len(selected_vars) > 1
        joint = False
        if multi:
            joint = st.radio("Detect", ANOMALY_MODES, horizontal=True, key="ts_anomaly_mode",
                             help="Each variable: unusual values of that variable. Jointly: dates whose "
                                  "combination of values is unusual, even if no single value is extreme "
                                  "(variables are standardized first).") == ANOMALY_MODES[1]
        d1, d2 = st.columns([2, 1], vertical_alignment="bottom")
        relative = d1.checkbox("Judge each point against its local level (remove the trend)", value=True,
                               key="ts_anomaly_relative",
                               help="On: a point is anomalous when it is far from the median of the points around "
                                    "it, so a rising or falling series does not get its first and last values "
                                    "flagged. Off: only the size of the value counts.")
        level_window = d2.number_input("Points around", 3, 365, 15, 2, key="ts_anomaly_window",
                                       disabled=not relative,
                                       help="Width of the centred rolling median that sets the local level.")
        layout, same_y = _layout_choice(selected_vars)
        result = ts.anomalies(series, contamination=contamination, joint=joint, local=relative,
                              window=int(level_window), layout=LAYOUT_IDS[layout], same_y=same_y)
        show_notes(result.notes)
        _show(result, setup=setup)
        if joint:
            st.caption(f"{result.values['joint_count']} dates are unusual across {', '.join(selected_vars)} together.")
        else:
            st.caption(" · ".join(f"{col}: {n} anomalous points" for col, n in result.values["counts"].items()))
        table = result.table("flagged")
        if len(table):
            with st.expander(f"Show the {len(table)} flagged dates"):
                st.dataframe(table)

    elif analysis_section == "Temporal Profiles":
        st.subheader("🕒 Temporal Profiles")
        units = {label: unit for unit, label in ts.PROFILE_UNITS.items()}
        profile_unit = st.selectbox("Profile by", list(units))
        profile_agg_method = st.selectbox(
            "Aggregation Method",
            ["Mean", "Median", "Sum", "Min", "Max", "Std"],
            key="profile_agg_method"
        )
        plot_type = st.radio("Plot type", ["Boxplot", "Lineplot"], horizontal=True)
        spreads = {"±1 SD": "sd", "Avg min / max": "minmax", "No spread": None}
        styles = {"Dashed": "lines", "Shaded": "band"}

        def spread_choice(slot):  # Beside "Same Y-axis".
            if plot_type != "Lineplot":
                return None, "Dashed"
            spread = slot.radio("Spread", list(spreads), horizontal=True, key="profile_spread",
                                label_visibility="collapsed")
            style = slot.radio("Spread style", list(styles), horizontal=True, key="profile_spread_style",
                               label_visibility="collapsed", disabled=spreads[spread] is None)
            return spread, style

        layout, same_y, (spread, style) = _layout_choice(selected_vars, extra=spread_choice)
        result = ts.profiles(series, unit=units[profile_unit], kind="box" if plot_type == "Boxplot" else "line",
                             agg=profile_agg_method.lower(), layout=LAYOUT_IDS[layout], same_y=same_y,
                             spread=spreads.get(spread), spread_style=styles[style])
        show_notes(result.notes)
        _show(result, setup=setup)

    elif analysis_section == "Calendar Heatmap":
        st.subheader("📆 Calendar Heatmap")
        heatmap_type = st.radio(
            "Select heatmap type",
            options=["Daily", "Hourly"],
            horizontal=True,
            help="Daily: full years visible. Hourly: detailed month grid with hours"
        )
        if aggregation_method == "Sum":  # Summed per day or hour, whatever the sidebar's frequency.
            options = {"freq": heatmap_type, "agg": "sum", "smooth": 0}
            series = series.with_options(**options)
            setup = _code_setup(selected_vars, **options)
        # Each type keeps its own choice; the first option is its default.
        first = "GitHub greens" if heatmap_type == "Daily" else "Viridis"
        colorscale = st.selectbox(
            "Colour map",
            [first, *(c for c in ts.COLORSCALES if c != first)],
            key=f"calendar_colorscale_{heatmap_type.lower()}",
        )
        colorscale = None if colorscale == first else colorscale
        try:
            result = ts.calendar(series, kind=heatmap_type.lower(), colorscale=colorscale, variable=selected_col)
        except EDALensError as exc:
            st.error(f"❌ {exc}")
            st.stop()
        plotly_chart(result.figure(), api=_api(result, None, setup))

    elif analysis_section == "Heatmap Profiles":
        st.subheader("📅 Time Profiles Heatmap")
        profiles = {"Monthly": ("monthly", "📅 Monthly Heatmap"), "Hourly": ("hourly", "⏰ Hourly Heatmap"),
                    "Yearly": ("yearly", "📅 Yearly Heatmap"), "Weekday": ("weekday", "📅 Weekday Heatmap"),
                    "Week of Year": ("week", "📅 Week of Year Heatmap")}
        profile_type = st.selectbox("Select Profile Type", list(profiles), key="heatmap_profile_type")
        heatmap_agg_method = st.selectbox(
            "Aggregation Method",
            ["Mean", "Median", "Sum", "Min", "Max", "Std"],
            key="heatmap_agg_method"
        )
        colorscale = st.selectbox("Colour map", ts.COLORSCALES, key="heatmap_profile_colorscale")
        profile, heading = profiles[profile_type]
        st.subheader(heading)
        # Several variables: a row each (series holds only the selected ones).
        result = ts.heatmap_profiles(series, profile=profile, agg=heatmap_agg_method.lower(),
                                     colorscale=colorscale)
        plotly_chart(result.figure(), api=_api(result, None, setup))

    elif analysis_section == "Forecasting":
        st.subheader("📈 Forecasting")
        methods = {label: key for key, label in ts.FORECAST_METHODS.items()}
        method = st.selectbox(
            "Model", list(methods),
            help="All three also work in browser mode, where Prophet is a numpy version of its model.",
        )
        unit, low, high, default = ts.HORIZONS[series.freq]
        horizon = st.slider(f"Forecast horizon ({unit})", low, high, default)
        col_ci, col_flag, col_contamination = st.columns(3)
        ci_level = col_ci.select_slider("Prediction interval (%)", options=[80, 90, 95, 99], value=95)
        flag = col_flag.checkbox(
            "Flag anomalies (Isolation Forest)", value=True,
            help="Runs Isolation Forest on the model's residuals, so points are flagged when they are "
                 "unusual for their trend and season, not only when they are extreme.",
        )
        contamination = col_contamination.slider("Contamination", 0.01, 0.2, 0.05, 0.01, disabled=not flag)
        layout, same_y = _layout_choice(selected_vars)
        with st.spinner(f"Fitting {method}..."):
            result = remembered(st.session_state, "forecast", ts.forecast, series, method=methods[method],
                                horizon=horizon, ci=ci_level / 100, flag_anomalies=flag,
                                contamination=contamination, layout=LAYOUT_IDS[layout], same_y=same_y)
        show_notes(result.notes)
        details = result.values["details"]
        _show(result, each=lambda col: st.caption(details[col]),
              together=lambda: st.caption("  \n".join(f"**{col}**: {note}" for col, note in details.items())),
              setup=setup)

    elif analysis_section == "Changepoint Analysis":
        st.subheader("🔍 Changepoint Analysis (Prophet)")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            changepoint_prior = st.slider("Trend flexibility", 0.01, 0.5, 0.15, 0.01,
                                          help="Higher values allow more trend changes")
        with col2:
            selection_mode = st.radio("Selection mode", ["Auto", "Fixed number"], horizontal=True)
        with col3:
            if selection_mode == "Auto":
                sensitivity = st.slider("Change importance percentile", 50, 99, 90, step=1)
                forced_n = 5
            else:
                forced_n = st.slider("Number of changepoints", 1, 20, 5, step=1)
                sensitivity = 90
        with col4:
            use_yearly = st.checkbox("Yearly seasonality", False)

        layout, same_y = _layout_choice(selected_vars)
        with st.spinner("Fitting Prophet..."):
            result = remembered(st.session_state, "changepoints", ts.changepoints, series,
                                flexibility=changepoint_prior,
                                mode="auto" if selection_mode == "Auto" else "fixed", percentile=sensitivity,
                                n=forced_n, yearly=use_yearly, layout=LAYOUT_IDS[layout], same_y=same_y)
        show_notes(result.notes, skip=("no_changepoints",))
        tables = result.values["by_variable"]

        def each(col):
            if len(tables[col]):
                st.write("### Detected Changepoints")
                st.dataframe(tables[col])
            else:
                st.info(f"No significant changepoints detected for {col}.")

        def together():
            if len(result.table("changepoints")):
                st.write("### Detected Changepoints")
                st.dataframe(result.table("changepoints"), hide_index=True)
            none = [col for col, t in tables.items() if not len(t)]
            if none:
                st.info(f"No significant changepoints detected for {', '.join(none)}.")

        _show(result, each, together, setup=setup)

    elif analysis_section == "Trend Analysis":
        st.subheader("📈 Trend Analysis")
        trend_names = {"Linear": "linear", "Quadratic": "quadratic", "LOWESS": "lowess"}
        row = _control_row()
        chosen = row.multiselect("Trends", list(trend_names), default=["Linear", "Quadratic"],
                                 key="trend_kinds", help="Linear (dashed), quadratic (dotted), LOWESS (solid): "
                                                         "a local fit that follows the series' shape.")
        lowess_frac = 0.3
        if "LOWESS" in chosen:
            lowess_frac = row.slider("LOWESS span", 0.05, 1.0, 0.3, 0.01, key="trend_lowess_frac",
                                     help="The share of the points in each local fit: smaller follows "
                                          "the series more closely, larger is smoother.")
        season_names = {"Month": "month", "Day of week": "weekday", "Hour": "hour"}
        seasons = row.multiselect("Remove seasonality", list(season_names), default=[], key="trend_seasonality",
                                  help="Before fitting, each value minus the average of its month (yearly "
                                       "cycle), day of the week or hour of the day, plus the overall average. "
                                       "The chart then shows the adjusted series.")
        if not chosen:
            st.info("Choose at least one trend.")
            return
        layout, same_y = _layout_choice(selected_vars)
        result = ts.trend(series, trends=[trend_names[c] for c in chosen], lowess_frac=lowess_frac,
                          seasonality=[season_names[c] for c in seasons],
                          layout=LAYOUT_IDS[layout], same_y=same_y)
        show_notes(result.notes)
        if not result.figures:
            return
        _show(result, setup=setup)
        table = result.table("summary")
        st.dataframe(table, hide_index=True,
                     column_config={c: st.column_config.NumberColumn(format="%.4g") for c in table.columns[2:]})
        code_expander(_api(result, "summary", setup, pick="table"), "trend_summary", "ts_trend_summary")
        st.caption("Trends are fitted against time, so gaps in the dates count. Slope: change per day and per "
                   "year (in the variable's units). p-value below 0.05: the trend is unlikely to be chance, if "
                   "the values around the line are independent (Remove seasonality helps). R² (quadratic) well above R² (linear) means "
                   "the trend bends.")
