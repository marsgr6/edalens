import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from edalens.utils.prophet_lite import LABEL as PROPHET_LITE_LABEL, prophet_class

# Real Prophet where installed; in browser mode (Stan cannot run in WebAssembly)
# a numpy model with Prophet's trend, changepoints and seasonality.
Prophet, PROPHET_LITE = prophet_class()
from sklearn.ensemble import IsolationForest
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
import matplotlib.pyplot as plt
import requests
import io
from edalens.utils import forecasting
from edalens.utils.data_processing import date_columns, guess_dayfirst, parse_dates
from edalens.utils.ui import plotly_chart, pyplot, sidebar_menu, start_charts


def _frequency_aliases():
    """Resample aliases for this pandas: 2.2 renamed H/M/Q/Y to h/ME/QE/YE and pandas 3 rejects the old ones."""
    try:
        pd.tseries.frequencies.to_offset("ME")
    except ValueError:
        return {"Hourly": "H", "Monthly": "M", "Quarterly": "Q", "Yearly": "Y"}
    return {"Hourly": "h", "Monthly": "ME", "Quarterly": "QE", "Yearly": "YE"}


FREQ = _frequency_aliases()
CALENDAR_YEAR_PX = 180  # Height per year of the daily calendar heatmap.


def _prophet_note():
    """In browser mode, say which Prophet ran."""
    if PROPHET_LITE:
        st.caption(f"ℹ️ {PROPHET_LITE_LABEL}: Prophet's trend, changepoint and seasonality model fitted "
                   "with numpy, since Prophet itself cannot run in the browser. Results are close to "
                   "Prophet's, not identical; `edalens.walk(df)` runs the real one.")


# Forecast horizon slider (min, max, default) per summarization frequency.
HORIZON_BY_GRANULARITY = {
    "None": ("steps", 1, 365, 30), "Hourly": ("hours", 24, 8760, 720), "Daily": ("days", 7, 365, 30),
    "Weekly": ("weeks", 1, 52, 4), "Monthly": ("months", 1, 36, 12),
    "Quarterly": ("quarters", 1, 12, 4), "Yearly": ("years", 1, 10, 3),
}


def _forecasting(df, variables, method, time_granularity, aggregation_method, resample_map):
    """Forecast each variable (one tab each) with ETS, SARIMA or Prophet, flagging anomalies."""
    unit, low, high, default = HORIZON_BY_GRANULARITY[time_granularity]
    horizon = st.slider(f"Forecast horizon ({unit})", low, high, default)
    col_ci, col_flag, col_contamination = st.columns(3)
    ci_level = col_ci.select_slider("Prediction interval (%)", options=[80, 90, 95, 99], value=95)
    flag = col_flag.checkbox(
        "Flag anomalies (Isolation Forest)", value=True,
        help="Runs Isolation Forest on the model's residuals, so points are flagged when they are "
             "unusual for their trend and season, not only when they are extreme.",
    )
    contamination = col_contamination.slider("Contamination", 0.01, 0.2, 0.05, 0.01, disabled=not flag)

    layout, same_y = _layout_choice(variables)
    results, flags, notes = {}, {}, {}
    for col in variables:
        series = df[col]
        if time_granularity != "None":
            series = series.resample(resample_map[time_granularity]).agg(aggregation_method.lower())
        try:
            series = (forecasting.prophet_series(series) if method == forecasting.PROPHET
                      else forecasting.regular_series(series))
            season = (None if method == forecasting.PROPHET
                      else forecasting.season_length(series, time_granularity))
            with st.spinner(f"Fitting {method} for {col}..."):
                results[col] = forecasting.fit_forecast(series, method, horizon, season, ci_level)
        except forecasting.ForecastError as exc:
            st.warning(f"{col}: {exc}" if len(variables) > 1 else str(exc))
            continue
        flags[col] = forecasting.residual_anomalies(results[col], contamination) if flag else None
        if method == forecasting.PROPHET:
            season_note = "seasonalities chosen by Prophet"
        else:
            season_note = f"season of {season} steps" if season else "no seasonality (fewer than two full seasons)"
        anomaly_note = f" · {int(flags[col].sum())} anomalous points flagged" if flags[col] is not None else ""
        notes[col] = f"{len(series)} observations · {season_note}{anomaly_note}"
    if not results:
        return
    summary = aggregation_method if time_granularity != "None" else "Raw"
    def each(col):
        plotly_chart(forecasting.forecast_figure(results[col], f"{method} forecast for {col} ({summary})", col,
                                                 ci_level, flags[col]))
        st.caption(notes[col])

    def together():
        plotly_chart(forecasting.forecasts_figure(results, f"{method} forecasts ({summary})", ci_level, flags,
                                                  facets=layout == LAYOUTS[1], same_y=same_y))
        st.caption("  \n".join(f"**{col}**: {note}" for col, note in notes.items()))

    if len(results) == 1:
        each(next(iter(results)))
    else:
        _by_layout(layout, list(results), each, together)


LAYOUTS = ("Tabs", "One panel per variable", "One chart")
LAYOUT_SAVED = "_ts_layout"  # The last "Show as" choice, so every section starts from it.


def _control_row():
    """Controls side by side from the left (one per line on Streamlit < 1.46)."""
    try:
        return st.container(horizontal=True, vertical_alignment="bottom", gap="medium")
    except TypeError:
        return st.container()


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
PRELOADED = "Preloaded data"  # LOADED_SOURCE's label in the Time Series module (no Load data page).


def _loaded_frame():
    """The Load data page's dataset, with a date row index turned back into a column."""
    df = st.session_state.get("filtered_df")
    if df is None or not st.session_state.get("data_loaded", True):
        return None
    if isinstance(df.index, pd.DatetimeIndex):
        return df.rename_axis(df.index.name or "date").reset_index()
    return df.reset_index(drop=True)


def _origin(source_type):
    if source_type == LOADED_SOURCE:
        return ("loaded", st.session_state.get("data_version", 0))
    return ("file",)


def _prepare(df, date_col, dayfirst, show=True):
    """Parse the dates, drop the rows without one and index the data by date."""
    df = df.copy()
    raw_dates = df[date_col]
    df[date_col] = parse_dates(raw_dates, dayfirst)
    invalid = int(df[date_col].isna().sum())
    if invalid and show:
        st.warning(f"⚠️ {invalid} rows could not be parsed as dates and will be removed.")
        if parse_dates(raw_dates, not dayfirst).isna().sum() < invalid:
            other = MONTH_FIRST if dayfirst else DAY_FIRST
            st.info(f"ℹ️ More dates parse with **{other}**; the dates may be in that order.")
    df = df.dropna(subset=[date_col])
    if df.empty:
        if show:
            st.error("❌ No valid dates remain after parsing.")
        return None
    df = df.sort_values(by=date_col).set_index(date_col)
    repeated = int(df.index.duplicated().sum())
    if repeated and show:
        st.info(f"ℹ️ {repeated} rows share a date with another row (several series or records per date). "
                "Choose a summarization frequency in the sidebar to combine them, or filter one series "
                "on the Load data page.")
    return df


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
        st.toast(f"Using the Load data dataset, with {column} as dates.", icon="📅")


ANOMALY_MODES = ("Each variable on its own", "Jointly (all variables together)")
ANOMALY_COLOR = "#d62728"
SERIES_COLORS = px.colors.qualitative.Plotly


def _series_figure(smoothed, variables, unsmoothed, window, title, facets=False, same_y=False, bands=True,
                   colors=None):
    """The plotted series (summarized, smoothed if a window is set), each with a ±1 SD band of
    its unsmoothed values' rolling spread. ``bands`` shows them all or leaves them in the legend
    only; either way each band has its own legend entry, so a click there toggles it alone. ``colors`` keeps a variable's colour when it is drawn
    alone (in a tab)."""
    rows = len(variables) if facets else 1
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                        subplot_titles=list(variables) if facets and rows > 1 else None)
    for i, col in enumerate(variables):
        row = i + 1 if facets else 1
        color = (colors or SERIES_COLORS)[i % len(colors or SERIES_COLORS)]
        series = smoothed[col]
        fig.add_trace(go.Scatter(x=series.index, y=series, mode="lines", name=col, legendgroup=col,
                                 line=dict(color=color)), row=row, col=1)
        spread = unsmoothed[col].rolling(window if window > 0 else 7, min_periods=2).std()
        band_x = np.concatenate([series.index, series.index[::-1]])
        band_y = np.concatenate([(series + spread).to_numpy(), (series - spread).to_numpy()[::-1]])
        fig.add_trace(go.Scatter(x=band_x, y=band_y, fill="toself", fillcolor=forecasting._fill(color, 0.2),
                                 line=dict(color="rgba(0,0,0,0)"), hoverinfo="skip",
                                 name=f"{col} ±1 SD", legendgroup=f"{col} SD",
                                 visible=True if bands else "legendonly"), row=row, col=1)
    if same_y:
        fig.update_yaxes(matches="y")
    fig.update_layout(title=title, height=280 * rows + 120 if facets else 500,
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
    return fig


def _anomaly_figure(data, flags, variables, facets, same_y, joint):
    """Each variable's line with its anomalies marked, in panels or one chart."""
    rows = len(variables) if facets else 1
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True,
                        subplot_titles=variables if facets and rows > 1 else None, vertical_spacing=0.06)
    for i, col in enumerate(variables):
        row = i + 1 if facets else 1
        series = data[col].dropna()
        color = SERIES_COLORS[i % len(SERIES_COLORS)]
        fig.add_trace(go.Scatter(x=series.index, y=series, mode="lines", name=col, legendgroup=col,
                                 line=dict(color=color)), row=row, col=1)
        marked = series[flags[col].reindex(series.index, fill_value=False)]
        if not marked.empty:
            fig.add_trace(go.Scatter(x=marked.index, y=marked, mode="markers", name=f"{col} anomalies",
                                     legendgroup=col, marker=dict(color=ANOMALY_COLOR, size=8, symbol="circle-open",
                                                                  line=dict(width=2))), row=row, col=1)
    if same_y:
        fig.update_yaxes(matches="y")
    how = "joint" if joint else "per variable"
    title = f"Anomaly Detection - {variables[0]}" if len(variables) == 1 else f"Anomaly Detection ({how})"
    fig.update_layout(height=280 * rows + 120 if facets else 500, title=title)
    return fig


def _trend_figure(smoothed, fits, facets, same_y, window, subtitle):
    """Observed values (smoothed if a rolling window is set) with linear and quadratic trends."""
    names = list(fits)
    rows = len(names) if facets else 1
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True,
                        subplot_titles=names if facets and rows > 1 else None, vertical_spacing=0.06)
    for i, col in enumerate(names):
        row = i + 1 if facets else 1
        color = SERIES_COLORS[i % len(SERIES_COLORS)]
        fitted = fits[col]
        observed = smoothed[col].dropna() if window > 0 else fitted["observed"]
        label = f"{col} (rolling {window})" if window > 0 else col
        fig.add_trace(go.Scatter(x=observed.index, y=observed, mode="lines", name=label, legendgroup=col,
                                 line=dict(color=color), opacity=0.7), row=row, col=1)
        fig.add_trace(go.Scatter(x=fitted.index, y=fitted["linear"], mode="lines", name=f"{col} linear trend",
                                 legendgroup=col, line=dict(color=color, dash="dash", width=2)), row=row, col=1)
        fig.add_trace(go.Scatter(x=fitted.index, y=fitted["quadratic"], mode="lines", name=f"{col} quadratic trend",
                                 legendgroup=col, line=dict(color=color, dash="dot", width=2)), row=row, col=1)
    if same_y:
        fig.update_yaxes(matches="y")
    title = f"Trend Analysis for {names[0]}" if len(names) == 1 else "Trend Analysis"
    fig.update_layout(height=280 * rows + 120 if facets else 500, title=f"{title} ({subtitle})",
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
    return fig


def time_series_analysis(title="Analysis Section", extra_sections=(), sidebar=None, standalone=False):
    """The Time Series page. ``extra_sections`` are more menu entries (the Time Series module
    adds "Report"): picking one returns its name for the caller to show. ``sidebar(section)``
    adds the caller's sidebar tools under the menu. ``standalone``: the Time Series module,
    where there is no Load data page to refer to."""
    start_charts()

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
        na_values = ['', 'NA', 'N/A', 'na', 'n/a', 'NaN', 'nan', 'NULL', 'null', 'missing', '-', '--']
        df = None

        loaded = _loaded_frame()
        sources = ([LOADED_SOURCE] if loaded is not None else []) + ["Upload CSV", "GitHub Link"]
        source_type = st.radio("Select data source", sources, key="ts_source_type",
                               format_func=lambda s: PRELOADED if standalone and s == LOADED_SOURCE else s,
                               help="The data the app was started with (edalens.show(df), --data)."
                               if standalone else "The Load data page's dataset includes its cleaning "
                                                  "steps (filters, parsed dates, recoding...).")

        if source_type == LOADED_SOURCE:
            df = loaded
            st.caption(f"{len(df)} rows × {df.shape[1]} columns "
                       + ("preloaded." if standalone else "from the Load data page."))
        elif source_type == "Upload CSV":
            uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])
            if uploaded_file:
                try:
                    df = pd.read_csv(uploaded_file, na_values=na_values)
                    st.success("✅ File successfully uploaded!")
                except Exception as e:
                    st.error(f"❌ Failed to load CSV: {e}")
                    st.stop()

        else:
            github_url = st.text_input("Paste GitHub CSV URL")
            if github_url:
                try:
                    github_url = github_url.strip()
                    if "github.com" in github_url and "raw.githubusercontent.com" not in github_url:
                        github_url = github_url.replace("github.com", "raw.githubusercontent.com").replace("/blob/", "/")
                    if not github_url.lower().split("?")[0].endswith('.csv'):
                        st.error("❌ The provided link does not point to a CSV file.")
                        st.stop()
                    response = requests.get(github_url, timeout=10)
                    response.raise_for_status()
                    csv_content = response.content.decode('utf-8')
                    df = pd.read_csv(io.StringIO(csv_content), na_values=na_values)
                    st.success("✅ File successfully loaded from GitHub!")
                except Exception as e:
                    st.error(f"❌ Failed to load CSV: {e}")
                    st.stop()

        if df is not None:
            candidates = date_columns(df)
            if not candidates:
                st.warning(_NO_DATES[source_type == LOADED_SOURCE and not standalone])
                st.stop()
            date_col = st.selectbox("Select the date column", candidates, key=f"ts_date_col_{source_type}",
                                    help="Only columns whose values read as dates are listed.")
            if pd.api.types.is_datetime64_any_dtype(df[date_col]):
                dayfirst = True  # Already dates: the order does not matter.
            else:
                detected = guess_dayfirst(df[date_col])
                date_format = st.radio(
                    "Select date format",
                    options=[DAY_FIRST, MONTH_FIRST],
                    index=0 if detected else 1,
                    key=f"ts_date_format_{source_type}_{date_col}",
                    help="Preselected from the data: the order that reads the most dates and, "
                         "when both do, gives evenly spaced dates.",
                )
                dayfirst = date_format == DAY_FIRST
            series = _prepare(df, date_col, dayfirst)
            if series is None:
                st.stop()
            st.session_state['df'] = series
            st.session_state[ORIGIN_KEY] = _origin(source_type)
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

    numerical_cols = [col for col in df.columns if np.issubdtype(df[col].dtype, np.number)]

    use_multi = st.sidebar.checkbox("🔢 Use multiple variables", value=False,
                                    help="Enables multi-var support (Time Series Viz, Anomaly, Forecasting, Changepoint, Trend)")

    if use_multi:
        selected_vars = st.sidebar.multiselect(
            "Selected Variables (click ❌ to remove • order = legend order)",
            options=numerical_cols,
            default=numerical_cols[:1],
            key="multi_var_select"
        )
        if not selected_vars:
            st.error("Select at least one variable")
            st.stop()
    else:
        selected_col = st.sidebar.selectbox(
            "Select a variable to analyze",
            numerical_cols
        )
        selected_vars = [selected_col]

    selected_col = selected_vars[0]

    time_granularity = st.sidebar.selectbox(
        "Select summarization frequency",
        ["None", "Hourly", "Daily", "Weekly", "Monthly", "Quarterly", "Yearly"],
        index=0
    )
    aggregation_method = st.sidebar.selectbox(
        "Aggregation Method",
        ["Mean", "Sum"],
        index=0
    ) if time_granularity != "None" else "Raw"
    window = st.sidebar.number_input("Rolling Window (set 0 for no smoothing)", min_value=0, max_value=60, value=0)

    resample_map = {
        "None": None, "Hourly": FREQ["Hourly"], "Daily": "D", "Weekly": "W",
        "Monthly": FREQ["Monthly"], "Quarterly": FREQ["Quarterly"], "Yearly": FREQ["Yearly"]
    }
    resample_freq = resample_map[time_granularity]

    df_selected = df[selected_vars].copy()

    if resample_freq:
        agg_dict = {col: aggregation_method.lower() for col in selected_vars}
        df_unsmoothed = df_selected.resample(resample_freq).agg(agg_dict)
    else:
        df_unsmoothed = df_selected.copy()
    # The rolling window smooths what is plotted; anomalies and trends use the unsmoothed
    # values (smoothing would flatten the very spikes anomaly detection looks for), like
    # forecasting and changepoints.
    df_summary = df_unsmoothed.rolling(window).mean() if window > 0 else df_unsmoothed

    # ====================== ANALYSIS SECTIONS ======================

    if analysis_section == "Time Series Visualization":
        st.subheader("📈 Time Series Visualization")
        def bands_box(slot):
            return slot.checkbox("±1 SD bands", value=True, key="ts_sd_bands",
                                 help="Show or hide every variable's band of ±1 rolling standard deviation (of "
                                      "the unsmoothed values; window: the rolling window, or 7 points). Each band "
                                      "also has its own legend entry, to show or hide it alone.")

        layout, same_y, bands = _layout_choice(selected_vars, extra=bands_box)
        summary = f"{aggregation_method if resample_freq else 'Raw'}" + (f", rolling {window}" if window else "")

        def each(col):
            color = SERIES_COLORS[list(selected_vars).index(col) % len(SERIES_COLORS)]
            plotly_chart(_series_figure(df_summary, [col], df_unsmoothed, window, f"{col} ({summary})",
                                        bands=bands, colors=[color]))

        def together():
            plotly_chart(_series_figure(df_summary, selected_vars, df_unsmoothed, window, f"Time Series ({summary})",
                                        facets=layout == LAYOUTS[1], same_y=same_y, bands=bands))

        if len(selected_vars) == 1:
            each(selected_col)
        else:
            _by_layout(layout, selected_vars, each, together)

    elif analysis_section == "Decomposition & ACF/PACF":
        st.subheader("📉 Seasonal Decomposition")
        if len(selected_vars) > 1:
            st.caption("Each variable is decomposed on its own (trend, seasons and residual are already panels), "
                       "so several variables are shown in tabs.")

        decomposition_method = st.selectbox(
            "Select Decomposition Method", ["Statsmodels", "Prophet"], index=0
        )
        window_dec = st.slider("Seasonal window for decomposition", 2, 60, 12) \
            if decomposition_method == "Statsmodels" else None

        def decompose(col):
            if decomposition_method == "Statsmodels":
                try:
                    result = seasonal_decompose(df[col], model='additive', period=window_dec)
                    fig = result.plot()
                    pyplot(fig)
                except Exception as e:
                    st.warning(f"Decomposition failed: {e}")
            else:
                _prophet_note()
                df_prophet = df[[col]].reset_index().rename(columns={df.index.name or 'date': 'ds', col: 'y'})
                df_prophet['y'] = df_prophet['y'].ffill()
                try:
                    model = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=True)
                    model.fit(df_prophet)
                    forecast = model.predict(df_prophet[['ds']])

                    fig = make_subplots(rows=4, cols=1, subplot_titles=("Trend", "Yearly", "Weekly", "Daily"))
                    fig.add_trace(go.Scatter(x=forecast['ds'], y=forecast['trend'], mode='lines'), row=1, col=1)
                    if 'yearly' in forecast: fig.add_trace(go.Scatter(x=forecast['ds'], y=forecast['yearly'], mode='lines'), row=2, col=1)
                    if 'weekly' in forecast: fig.add_trace(go.Scatter(x=forecast['ds'], y=forecast['weekly'], mode='lines'), row=3, col=1)
                    if 'daily' in forecast: fig.add_trace(go.Scatter(x=forecast['ds'], y=forecast['daily'], mode='lines'), row=4, col=1)
                    fig.update_layout(height=800, title_text=f"Prophet Decomposition of {col}")
                    plotly_chart(fig)
                except Exception as e:
                    st.error(f"Prophet failed: {e}")

            st.subheader("🔁 ACF and PACF")
            fig_acf, ax = plt.subplots(1, 2, figsize=(12, 4))
            plot_acf(df[col].dropna(), ax=ax[0])
            plot_pacf(df[col].dropna(), ax=ax[1])
            pyplot(fig_acf)

        if len(selected_vars) == 1:
            decompose(selected_col)
        else:
            _by_layout(LAYOUTS[0], selected_vars, decompose, None)

    elif analysis_section == "Anomaly Detection":
        st.subheader("🚨 Anomaly Detection (Isolation Forest)")
        contamination = st.slider("Contamination", 0.01, 0.5, 0.05, 0.01,
                                  help="Expected share of anomalous points.")
        if window > 0:
            st.caption("ℹ️ Anomalies are found on the unsmoothed values: a rolling mean would flatten the spikes.")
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
        data = df_unsmoothed[selected_vars]
        judged = forecasting.local_deviation(data, int(level_window)) if relative else data
        if joint:
            joint_flags = forecasting.joint_anomalies(judged, contamination)
            flags = pd.DataFrame({col: joint_flags & data[col].notna() for col in selected_vars})
        else:
            flags = pd.DataFrame({col: forecasting.value_anomalies(judged[col], contamination) for col in selected_vars})
        layout, same_y = _layout_choice(selected_vars)
        _by_layout(layout, selected_vars,
                   lambda col: plotly_chart(_anomaly_figure(data, flags, [col], True, False, joint)),
                   lambda: plotly_chart(_anomaly_figure(data, flags, selected_vars, layout == LAYOUTS[1],
                                                        same_y, joint)))
        counts = {col: int(flags[col].sum()) for col in selected_vars}
        if joint:
            st.caption(f"{int(joint_flags.sum())} dates are unusual across {', '.join(selected_vars)} together.")
        else:
            st.caption(" · ".join(f"{col}: {n} anomalous points" for col, n in counts.items()))
        rows = flags.any(axis=1)
        if rows.any():
            with st.expander(f"Show the {int(rows.sum())} flagged dates"):
                table = data[rows].copy()
                if not joint and multi:
                    table["Anomalous in"] = flags[rows].apply(lambda r: ", ".join(c for c in selected_vars if r[c]), axis=1)
                st.dataframe(table)

    elif analysis_section == "Temporal Profiles":
        # Unchanged (single-var)
        st.subheader("🕒 Temporal Profiles")
        profile_unit = st.selectbox("Profile by", ["Hour of Day", "Day of Week", "Month", "Quarter", "Year"])
        df_profile = df[[selected_col]].copy()

        if profile_unit == "Hour of Day":
            df_profile['profile'] = df_profile.index.hour
        elif profile_unit == "Day of Week":
            df_profile['profile'] = df_profile.index.dayofweek
        elif profile_unit == "Month":
            df_profile['profile'] = df_profile.index.month
        elif profile_unit == "Quarter":
            df_profile['profile'] = df_profile.index.quarter
        else:
            df_profile['profile'] = df_profile.index.year

        profile_agg_method = st.selectbox(
            "Aggregation Method",
            ["Mean", "Median", "Sum", "Min", "Max", "Std"],
            key="profile_agg_method"
        )
        plot_type = st.radio("Plot type", ["Boxplot", "Lineplot"], horizontal=True)

        if plot_type == "Boxplot":
            fig = px.box(df_profile, x='profile', y=selected_col, title=f"Boxplot by {profile_unit}")
            plotly_chart(fig)
        else:
            agg_func = profile_agg_method.lower()
            profile_summary = df_profile.groupby('profile')[selected_col].agg([agg_func, 'std'])
            profile_summary.columns = ['value', 'std']

            fig = go.Figure()
            fig.add_trace(go.Scatter(x=profile_summary.index, y=profile_summary['value'],
                                     mode='lines+markers', name=profile_agg_method))
            fig.add_trace(go.Scatter(x=profile_summary.index, y=profile_summary['value'] + profile_summary['std'],
                                     mode='lines', name='Upper', line=dict(dash='dot')))
            fig.add_trace(go.Scatter(x=profile_summary.index, y=profile_summary['value'] - profile_summary['std'],
                                     mode='lines', name='Lower', line=dict(dash='dot')))
            fig.update_layout(
                title=f"Profile by {profile_unit} ({profile_agg_method})",
                xaxis_title=profile_unit,
                yaxis_title=selected_col
            )
            plotly_chart(fig)

    elif analysis_section == "Calendar Heatmap":

        st.subheader("📆 Calendar Heatmap")

        # === Colorscale selector (works for both Daily and Hourly) ===
        available_colorscales = [
            "Viridis", "Plasma", "Inferno", "Magma", "Cividis",
            "Blues", "Greens", "Reds", "YlOrRd", "RdYlBu",
            "Turbo", "Rainbow", "Jet", "Hot", "Gray"
        ]

        # Toggle between Daily and Hourly
        heatmap_type = st.radio(
            "Select heatmap type",
            options=["Daily", "Hourly"],
            horizontal=True,
            help="Daily: full years visible. Hourly: detailed month grid with hours"
        )

        agg_method = aggregation_method.lower() if aggregation_method != "Raw" else "mean"

        try:
            from plotly_calheatmap import calheatmap, hourly_calheatmap
        except ImportError:
            st.error("❌ Please install plotly-calheatmap:\n`pip install plotly-calheatmap`")
            st.stop()

        if heatmap_type == "Daily":
            # Daily view — all years visible
            daily_df = df[[selected_col]].resample('D').agg(agg_method).reset_index()
            daily_df.columns = ['date', selected_col]

            greens = ["#161b22", "#0e4429", "#006d32", "#26a641", "#39d353"]
            n_years = max(1, daily_df["date"].dt.year.nunique())

            fig = calheatmap(
                data=daily_df,
                x="date",
                y=selected_col,
                colors=greens,      # ← uses the selected colorscale
                scale_type="linear",
                zero_color="#161b22",
                nan_color="aliceblue",
                replace_nans_with_zeros=False,
                annotations=False,
                month_lines=True,
                week_start="monday",
                vertical=False,
                navigation=False,
                skip_empty_years=True,
                # One row per year: Plotly needs the gap below 1 / (rows - 1).
                total_height=CALENDAR_YEAR_PX * n_years,
                space_between_plots=min(0.08, 0.5 / max(1, n_years - 1)),
                gap=2,
                title=f"Daily Calendar Heatmap – {selected_col} ({aggregation_method})"
            )

        else:
            selected_colorscale = st.selectbox(
                        "Choose Colorscale",
                        options=available_colorscales,
                        index=0,  # default Viridis
                        help="Applies to both Daily and Hourly heatmaps"
                    )
            # Hourly view — month grid like your screenshot
            hourly_df = df[[selected_col]].resample(FREQ["Hourly"]).agg(agg_method).reset_index()
            hourly_df.columns = ['datetime', selected_col]
            hourly_df[selected_col] = hourly_df[selected_col].ffill().fillna(0)

            fig = hourly_calheatmap(
                data=hourly_df,
                x="datetime",
                y=selected_col,
                colorscale=selected_colorscale,   # ← uses the selected colorscale
                title=f"Hourly {selected_col} Heatmap ({aggregation_method})"
            )

            fig.update_layout(height=850)

        plotly_chart(fig)

    elif analysis_section == "Heatmap Profiles":
        # Unchanged (single-var)
        st.subheader("📅 Time Profiles Heatmap")
        df_time = df[[selected_col]].copy()

        df_time['year'] = df_time.index.year
        df_time['month'] = df_time.index.month
        df_time['hour'] = df_time.index.hour
        df_time['weekday'] = df_time.index.dayofweek
        df_time['week'] = df_time.index.isocalendar().week

        profile_type = st.selectbox(
            "Select Profile Type",
            ["Monthly", "Hourly", "Yearly", "Weekday", "Week of Year"],
            key="heatmap_profile_type"
        )

        heatmap_agg_method = st.selectbox(
            "Aggregation Method",
            ["Mean", "Median", "Sum", "Min", "Max", "Std"],
            key="heatmap_agg_method"
        )
        agg_func = heatmap_agg_method.lower()

        if profile_type == "Monthly":
            st.subheader("📅 Monthly Heatmap")
            heatmap_data = df_time.groupby(['year', 'month'])[selected_col].agg(agg_func).unstack()
            fig = px.imshow(
                heatmap_data,
                labels=dict(x="Month", y="Year", color=selected_col),
                x=["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
                y=heatmap_data.index,
                aspect="auto",
                color_continuous_scale="Viridis"
            )
            fig.update_layout(
                title=f"Monthly Heatmap ({heatmap_agg_method})",
                xaxis_title="Month",
                yaxis_title="Year",
                coloraxis_colorbar=dict(title=selected_col, thickness=20, len=0.8, x=1., y=0.5, yanchor="middle", tickformat=".2f", ticks="outside")
            )

        elif profile_type == "Hourly":
            st.subheader("⏰ Hourly Heatmap")
            heatmap_data = df_time.groupby(['year', 'hour'])[selected_col].agg(agg_func).unstack()
            fig = px.imshow(
                heatmap_data,
                labels=dict(x="Hour", y="Year", color=selected_col),
                x=[f"{h:02d}:00" for h in range(24)],
                y=heatmap_data.index,
                aspect="auto",
                color_continuous_scale="Viridis"
            )
            fig.update_layout(
                title=f"Hourly Heatmap ({heatmap_agg_method})",
                xaxis_title="Hour of Day",
                yaxis_title="Year",
                coloraxis_colorbar=dict(title=selected_col, thickness=20, len=0.8, x=1., y=0.5, yanchor="middle", tickformat=".2f", ticks="outside")
            )

        elif profile_type == "Yearly":
            st.subheader("📅 Yearly Heatmap")
            heatmap_data = df_time.groupby(['year'])[selected_col].agg(agg_func).to_frame().T
            fig = px.imshow(
                heatmap_data,
                labels=dict(x="Year", y="", color=selected_col),
                x=heatmap_data.columns,
                y=["Value"],
                aspect="auto",
                color_continuous_scale="Viridis"
            )
            fig.update_layout(
                title=f"Yearly Heatmap ({heatmap_agg_method})",
                xaxis_title="Year",
                yaxis_title="",
                coloraxis_colorbar=dict(title=selected_col, thickness=20, len=0.8, x=1., y=0.5, yanchor="middle", tickformat=".2f", ticks="outside")
            )

        elif profile_type == "Weekday":
            st.subheader("📅 Weekday Heatmap")
            heatmap_data = df_time.groupby(['year', 'weekday'])[selected_col].agg(agg_func).unstack()
            fig = px.imshow(
                heatmap_data,
                labels=dict(x="Day of Week", y="Year", color=selected_col),
                x=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
                y=heatmap_data.index,
                aspect="auto",
                color_continuous_scale="Viridis"
            )
            fig.update_layout(
                title=f"Weekday Heatmap ({heatmap_agg_method})",
                xaxis_title="Day of Week",
                yaxis_title="Year",
                coloraxis_colorbar=dict(title=selected_col, thickness=20, len=0.8, x=1., y=0.5, yanchor="middle", tickformat=".2f", ticks="outside")
            )

        elif profile_type == "Week of Year":
            st.subheader("📅 Week of Year Heatmap")
            heatmap_data = df_time.groupby(['year', 'week'])[selected_col].agg(agg_func).unstack()
            fig = px.imshow(
                heatmap_data,
                labels=dict(x="Week of Year", y="Year", color=selected_col),
                x=list(range(1, 54)),
                y=heatmap_data.index,
                aspect="auto",
                color_continuous_scale="Viridis"
            )
            fig.update_layout(
                title=f"Week of Year Heatmap ({heatmap_agg_method})",
                xaxis_title="Week of Year",
                yaxis_title="Year",
                coloraxis_colorbar=dict(title=selected_col, thickness=20, len=0.8, x=1., y=0.5, yanchor="middle", tickformat=".2f", ticks="outside")
            )

        plotly_chart(fig)

    elif analysis_section == "Forecasting":
        st.subheader(f"📈 Forecasting")
        methods = [forecasting.PROPHET, *forecasting.METHODS]
        method = st.selectbox(
            "Model", methods,
            help="All three also work in browser mode, where Prophet is a numpy version of its model.",
        )
        if method == forecasting.PROPHET:
            _prophet_note()

        variables = selected_vars if use_multi and len(selected_vars) > 1 else [selected_col]
        _forecasting(df, variables, method, time_granularity, aggregation_method, resample_map)

    # ============================================================
    # CHANGEPOINT ANALYSIS WITH PROPHET
    # ============================================================
    elif analysis_section == "Changepoint Analysis":

        st.subheader("🔍 Changepoint Analysis (Prophet)")
        _prophet_note()


        # --------------------------------------------------------
        # Helper function
        # --------------------------------------------------------

        def run_prophet_changepoints(
            df_prophet,
            changepoint_prior,
            sensitivity,
            forced_n,
            use_yearly
        ):


            # -----------------------------
            # Adaptive number of candidates
            # -----------------------------

            n_points = len(df_prophet)


            n_candidates = min(
                50,
                max(5, n_points // 10)
            )


            # -----------------------------
            # Prophet model
            # -----------------------------

            model = Prophet(
                yearly_seasonality=use_yearly,
                weekly_seasonality=False,
                daily_seasonality=False,
                n_changepoints=n_candidates,
                changepoint_range=0.95,
                changepoint_prior_scale=changepoint_prior,
                seasonality_mode="additive"
            )


            model.fit(df_prophet)


            forecast = model.predict(df_prophet)



            # -----------------------------
            # Extract Prophet deltas
            # -----------------------------

            deltas = (
                np.array(model.params["delta"])
                .mean(axis=0)
            )


            abs_deltas = np.abs(deltas)



            # ====================================================
            # NEW: two selection modes
            # ====================================================

            if forced_n is None:


                # ----- original behavior -----

                threshold = np.percentile(
                    abs_deltas,
                    sensitivity
                )


                selected_idx = np.where(
                    abs_deltas >= threshold
                )[0]


            else:


                # ----- fixed number mode -----

                selected_idx = (
                    np.argsort(abs_deltas)[::-1]
                    [:forced_n]
                )



            # chronological order for plotting

            selected_idx = np.sort(selected_idx)



            significant_cp = (
                model.changepoints
                .iloc[selected_idx]
            )



            # correct Date <-> Delta mapping

            cp_table = pd.DataFrame(
                {
                    "Date":
                        significant_cp.values,

                    "Delta":
                        deltas[selected_idx],

                    "Abs Delta":
                        abs_deltas[selected_idx]
                }
            )



            if len(cp_table):

                cp_table = (
                    cp_table
                    .sort_values(
                        "Abs Delta",
                        ascending=False
                    )
                )


            return (
                model,
                forecast,
                significant_cp,
                cp_table
            )



        # --------------------------------------------------------
        # Plot helper
        # --------------------------------------------------------

        def plot_changepoints(
            df_prophet,
            forecast,
            changepoints,
            title
        ):


            fig = go.Figure()


            fig.add_trace(
                go.Scatter(
                    x=df_prophet["ds"],
                    y=df_prophet["y"],
                    name="Observed",
                    mode="lines",
                    line=dict(width=2)
                )
            )


            fig.add_trace(
                go.Scatter(
                    x=forecast["ds"],
                    y=forecast["yhat"],
                    name="Forecast"
                )
            )


            fig.add_trace(
                go.Scatter(
                    x=forecast["ds"],
                    y=forecast["trend"],
                    name="Trend",
                    line=dict(
                        dash="dash"
                    )
                )
            )



            for cp in changepoints:

                fig.add_vline(
                    x=pd.to_datetime(cp),
                    line=dict(
                        color="red",
                        dash="dot",
                        width=2
                    )
                )


            fig.update_layout(
                title=title,
                xaxis_title="Date",
                height=650
            )


            plotly_chart(
                fig
            )



        # --------------------------------------------------------
        # Controls
        # --------------------------------------------------------

        col1, col2, col3, col4 = st.columns(4)



        with col1:

            changepoint_prior = st.slider(
                "Trend flexibility",
                0.01,
                0.5,
                0.15,
                0.01,
                help="Higher values allow more trend changes"
            )



        with col2:


            selection_mode = st.radio(
                "Selection mode",
                [
                    "Auto",
                    "Fixed number"
                ],
                horizontal=True
            )



        with col3:


            if selection_mode == "Auto":


                sensitivity = st.slider(
                    "Change importance percentile",
                    50,
                    99,
                    90,
                    step=1
                )


                forced_n = None



            else:


                forced_n = st.slider(
                    "Number of changepoints",
                    1,
                    20,
                    5,
                    step=1
                )


                sensitivity = None



        with col4:


            use_yearly = st.checkbox(
                "Yearly seasonality",
                False
            )



        layout, same_y = _layout_choice(selected_vars)
        results, tables = {}, {}
        for col in selected_vars:
            df_prophet = df[[col]].reset_index()
            df_prophet = df_prophet.rename(columns={df_prophet.columns[0]: "ds", col: "y"})
            if time_granularity != "None":
                df_prophet = (df_prophet.set_index("ds").resample(resample_map[time_granularity])
                              .agg({"y": aggregation_method.lower()}).reset_index())
            df_prophet["y"] = df_prophet["y"].ffill().bfill()
            with st.spinner(f"Fitting Prophet for {col}..."):
                model, forecast, changepoints, cp_table = run_prophet_changepoints(
                    df_prophet, changepoint_prior, sensitivity, forced_n, use_yearly)
            results[col] = (df_prophet, forecast, changepoints)
            tables[col] = cp_table

        def each(col):
            df_prophet, forecast, changepoints = results[col]
            plot_changepoints(df_prophet, forecast, changepoints, f"Changepoints - {col}")
            if len(tables[col]):
                st.write("### Detected Changepoints")
                st.dataframe(tables[col])
            else:
                st.info(f"No significant changepoints detected for {col}.")

        def together():
            plotly_chart(forecasting.changepoints_figure(results, "Changepoints (dotted lines, in each series' color)",
                                                         facets=layout == LAYOUTS[1], same_y=same_y))
            found = [t.assign(Variable=col)[["Variable", *t.columns]] for col, t in tables.items() if len(t)]
            none = [col for col, t in tables.items() if not len(t)]
            if found:
                st.write("### Detected Changepoints")
                st.dataframe(pd.concat(found, ignore_index=True), hide_index=True)
            if none:
                st.info(f"No significant changepoints detected for {', '.join(none)}.")

        if len(selected_vars) == 1:
            each(selected_col)
        else:
            _by_layout(layout, selected_vars, each, together)

    elif analysis_section == "Trend Analysis":
        st.subheader("📈 Trend Analysis")
        layout, same_y = _layout_choice(selected_vars)
        fits, rows = {}, []
        for col in selected_vars:
            try:
                fitted, summary = forecasting.trend_fit(df_unsmoothed[col])
            except forecasting.ForecastError as exc:
                st.warning(f"{col}: {exc}")
                continue
            fits[col] = fitted
            rows.append({"Variable": col, **summary})
        if not fits:
            return
        subtitle = f"{aggregation_method if resample_freq else 'Raw'}, {time_granularity} granularity"
        _by_layout(layout, list(fits),
                   lambda col: plotly_chart(_trend_figure(df_summary, {col: fits[col]}, True, False, window, subtitle)),
                   lambda: plotly_chart(_trend_figure(df_summary, fits, layout == LAYOUTS[1], same_y, window,
                                                      subtitle)))
        table = pd.DataFrame(rows)
        st.dataframe(table, hide_index=True,
                     column_config={c: st.column_config.NumberColumn(format="%.4g") for c in table.columns[2:]})
        st.caption("Trends are fitted against time, so gaps in the dates count. Slope: change per day and per "
                   "year (in the variable's units). p-value below 0.05: the trend is unlikely to be chance; with "
                   "seasonal or autocorrelated data it is optimistic. R² (quadratic) well above R² (linear) means "
                   "the trend bends.")

    # (All other sections you had are fully preserved above)
