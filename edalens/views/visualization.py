import warnings

import pandas as pd
import streamlit as st

from edalens import viz
from edalens.result import EDALensError
from edalens.utils import codegen, keep
from edalens.utils.categories import default_order, is_text_like, natural_sort, text_columns  # noqa: F401 (natural_sort: home)
from edalens.utils.data_processing import parse_dates
from edalens.utils.plot_utils import (
    ADDITIVE_AGGREGATIONS, BAR_AGGREGATIONS, BAR_ERRORS, BAR_SCALES, CANDLE_SOURCES, DATE_GROUPS, FIT_METHODS,
    HEATMAP_ROW_ORDERS, HEATMAP_SCALINGS, LINE_AGGREGATIONS, LINE_INTERVALS, MARGINAL_KINDS, RAW_VALUES, date_values,
    group_dates, has_weekend_dates,
)
from edalens.utils.ui import plotly_chart, reset_buttons, show_notes, start_charts

warnings.filterwarnings('ignore')

SAMPLE_ROWS = viz.SAMPLE_ROWS
MANY_LEVELS = 50  # Categories a chart can show and still be read.
MANY_OPTIONS = 200  # Values a Custom Order list can hold.
MANY_DATES = 400  # Bars of dates before they start grouped by week, month...
MANY_LABELS = 100  # Bars whose values can be read.
MAX_BARS = 1_000
# Plots with one bar or box per category of X.
ONE_PER_LEVEL = ("bars", "boxes", "catplot")
CI_STYLES = ("Points and error bars", "Line and band")
SAMPLED_PLOTS = viz.SAMPLED_PLOTS
FACET_PLOTS = viz.FACET_PLOTS

def visualization(plots=None):
    """The Visualization page. ``plots``: the plot types offered (None: all); with one,
    there is no Plot dropdown (finer modules such as ``--module viz.histogram``)."""
    start_charts("visualization")
    #st.subheader("🧪 Visualization: Interactive Data Exploration")

    # Check if filtered data exists in session state
    if "filtered_df" not in st.session_state:
        st.warning("Please upload and process a dataset in the Home section first.")
        return

    # Work on a copy: presentation changes below must not alter the shared
    # working frame used by Home, Missing Data, undo, and downloads.
    data = st.session_state["filtered_df"].copy()
    
    # Check if imputation has been applied based on operation history
    if "operations" in st.session_state and any(op["type"] == "impute" for op in st.session_state["operations"]):
        st.success("Using dataset with imputed values for visualization.")

    # Check if current_numeric_cols and current_categorical_cols exist
    if "current_numeric_cols" not in st.session_state or "current_categorical_cols" not in st.session_state:
        st.warning("Column type information is missing. Please assign variable types in the Home section.")
        return

    numeric_cols = st.session_state["current_numeric_cols"]
    categorical_cols = st.session_state["current_categorical_cols"]

    # Category orders set on the Load data page are where the plots' Custom Order starts.
    data_orders = {}
    for col in data.select_dtypes(include='category').columns:
        data_orders[col] = [str(c) for c in data[col].cat.categories]
        # Plain text from here on (missing values stay missing, not "nan").
        data[col] = data[col].astype(object).map(lambda v: str(v) if pd.notna(v) else v)

    # Define plot types
    PLOT_TYPES = [
        'bars', 'boxes', 'lineplot', 'histogram', 'density 1',
        'scatter', 'catplot', 'missingno',
        'pairplot', "heatmap", 'ridges', 'candlestick', 'waterfall'
    ]

    if not numeric_cols:
        PLOT_TYPES = [
            'bars', 'boxes', 'histogram',
            'scatter', 'catplot', 'missingno'
        ]
    # Density 2 and regression are scatter with a layer on; correlation and clustermap are
    # heatmap views. A module or a saved session that names them opens that plot instead.
    if plots:
        for target in ("scatter", "heatmap"):
            presets = [PLOT_PRESET_OF[p][1] for p in plots if PLOT_PRESET_OF.get(p, ("",))[0] == target]
            if presets and st.session_state.get(f"{target}_module_preset") != presets[0]:
                st.session_state[f"{target}_module_preset"] = presets[0]
                apply_plot_preset(target, presets[0])
        plots = list(dict.fromkeys(PLOT_PRESET_OF.get(p, (p,))[0] for p in plots))
    for key in ("_plot_type_selector",):
        if st.session_state.get(key) in PLOT_PRESET_OF:
            target, preset = PLOT_PRESET_OF[st.session_state[key]]
            apply_plot_preset(target, preset)
            st.session_state[key] = target
    old_plot = st.session_state.get("viz_state", {}).get("plot_type")
    if old_plot in PLOT_PRESET_OF:
        st.session_state.viz_state["plot_type"] = PLOT_PRESET_OF[old_plot][0]
    if plots:
        available = [p for p in plots if p in PLOT_TYPES]
        if not available:
            st.warning(f"The {', '.join(plots)} plot{'s' if len(plots) > 1 else ''} need numeric columns. "
                       "Assign variable types on the Load data page.")
            return
        PLOT_TYPES = available

    def first_group(options):
        """The first category with few enough values to read and draw; without one, the first
        dates (they can be grouped), else the column with the fewest values."""
        counts = {}
        for column in options:
            if column == "None":
                continue
            counts[column] = data[column].nunique()
            if counts[column] <= MANY_LEVELS:
                return column
        dates = (c for c in counts if date_values(data[c]) is not None)
        return next(dates, min(counts, key=counts.get, default=None))

    # --- SESSION STATE PERSISTENCE LOGIC ---
    if "viz_state" not in st.session_state:
        first_x = first_group(categorical_cols) if categorical_cols else (numeric_cols[0] if numeric_cols else None)
        st.session_state["viz_auto"] = {"x": first_x, "y": "None"}  # Not the user's choice.
        st.session_state.viz_state = {
            "plot_type": "bars",
            # Bars open as a count plot of the first column with few categories (Y = None).
            "x": first_x,
            "y": "None",
            "color": "None",
            "facet_col": "None",
            "facet_row": "None",
            "size": "None"
        }

    if "_plot_type_selector" not in st.session_state:
        st.session_state._plot_type_selector = st.session_state.viz_state["plot_type"]

    def role_options(plot, risk):
        """Columns allowed for X and Y by a plot type ('None' where the role is optional)."""
        def options(role):
            found = viz.allowed_columns(plot, role, data, numeric_cols, categorical_cols, strict=not risk)
            return ["None" if c is None else c for c in found]
        return options("x"), options("y")

    def remember(role, value):
        """Recent X/Y choices, newest first, so a later plot type can bring them back."""
        memory = st.session_state.setdefault("viz_memory", {"x": [], "y": []})
        if value not in (None, "None"):
            memory[role] = [value] + [v for v in memory[role] if v != value][:9]

    def zone_changed(role, key):
        remember(role, st.session_state[key])  # An explicit pick in the X or Y dropdown.

    def handle_plot_change():
        new_plot = st.session_state.get("_plot_type_selector", st.session_state.viz_state.get("plot_type", "bars"))
        state = st.session_state.viz_state
        old_plot, old_y = state["plot_type"], state["y"]
        state["plot_type"] = new_plot
        # What the outgoing plot showed counts as a choice, unless the last switch filled it in.
        auto = st.session_state.get("viz_auto", {})
        for role in ("x", "y"):
            if state[role] != auto.get(role):
                remember(role, state[role])
        memory = st.session_state.setdefault("viz_memory", {"x": [], "y": []})
        x_opts, y_opts = role_options(new_plot, st.session_state.get("risk_it_all", False))

        def pick(options, candidates, fallback):
            # Recent choices in this role, then in the other role (a numeric Y can become X).
            return next((c for c in candidates if c in options and c != "None"), fallback)

        # Bars and boxes take categories and numbers on both axes. They start upright (categories
        # in X), or horizontal when they come from a horizontal one.
        either_way = ("bars", "boxes")
        across = new_plot in either_way and old_plot in either_way and old_y not in (None, "None", *numeric_cols)
        if new_plot in either_way:
            numbers = [c for c in numeric_cols if c in x_opts] or x_opts
            groups = [c for c in x_opts if c not in numeric_cols and c != "None"] or x_opts
            x_opts, y_opts = (numbers, groups) if across else (groups, numbers)
        x_fallback = "None" if new_plot == "heatmap" else next((c for c in x_opts if c != "None"), "None")
        if new_plot in ONE_PER_LEVEL and not across:
            x_fallback = first_group([c for c in x_opts if c not in numeric_cols]) or x_fallback
        state["x"] = pick(x_opts, [*memory["x"], *memory["y"]], x_fallback)
        if new_plot in ['histogram', 'density 1', 'bars']:
            # No Y (bars start as a count plot; pick a numeric Y to aggregate it).
            state["y"] = "None"
            if across:  # A horizontal count plot.
                state["x"], state["y"] = "None", old_y
        elif across:
            state["y"] = old_y if old_y in y_opts else y_opts[0]
        else:
            # Two-variable plots need a Y other than X when there is one.
            y_candidates = [c for c in [*memory["y"], *memory["x"]] if c != state["x"]]
            y_fallback = next((c for c in y_opts if c not in ("None", state["x"])), y_opts[0])
            state["y"] = pick(y_opts, y_candidates, y_fallback)
        st.session_state["viz_auto"] = {"x": state["x"], "y": state["y"]}

        # The X/Y dropdowns hold their own value (see mapping_zone); move them to the choice.
        st.session_state["x_zone"] = state["x"]
        st.session_state["y_zone"] = state["y"]

    def reset_plot():
        # A module that opens on a shortcut (--module viz.clustermap) goes back to it.
        plot = st.session_state._plot_type_selector
        keep.reset(f"viz:{plot}", f"{plot}_module_preset")

    def reset_shared():
        keep.reset("viz", "viz_memory", "viz_auto", "category_orders", "category_orders_version")
        st.session_state.viz_state.update(x=None, y=None, color="None", facet_col="None", facet_row="None", size="None")
        handle_plot_change()  # X and Y as when the plot is first chosen.

    def order_select(label, var, values, sort=True):
        """A "Custom Order" multiselect whose order is kept per column for every plot.

        The order (and any categories removed from it) applies wherever the column
        appears again: another role, another plot type, or after other controls change.
        New categories in the data are appended.
        """
        version = st.session_state.get("data_version", 0)
        if st.session_state.get("category_orders_version") != version:
            st.session_state["category_orders"] = {}
            st.session_state["category_orders_version"] = version
        store = st.session_state["category_orders"]
        present = list(pd.unique(values.dropna()))
        if sort:
            present = natural_sort(present)
        saved = store.get(var)
        if saved:
            default = [v for v in saved["order"] if v in present]
            default += [v for v in present if v not in saved["known"]]
        elif var in data_orders:  # The order set on the Load data page.
            default = [v for v in data_orders[var] if v in present] + [v for v in present if v not in data_orders[var]]
        else:
            default = present
        # A stable key keeps the widget (and an open dropdown) steady while it is edited;
        # a widget that was not shown last run starts again from the saved order.
        with keep.scope("viz"):  # An order belongs to its column, in every plot.
            chosen = st.multiselect(label, options=present, default=default, key=f"category_order_{version}_{label}")
        if chosen != default:  # Only a user edit updates the shared order.
            known = set(saved["known"]) if saved else set()
            store[var] = {"order": list(chosen), "known": list(known | set(present))}
        return chosen

    def mapping_zone(label, options, key, state_value, role=None):
        # The widget keeps its value in session state; no `index`, which would come from
        # viz_state (one run behind the widget) and could reset a fresh selection.
        if st.session_state.get(key) not in options:
            st.session_state[key] = state_value if state_value in options else options[0]
        st.selectbox(label, options, key=key, label_visibility="collapsed",
                     on_change=zone_changed if role else None, args=(role, key) if role else None)

    def check_cardinality(var_name):
        if var_name and var_name != "None" and var_name in categorical_cols:
            n_unique = data[var_name].nunique()
            if n_unique > MANY_LEVELS:
                st.warning(f"⚠️ High cardinality in `{var_name}` ({n_unique} unique values). Rendering may be slow or cluttered.")

    # --- SIDEBAR CONTROLS (Plot Type & Risk) ---
    keep.set_scope("viz")  # Shared by every plot, up to the plot's own options.
    with st.sidebar:
        st.markdown("### Controls")
        risk_it_all = st.checkbox("Risk It All (Unlock all variable mappings)", value=False, key="risk_it_all")

    # --- VARIABLE POOL (VISUAL DISPLAY) ---
    with st.expander("🗂️ Variables Pool", expanded=False):
        cat_badges = "".join([f"<span style='background-color:#FF7F0E; color:white; padding:4px 10px; border-radius:12px; margin:4px; display:inline-block; font-size:12px;'>{c} (cat)</span>" for c in categorical_cols])
        num_badges = "".join([f"<span style='background-color:#1F77B4; color:white; padding:4px 10px; border-radius:12px; margin:4px; display:inline-block; font-size:12px;'>{n} (num)</span>" for n in numeric_cols])
        
        # Added max-height and overflow-y to enable vertical scrolling
        st.markdown(
            f"""
            <div style='
                padding: 10px; 
                border: 1px dashed #ccc; 
                border-radius: 5px; 
                text-align: center; 
                max-height: 120px; 
                overflow-y: auto; 
                margin-bottom: 10px;
            '>
                {cat_badges}{num_badges}
            </div>
            """, 
            unsafe_allow_html=True
        )

    # --- MAPPING ZONES (HORIZONTAL DROPDOWNS) ---
    if st.session_state._plot_type_selector not in PLOT_TYPES:
        # A plot this page does not offer (fewer plots, or no numeric columns): start on the first
        # one, with X and Y chosen for it.
        st.session_state._plot_type_selector = PLOT_TYPES[0]
        handle_plot_change()
    current_plot = st.session_state._plot_type_selector
    reset_buttons(f"viz:{current_plot}", "viz",
                  "The controls every plot shares: X, Y, Color, Facets, Size, Risk It All, Use all rows and the "
                  "custom orders. Changes the other plots too.", on_own=reset_plot, on_shared=reset_shared)

    x_opts, y_opts = role_options(current_plot, risk_it_all)

    cat_opts = ["None"] + (data.columns.tolist() if risk_it_all else categorical_cols)
    size_opts = ["None"] + (data.columns.tolist() if risk_it_all else numeric_cols)
    
    # Safely retrieve states for index mapping
    # Bars start on a category in X and boxes on a number in Y, not on None.
    first_x, first_y = (next((c for c in opts if c != "None" or current_plot != plot), None)
                        for plot, opts in (("bars", x_opts), ("boxes", y_opts)))
    if current_plot in ONE_PER_LEVEL and st.session_state.viz_state["x"] not in x_opts:
        first_x = first_group([c for c in x_opts if c not in numeric_cols]) or first_x
        st.session_state["viz_auto"] = {**st.session_state.get("viz_auto", {}), "x": first_x}  # Not the user's choice.
    s_x = st.session_state.viz_state["x"] if st.session_state.viz_state["x"] in x_opts else first_x
    s_y = st.session_state.viz_state["y"] if st.session_state.viz_state["y"] in y_opts else first_y
    s_color = st.session_state.viz_state["color"] if st.session_state.viz_state["color"] in cat_opts else "None"
    s_facet_c = st.session_state.viz_state["facet_col"] if st.session_state.viz_state["facet_col"] in cat_opts else "None"
    s_facet_r = st.session_state.viz_state["facet_row"] if st.session_state.viz_state["facet_row"] in cat_opts else "None"
    s_size = st.session_state.viz_state["size"] if st.session_state.viz_state["size"] in size_opts else "None"

    z1, z2, z3, z4, z5, z6, z7 = st.columns(7)
    
    # Create a dictionary to map your original names to the icon version
    # Updated dictionary with clearer visual metaphors
    PLOT_ICONS = {
        'bars': '📊 bars', 
        'boxes': '📦 boxes', 
        'lineplot': '📈 lineplot', 
        'histogram': '📶 histogram', 
        'density 1': '⛰️ density 1',    # Represents a single peak/bell curve
        'scatter': '🌌 scatter',  # Represents a field of scattered points/stars 
        'catplot': '🔀 catplot', 
        'missingno': '🕳️ missingno', 
        'pairplot': '🪟 pairplot',      # Represents a matrix grid of window panes
        "heatmap": '🔥 corr / heatmap',  # Correlation is its first view; the name says so.
        'ridges': '🏔️ ridges',
        'candlestick': '🕯️ candlestick',
        'waterfall': '🌊 waterfall'
    }


    with z1:
        st.markdown("**Plot**")
        if len(PLOT_TYPES) == 1:  # One plot: nothing to choose.
            st.markdown(PLOT_ICONS.get(PLOT_TYPES[0], PLOT_TYPES[0]))
        else:
            with keep.scope(None):  # A reset does not change the plot.
                st.selectbox(
                    "Plot",
                    PLOT_TYPES,
                    key="_plot_type_selector",
                    label_visibility="collapsed",
                    on_change=handle_plot_change,
                    format_func=lambda x: PLOT_ICONS.get(x, x)  # Shows icons without changing the actual value
                )
    with z2:
        st.markdown("**X**")
        mapping_zone("X", x_opts, "x_zone", s_x, role="x")
    with z3:
        st.markdown("**Y**")
        mapping_zone("Y", y_opts, "y_zone", s_y, role="y")
    with z4:
        st.markdown("**Color (Hue)**")
        mapping_zone("Color", cat_opts, "color_zone", s_color)
    with z5:
        st.markdown("**Facet Col**")
        mapping_zone("Facet Col", cat_opts, "facet_col_zone", s_facet_c)
    with z6:
        st.markdown("**Facet Row**")
        mapping_zone("Facet Row", cat_opts, "facet_row_zone", s_facet_r)
    with z7:
        st.markdown("**Size**")
        mapping_zone("Size", size_opts, "size_zone", s_size)

    # Synchronize state on change
    st.session_state.viz_state["x"] = st.session_state.x_zone
    st.session_state.viz_state["y"] = st.session_state.y_zone
    st.session_state.viz_state["color"] = st.session_state.color_zone
    st.session_state.viz_state["facet_col"] = st.session_state.facet_col_zone
    st.session_state.viz_state["facet_row"] = st.session_state.facet_row_zone
    st.session_state.viz_state["size"] = st.session_state.size_zone

    check_cardinality(st.session_state.color_zone)
    check_cardinality(st.session_state.facet_col_zone)
    check_cardinality(st.session_state.facet_row_zone)

    # Map UI zones to plotting logic variables
    plot_type = current_plot
    global_var_x = st.session_state.x_zone if st.session_state.x_zone != "None" else None
    global_var_y = st.session_state.y_zone if st.session_state.y_zone != "None" else None
    global_hue = st.session_state.color_zone if st.session_state.color_zone != "None" else None
    global_facet_col = st.session_state.facet_col_zone if st.session_state.facet_col_zone != "None" else None
    global_facet_row = st.session_state.facet_row_zone if st.session_state.facet_row_zone != "None" else None
    global_size = st.session_state.size_zone if st.session_state.size_zone != "None" else None
    # Candlestick and waterfall name every unused mapping themselves.
    if plot_type not in FACET_PLOTS + ("candlestick", "waterfall") and (global_facet_col or global_facet_row):
        st.info(f"ℹ️ The {plot_type} plot does not use Facet Col or Facet Row.")
    
    # Point-per-row plots slow the browser down on big data: draw a random sample unless asked.
    use_all_rows = False
    if plot_type in SAMPLED_PLOTS and len(data) > SAMPLE_ROWS:
        total = len(data)
        use_all_rows = st.sidebar.checkbox(f"Use all {total:,} rows (may be slow)", value=False, key="viz_use_all_rows")
        if not use_all_rows and plot_type == "scatter":  # Fits and densities use every row.
            st.info(f"ℹ️ Showing {SAMPLE_ROWS:,} of {total:,} rows as points so the page stays responsive; "
                    "densities and fits use every row. Tick **Use all rows** in the sidebar for every point.")
        elif not use_all_rows:
            data = data.sample(SAMPLE_ROWS, random_state=0).sort_index()
            st.info(f"ℹ️ Showing a random sample of {SAMPLE_ROWS:,} of {total:,} rows so the page stays "
                    "responsive. Tick **Use all rows** in the sidebar for every row.")

    def render_side_by_side(config_fn, plot_fn, config_width=0.32):
        config_col, plot_col = st.columns([config_width, 1 - config_width], gap="large")
        with config_col:
            config_fn()
        with plot_col:
            plot_fn()

    def ids(mapping, label):
        """An option's identifier in ``eda.viz`` for the page's label (so the code reads well)."""
        return next((k for k, v in mapping.items() if v == label), label)

    def run(func, **kwargs):
        """Call an ``eda.viz`` tool; its errors show as warnings (None then)."""
        try:
            return func(data, **kwargs)
        except EDALensError as exc:
            st.warning(str(exc))
            return None

    def axis_roles():
        """(category, number, horizontal) of the chosen X and Y; a warning (and None) if they cannot be drawn."""
        try:
            return viz.axis_roles(plot_type, data, global_var_x, global_var_y, strict=not risk_it_all)
        except EDALensError as exc:
            st.warning(str(exc))
            return None

    def show(result, plotly_code=None, **kwargs):
        """The chart, its notes, and the code: the EDALens call, then plotly express when there is one."""
        show_notes(result.notes, skip=("sampled",), wording={
            "top": lambda text: text.replace(" (top=None for all).", ". Change it in Plot Configuration.")})
        code = {"EDALens": result.values["code"], "Plotly": plotly_code} if plotly_code else result.values["code"]
        plotly_chart(result.figure(), code=code, **kwargs)

    def custom_orders(frame, roles, label_format="Custom Order for {label}: {var}", skip=(), keep_empty=True):
        """Custom Order widgets for the text columns among ``roles`` ((column, label) pairs)."""
        orders = {}
        for var, label in roles:
            if var and var != 'None' and var not in skip and var in frame.columns and var not in orders \
                    and is_text_like(frame[var]):
                if frame[var].nunique() > MANY_OPTIONS and var not in data_orders:
                    continue  # A list of thousands of values to drag freezes the browser.
                order = order_select(label_format.format(label=label, var=var), var, frame[var])
                if (order or keep_empty) and order != default_order(frame[var]):
                    orders[var] = order  # Only orders that differ from the tool's own default.
        return orders

    max_rows = None if use_all_rows else viz.SAMPLE_ROWS
    strict = not risk_it_all

    keep.set_scope(f"viz:{plot_type}")

    # Plot rendering function
    def render_plot():
        # Non-interactive plot types
        if plot_type == "pairplot":
            result = run(viz.pairplot, color=global_hue, max_rows=max_rows, strict=strict)
            if result:
                show(result)

        elif plot_type == "missingno":
            with st.sidebar.expander("⚙️ Plot Configuration", expanded=False):
                tplot = st.selectbox("Plot Type", ["matrix", "bars", "heatmap", "dendrogram"])
                if tplot == "bars":
                    hide_no_missing = st.checkbox("Hide Variables Without Missing Values", value=False)
                else:
                    hide_no_missing = False
            result = run(viz.missing, kind=tplot, hide_complete=hide_no_missing)
            if result:
                show(result)

        # Interactive plot types
        else:
            if plot_type == 'bars':
                # The category (var_x) can be in X or in Y, for vertical or horizontal bars. The
                # other side decides the plot: None -> rows counted (a count plot); a numeric
                # column (var_y) -> that column aggregated (e.g. monthly kWh).
                roles = axis_roles()
                if roles is None:
                    return
                var_x, var_y, horizontal = roles
                category_axis, value_axis = ("Y", "X") if horizontal else ("X", "Y")
                hue = global_hue
                facet_col = global_facet_col
                facet_row = global_facet_row

                with st.sidebar.expander("⚙️ Plot Configuration", expanded=False):
                    tplot = st.selectbox("Plot Type", ["bars", "heatmap"])
                    if var_y is None:
                        st.caption(f"{value_axis} is None: bars count the rows in each {category_axis} category. "
                                   f"Pick a numeric {value_axis} to plot its values instead.")
                        aggregation = "Count"
                    else:
                        aggregation = st.selectbox(
                            f"Aggregate {var_y} per bar", BAR_AGGREGATIONS, index=0,
                            help="Sum suits totals (monthly kWh); with one row per category it is the value itself.")
                    scales = [s for s in BAR_SCALES
                              if (hue or s != "Percent within color") and (var_x or s != "Percent within X")]
                    if aggregation in ADDITIVE_AGGREGATIONS:
                        scale = st.selectbox(
                            "Show as", scales, index=0,
                            format_func=lambda s: ("Counts" if var_y is None else "Values") if s == "Values"
                            else s.replace("within X", f"within {category_axis}"),
                            help="Percentages are taken within each facet panel.")
                    else:
                        scale = "Values"
                    error = st.selectbox("Error bars", BAR_ERRORS, index=0) if aggregation == "Mean" and tplot == "bars" else "None"
                    stacked = st.radio("Bar layout", ["Grouped", "Stacked"], horizontal=True) == "Stacked" if (hue and tplot == "bars") else False
                    labels_slot = st.empty()

                    plot_data = data.copy()
                    if hue is not None and hue != var_x: plot_data[hue] = plot_data[hue].astype(str)
                    # A date X (datetime column, or text that is all dates) is plotted on a time
                    # axis in date order, optionally grouped by week, month, quarter or year.
                    x_dates = None if var_x is None else date_values(plot_data[var_x])
                    dayfirst_x = True
                    if x_dates is not None and not pd.api.types.is_datetime64_any_dtype(plot_data[var_x]):
                        if not st.checkbox(f"Day First when {category_axis} holds dates (e.g., 31/12/2023)", value=True):
                            x_dates = date_values(plot_data[var_x], dayfirst=False)
                            dayfirst_x = False
                    date_group = None
                    if x_dates is not None:
                        groups = list(DATE_GROUPS)  # From the finest to the coarsest.
                        fits = [g for g in groups if group_dates(x_dates, g).nunique() <= MANY_DATES]
                        start = fits[0] if fits else groups[-1]
                        date_group = st.selectbox(f"Group dates in {var_x} by", groups, index=groups.index(start),
                                                  help="Month on daily readings gives monthly totals (Sum) or averages (Mean).")
                        if start != groups[0]:
                            st.caption(f"{var_x} has {x_dates.nunique():,} dates, so they start grouped.")
                        plot_data[var_x] = group_dates(x_dates, date_group)
                    levels = 0 if var_x is None else plot_data[var_x].nunique()
                    top = None
                    if x_dates is None and levels > MANY_LEVELS:
                        top = st.number_input("Bars to show (the largest)", 1, min(levels, MAX_BARS), MANY_LEVELS)
                    show_labels = labels_slot.checkbox("Show values on bars", value=levels <= MANY_LABELS or top is not None) \
                        if tplot == "bars" else True
                    orders = custom_orders(plot_data, [(var_x, category_axis), (hue, 'Hue'), (facet_col, 'Col'),
                                                       (facet_row, 'Row')],
                                           skip=(var_x,) if x_dates is not None else ())

                result = run(viz.bars, x=global_var_x, y=global_var_y, color=hue, facet_col=facet_col, facet_row=facet_row, kind=tplot,
                             agg=None if var_y is None else ids(viz.BAR_AGG_IDS, aggregation),
                             scale=ids(viz.BAR_SCALE_IDS, scale), error=ids(viz.BAR_ERROR_IDS, error), stacked=stacked,
                             labels=show_labels, date_group=ids(viz.DATE_GROUP_IDS, date_group) if date_group else None,
                             dayfirst=dayfirst_x, top=top, orders=orders or None, strict=strict)
                if result is None:
                    return
                code = None
                if tplot == "bars":
                    values = result.values
                    code = codegen.bars(
                        values["category"], var_y, hue, (facet_col, facet_row), values["aggregation"], values["scale"],
                        values["error"], values["stacked"], values["category_orders"], result.title,
                        values["value_label"], horizontal=horizontal, single=values["single"], top=top,
                        # The CSV holds dates as text, so the code always parses them.
                        dates=codegen.dates_block(var_x, dayfirst_x, date_group) if x_dates is not None else None)
                show(result, code)

            elif plot_type == 'boxes':
                var_x_used = global_var_x
                var_y_used = global_var_y
                hue_used = global_hue
                facet_col_used = global_facet_col
                facet_row_used = global_facet_row

                # A number in Y gives vertical boxes and in X horizontal ones; the other side groups.
                roles = axis_roles()
                if roles is None:
                    return
                cat_var, _, horizontal = roles
                if not risk_it_all and cat_var not in categorical_cols:
                    cat_var = None

                with st.sidebar.expander("⚙️ Plot Configuration", expanded=False):
                    tplot = st.selectbox("Plot Type", ["boxplot", "violin"])
                    swarm_points = st.checkbox("Overlay Swarm of Points", value=False)
                    band_interval = st.checkbox("Show Band Interval (CI around means)", value=False)
                    ci_level = st.selectbox("Confidence Interval Level", ["68%", "95%", "99%"], index=1) if band_interval else "95%"
                    # Several colors or panels: a line and band per color crowd the plot; points stay readable.
                    busy = bool(facet_col_used or facet_row_used or hue_used)
                    ci_style = st.selectbox("Mean ± CI shown as", CI_STYLES, index=0 if busy else 1,
                                            key=f"box_ci_style_{busy}", help="Points: each group's mean with its error bar, "
                                            "on its box. Line and band: means joined across the categories.") \
                        if (band_interval and cat_var) else CI_STYLES[0]
                    ci_level_value = {"68%": 0.68, "95%": 0.95, "99%": 0.99}[ci_level]

                    plot_data = data.copy()
                    if hue_used is not None and hue_used in plot_data.columns: plot_data[hue_used] = plot_data[hue_used].astype(str)
                    orders = custom_orders(plot_data, [(cat_var, 'y' if horizontal else 'x'), (hue_used, 'hue'),
                                                       (facet_col_used, 'col'), (facet_row_used, 'row')])

                result = run(viz.boxes, x=var_x_used, y=var_y_used, color=hue_used, facet_col=facet_col_used,
                             facet_row=facet_row_used, kind="box" if tplot == "boxplot" else "violin", points=swarm_points,
                             interval=ci_level_value if band_interval else None,
                             interval_style=("points" if ci_style == CI_STYLES[0] else "band") if (band_interval and cat_var) else None,
                             orders=orders or None, strict=strict)
                if result is None:
                    return
                notes = [n for n, on in (("# EDALens also marks each group's mean ± CI.", band_interval),
                                         ("# EDALens also overlays a swarm of the points.", swarm_points)) if on]
                code = codegen.simple(
                    "box" if tplot == "boxplot" else "violin", x=result.values["x_used"], y=result.values["y_used"],
                    orientation="h" if horizontal else None, color=hue_used, facet_col=facet_col_used, facet_row=facet_row_used, box=True if tplot == "violin" else None,
                    category_orders=result.values["category_orders"], note="\n".join(notes) or None)
                show(result, code, width="content" if result.values["single"] else "stretch")

            elif plot_type == 'lineplot':
                var_x = global_var_x
                var_y = global_var_y
                hue_used = global_hue if global_hue != var_x else None
                facet_col_used = global_facet_col
                facet_row_used = global_facet_row

                with st.sidebar.expander("⚙️ Plot Configuration", expanded=False):
                    style_cols = ['None'] + (data.columns.tolist() if risk_it_all else categorical_cols)
                    width_cols = ['None'] + (data.columns.tolist() if risk_it_all else numeric_cols)

                    aggregation = st.selectbox(
                        "Aggregation", LINE_AGGREGATIONS, index=0,
                        help="How the Y values at each X step become one point. "
                             f"'{RAW_VALUES}' plots every row, joined in X order (e.g., a series with one value per date).")
                    interval, interval_style = "None", "Band"
                    if aggregation == "Mean":
                        interval = st.selectbox("Spread around the mean", list(LINE_INTERVALS), index=0,
                                                help="A confidence interval of the mean, or ±1 standard deviation.")
                        if interval != "None":
                            interval_style = st.radio("Show spread as", ["Band", "Error bars"], horizontal=True)
                    show_markers = st.checkbox("Show Markers", value=True)
                    style = st.selectbox("Line Style (Categorical)", style_cols, index=0,
                                         help="Splits lines by this variable, drawn solid, dashed, dotted...")
                    width = st.selectbox("Line Width (Numeric)", width_cols, index=0,
                                         help="Each line's width follows its mean of this variable.")
                    style_used = None if style == 'None' else style
                    width_used = None if width == 'None' else width

                    plot_data = data.copy()
                    for name in (hue_used, style_used):
                        if name and name in plot_data.columns and not is_text_like(plot_data[name]):
                            plot_data[name] = plot_data[name].astype(str)

                    # A date X (datetime column, or text that is all dates) is plotted on a time
                    # axis in date order, optionally grouped by week, month, quarter or year.
                    x_dates = date_values(plot_data[var_x])
                    dayfirst_x = True
                    if x_dates is not None and not pd.api.types.is_datetime64_any_dtype(plot_data[var_x]):
                        if not st.checkbox("Day First when X holds dates (e.g., 31/12/2023)", value=True):
                            x_dates = date_values(plot_data[var_x], dayfirst=False)
                            dayfirst_x = False
                    date_group = None
                    if x_dates is not None:
                        date_group = st.selectbox(f"Group dates in {var_x} by", list(DATE_GROUPS), index=0,
                                                  help="Month on daily readings gives monthly totals (Sum) or averages (Mean).")
                    orders = custom_orders(plot_data, [(var_x, "x"), (hue_used, "hue"), (style_used, "style"),
                                                       (facet_col_used, "col"), (facet_row_used, "row")],
                                           label_format="Custom Order for {label}: {var}",
                                           skip=(var_x,) if x_dates is not None else ())

                result = run(viz.lineplot, x=var_x, y=var_y, color=hue_used, facet_col=facet_col_used,
                             facet_row=facet_row_used, style=style_used, width=width_used,
                             agg=ids(viz.LINE_AGG_IDS, aggregation), interval=ids(viz.LINE_INTERVAL_IDS, interval),
                             interval_style="band" if interval_style == "Band" else "errorbars", markers=show_markers,
                             date_group=ids(viz.DATE_GROUP_IDS, date_group) if date_group else None,
                             dayfirst=dayfirst_x, orders=orders or None, strict=strict)
                if result is None:
                    return
                values = result.values
                code = codegen.lineplot(
                    var_x, var_y, values["line_keys"] + values["panel_keys"], hue_used, style_used, facet_col_used,
                    facet_row_used, values["aggregation"], values["interval"], show_markers, values["category_orders"],
                    result.title, values["y_title"],
                    dates=codegen.dates_block(var_x, dayfirst_x, date_group) if x_dates is not None else None)
                show(result, code)

            elif plot_type == 'ridges':
                var_x = global_var_x
                var_y = global_var_y
                hue = global_hue

                cat_cols = text_columns(data, include_bool=True)
                no_hue, orders, selected_columns = False, {}, None
                overlap_options = {}

                with st.sidebar.expander("⚙️ Plot Configuration", expanded=False):
                    style = st.radio("Style", list(viz.RIDGE_STYLE_IDS.values()), horizontal=True,
                                     help="Overlapping lines puts the rows close together in one panel, each hiding "
                                          "the ones behind it, like the plot of the pulsar CP 1919.")
                    overlap = style == viz.RIDGE_STYLE_IDS["overlap"]
                    only_numeric = not var_y or (len(cat_cols) == 0 and not overlap)
                    height = 200
                    if overlap:
                        if var_y:
                            means = {f"Mean of {c}": c for c in numeric_cols if c not in (var_x, var_y)}
                            measure = st.selectbox(
                                "Height of the lines", ["Density of X", *means],
                                help="A density shows how often each X value occurs. The mean of a column draws one "
                                     "profile per row, e.g. X = hour and Y = month.")
                            if measure in means:
                                overlap_options["value"] = means[measure]
                        overlap_options["peak"] = st.slider("Peak height (rows)", 0.5, 15.0, 3.0, 0.5)
                        overlap_options["spacing"] = st.slider("Space between rows (pixels)", 0, 100, 0, 1,
                                                               help="0: chosen from the number of rows.")
                        overlap_options["dark"] = st.checkbox("Light lines on black", value=False)
                        overlap_options["style"] = "overlap"
                    else:
                        height = st.slider("Height (each row)", 5, 500, 200, 5)
                    if not only_numeric:
                        if data[var_y].dropna().nunique() > (viz.MAX_OVERLAP_ROWS if overlap else 100):
                            only_numeric = "value" not in overlap_options  # The tool says so.
                        else:
                            no_hue = st.checkbox("One color per row" if overlap else "No Hue?", value=False)
                            hue_param = var_y if no_hue else hue
                            orders = custom_orders(data, [(var_y, "Y")])
                            if hue_param != var_y and hue_param in data.columns:
                                orders.update(custom_orders(data, [(hue_param, "Hue")]))

                if only_numeric:
                    with st.sidebar.expander("⚙️ Numeric Columns Config", expanded=True):
                        numeric_options = data.select_dtypes(include=['number']).columns.tolist()
                        selected_columns = st.multiselect("Select Numeric Columns for Ridge Plot", options=numeric_options,
                                                          default=numeric_options)
                    if not selected_columns:
                        st.warning("Please select at least one numeric variable.")
                        st.stop()

                result = run(viz.ridges, x=var_x, y=var_y, color=hue, columns=selected_columns, row_height=height,
                             by_row_color=no_hue, orders=orders or None, **overlap_options)
                if result and overlap:  # Its own colors: Streamlit's theme would repaint the titles.
                    show(result, theme=None)
                elif result:
                    show(result)

            elif plot_type == 'histogram':
                var_x = global_var_x
                hue_var = global_hue if global_hue else 'None'
                facet_col = global_facet_col if global_facet_col else 'None'
                facet_row = global_facet_row if global_facet_row else 'None'

                with st.sidebar.expander("⚙️ Plot Configuration", expanded=False):
                    multiple = st.selectbox("Multiple", ["layer", "dodge", "stack"])
                    stat = st.selectbox("Stat", ["count", "probability", "percent", "density"])
                    element = st.selectbox("Element", ["bars", "step"])
                    fill_alpha = st.slider("Fill opacity", 0.0, 1.0, 0.3, 0.05,
                                           help="Fill under each step outline; 0 draws the outline only.") if element == "step" else 0.3
                    bar_opacity = st.slider("Bar opacity", 0.1, 1.0, 0.6 if multiple == "layer" else 1.0, 0.05,
                                            help="Below 1, layered colors show through each other.") if element == "bars" else None
                    common_norm = st.checkbox(
                        "Common Norm", value=False, disabled=stat == "count" or hue_var == "None",
                        help="On: all colors in a panel are normalized together, so each color's area is its share "
                             "of the panel. Off: each color is normalized on its own (each has area 1 or 100%). "
                             "Needs a Color and a stat other than count.")
                    common_norm = common_norm and stat != "count" and hue_var != "None"
                    cumulative = st.checkbox("Cumulative", value=False)

                    plot_data = data.copy()
                    if hue_var != "None" and hue_var in plot_data.columns: plot_data[hue_var] = plot_data[hue_var].astype(str)
                    orders = custom_orders(plot_data, [(var_x, 'X'), (hue_var, 'Hue'), (facet_col, 'Col'), (facet_row, 'Row')])

                hue_used = hue_var if hue_var != "None" else None
                col_used = facet_col if facet_col != "None" else None
                row_used = facet_row if facet_row != "None" else None
                result = run(viz.histogram, x=var_x, color=hue_used, facet_col=col_used, facet_row=row_used,
                             multiple=multiple, stat=stat, element=element, fill=fill_alpha,
                             opacity=None if bar_opacity == (0.6 if multiple == "layer" else 1.0) else bar_opacity,
                             common_norm=common_norm, cumulative=cumulative, orders=orders or None,
                             strict=strict)
                if result is None:
                    return
                code = codegen.histogram(
                    var_x, hue_used, col_used, row_used, stat, cumulative, multiple, result.values["bar_opacity"],
                    result.values["category_orders"], element == "step", common_norm)
                show(result, code)

            elif plot_type == "density 1":
                var_x = global_var_x
                var_y = None
                hue_var = global_hue if global_hue else 'None'
                facet_col = global_facet_col if global_facet_col else 'None'
                facet_row = global_facet_row if global_facet_row else 'None'

                with st.sidebar.expander("⚙️ Plot Configuration", expanded=False):
                    multiple = st.selectbox("Multiple", ["layer", "stack"])
                    common_norm = st.checkbox(
                        "Common Norm", value=False, disabled=hue_var == 'None',
                        help="On: all colors in a panel are normalized together, so each curve's area is its "
                             "share of the panel. Off: each curve has area 1. Needs a Color.") and hue_var != 'None'
                    cumulative = st.checkbox("Cumulative Density", value=False)
                    rug = st.checkbox("Add Rug Plot?", value=False, help="A tick under the curves for each value.")

                    orders = custom_orders(data, [(var_x, 'x'), (var_y, 'y'), (hue_var, 'hue'), (facet_col, 'col'),
                                                  (facet_row, 'row')])

                roles = dict(color=None if hue_var == 'None' else hue_var,
                             facet_col=None if facet_col == 'None' else facet_col,
                             facet_row=None if facet_row == 'None' else facet_row)
                result = run(viz.density, x=var_x, **roles, multiple=multiple, common_norm=common_norm,
                             cumulative=cumulative, rug=rug, orders=orders or None, strict=strict)
                if result:
                    show(result)

            elif plot_type == 'scatter':
                draw_scatter(data, global_var_x, global_var_y, global_hue, global_facet_col, global_facet_row,
                             global_size, risk_it_all, numeric_cols, categorical_cols, custom_orders, run, show,
                             max_rows, strict)

            elif plot_type == 'catplot':
                var_x = global_var_x
                var_y = global_var_y
                hue = global_hue if global_hue else 'None'
                col = global_facet_col if global_facet_col else 'None'
                row = global_facet_row if global_facet_row else 'None'
                size_var = global_size if global_size else 'None'

                with st.sidebar.expander("⚙️ Plot Configuration", expanded=False):
                    kind = st.selectbox("Kind", ["strip", "swarm"])
                    global_point_size = st.slider("Global Marker Size", 5, 50, 10, 5)
                    orders = custom_orders(data, [(var_x, 'X Variable'), (var_y, 'Y Variable'), (hue, 'Hue'),
                                                  (col, 'Facet Column'), (row, 'Facet Row')],
                                           label_format="Custom Order for {label} ({var})", keep_empty=False)

                result = run(viz.catplot, x=var_x, y=var_y, color=None if hue == 'None' else hue,
                             facet_col=None if col == 'None' else col, facet_row=None if row == 'None' else row,
                             size=None if size_var == 'None' else size_var, kind=kind, marker_size=global_point_size,
                             orders=orders or None, max_rows=max_rows, strict=strict)
                if result is None:
                    return
                code = codegen.simple(
                    "strip", x=var_x, y=var_y, color=hue, facet_col=col, facet_row=row,
                    category_orders=result.values["category_orders"],
                    note="# EDALens sizes the points by the Size column." if size_var != 'None' else None)
                show(result, code)

            elif plot_type in ('candlestick', 'waterfall'):
                var_x = global_var_x
                var_y = global_var_y
                unused = [name for name, used in (("Color", global_hue), ("Facet Col", global_facet_col), ("Facet Row", global_facet_row), ("Size", global_size)) if used]
                if unused:
                    st.info(f"ℹ️ {plot_type.capitalize()} plots do not use {', '.join(unused)}.")

                with st.sidebar.expander("⚙️ Plot Configuration", expanded=False):
                    dayfirst = st.checkbox("Day First when X holds dates (e.g., 31/12/2023)", value=True,
                                           key=f"{plot_type}_dayfirst")
                    x_values = data[var_x].dropna()
                    orders = {}
                    # Dates are plotted in date order; other text gets a custom order.
                    if is_text_like(x_values) and not parse_dates(x_values, dayfirst).notna().all():
                        orders[var_x] = order_select(f"Custom Order for x: {var_x}", var_x, data[var_x], sort=False)
                    if plot_type == 'candlestick':
                        source = st.radio("Candles from", CANDLE_SOURCES, index=0,
                                          help="One value column: each X step's first, highest, lowest and last value. "
                                               "Or pick existing Open/High/Low/Close columns.")
                        ohlc_cols = None
                        if source == CANDLE_SOURCES[1]:
                            ohlc_cols = []
                            for name in ("Open", "High", "Low", "Close"):
                                guess = next((c for c in numeric_cols if c.lower() == name.lower()), var_y)
                                ohlc_cols.append(st.selectbox(name, numeric_cols, index=numeric_cols.index(guess) if guess in numeric_cols else 0))
                        range_slider = st.checkbox("Range Slider", value=False)
                        weekends = has_weekend_dates(data[var_x], dayfirst)
                        hide_weekends = st.checkbox(
                            "Hide weekend gaps", value=not weekends,
                            help="Removes Saturdays and Sundays from the date axis, so trading days sit side by side. "
                                 "On by default when no row falls on a weekend; it would hide weekend candles otherwise.",
                        ) if weekends is not None else False
                    else:
                        aggregation_method = st.selectbox("Change per X step", ["Sum", "Mean"], index=0)
                        show_total = st.checkbox("Show Total Bar", value=True)

                if plot_type == 'candlestick':
                    result = run(viz.candlestick, x=var_x, y=None if ohlc_cols else var_y, ohlc=ohlc_cols,
                                 range_slider=range_slider, hide_weekends=hide_weekends, dayfirst=dayfirst,
                                 orders=orders or None, strict=strict)
                else:
                    result = run(viz.waterfall, x=var_x, y=var_y, agg=aggregation_method.lower(), total=show_total,
                                 dayfirst=dayfirst, orders=orders or None, strict=strict)
                if result:
                    show(result)

            elif plot_type == 'heatmap':
                draw_heatmap(data, global_var_x, global_var_y, numeric_cols, custom_orders, run, show)

    if not data.empty:
        render_plot()
        st.markdown(
            """
            <hr style="margin-top:2em;margin-bottom:1em;">
            <div style="text-align: center; color: gray; font-size: 0.9em;">
            Explore. Understand. Inspire. 🚀 | Powered by Streamlit + Plotly.
            </div>
            """,
            unsafe_allow_html=True
        )
    else:
        st.warning("The dataset is empty after preprocessing. Please check your data or selections in the Home section.")

def regression_table(table, x, y, order):
    """The OLS results of each panel and color under a regression plot."""
    from edalens.utils.ui import report

    if table.empty:
        return
    model = f"{y} = a + b·{x}" if order == 1 else f"{y} = polynomial of order {order} in {x}"
    st.markdown(f"**Regression for each panel** ({model}, ordinary least squares)")
    formats = {c: st.column_config.NumberColumn(format="%.4g") for c in table.columns
               if pd.api.types.is_float_dtype(table[c])}
    st.dataframe(table, hide_index=True, column_config=formats)
    p_label = "the slope's" if order == 1 else "the model's F-test"
    st.caption(f"p-value: {p_label}; below 0.05, the relation is unlikely to be chance alone. "
               "R²: share of the variation in Y the fit explains.")
    if st.button("➕ Add table to report", key="regression_table_report", type="tertiary"):
        report().add_table(table, f"Regression of {y} on {x}", model)
        st.toast("Added the regression table to the report.", icon="➕")


# -- Plots merged into others: the plot and the shortcut that redraws them ----------------
PLOT_PRESET_OF = {
    "density 2": ("scatter", "Density"),
    "regression": ("scatter", "Trend"),
    "correlation": ("heatmap", "Correlation"),
    "clustermap": ("heatmap", "Clustered"),
}


def apply_plot_preset(plot, name):
    """Set a plot's controls to one of its shortcuts."""
    (apply_scatter_preset if plot == "scatter" else apply_heatmap_preset)(name)


# -- heatmap: values, correlations, distances or a category, optionally clustered ---------
HEATMAP_PRESETS = {
    "Correlation": dict(heatmap_show="Correlation", heatmap_cluster_variables=False),
    "Clustered": dict(heatmap_show="Correlation", heatmap_cluster_variables=True,
                      heatmap_dendrograms=True),
    "Values": dict(heatmap_show="Values", heatmap_observation_order="Cluster",
                   heatmap_cluster_variables=True, heatmap_dendrograms=True),
}
HEATMAP_SHOW_HELP = {
    "Values": "Every observation's values of the numeric columns (observations × variables).",
    "Correlation": "How each pair of variables correlates (variables × variables).",
    "Distance": "Euclidean distances between variables or between observations.",
    "By category": "A numeric Y per category of X (rows) and observation (columns); pick X and Y above.",
}
HEATMAP_COLORSCALES = ("Auto", "Viridis", "Plasma", "Inferno", "Magma", "Cividis", "Blues", "Reds",
                       "Greens", "YlOrRd", "RdBu_r", "RdBu", "PuOr", "Spectral", "Picnic", "Portland")


def _id(mapping, label):
    """An option's identifier in ``eda.viz`` for the page's label."""
    return next((k for k, v in mapping.items() if v == label), label)


def apply_heatmap_preset(name):
    """Set heatmap's controls to a shortcut: Correlation, Clustered (was clustermap) or Values."""
    st.session_state.update(HEATMAP_PRESETS[name])


def draw_heatmap(data, x, y, numeric_cols, custom_orders, run, show):
    """The heatmap: what it shows, then how its rows and columns are ordered or clustered."""
    # Correlation first: the common question, and light on large data (variables × variables).
    st.session_state.setdefault("heatmap_show", "Correlation")
    for key, value in (("heatmap_cluster_variables", False), ("heatmap_observation_order", "Original"),
                       ("heatmap_dendrograms", True)):
        st.session_state.setdefault(key, value)
    numeric = [c for c in numeric_cols if c in data.columns]
    options, orders = {}, {}
    with st.sidebar.expander("⚙️ Plot Configuration", expanded=False):
        st.caption("Shortcuts")
        # One per row: "Correlation" does not fit a third of the sidebar.
        for name, tip in (("Correlation", "The correlation matrix (was correlation)."),
                          ("Clustered", "Correlations with similar variables together and their "
                                        "dendrograms (was clustermap)."),
                          ("Values", "Observations × variables, both clustered.")):
            st.button(name, key=f"heatmap_preset_{name}", on_click=apply_heatmap_preset, args=(name,),
                      help=tip, use_container_width=True)
        shown = st.radio("Show", list(viz.HEATMAP_SHOW_IDS.values()), key="heatmap_show",
                         help="\n\n".join(f"**{k}**: {v}" for k, v in HEATMAP_SHOW_HELP.items()))
        colorscale = st.selectbox("Colour scale", HEATMAP_COLORSCALES, index=0,
                                  help="Auto: diverging around 0 for correlations and z-scores, Viridis otherwise.")
        if shown != "By category":
            options["columns"] = st.multiselect("Numeric Columns", numeric, default=numeric,
                                                help="Non-numeric columns are ignored.")
        if shown == "Correlation":
            options["method"] = st.selectbox("Method", viz.CORRELATION_METHODS, index=0)
        if shown == "Distance":
            between = st.radio("Between", list(viz.DISTANCE_BETWEEN_IDS.values()), horizontal=True,
                               help=f"Observations: up to {viz.MAX_DISTANCE_ROWS}, sampled beyond.")
            options["between"] = _id(viz.DISTANCE_BETWEEN_IDS, between)
        if shown in ("Values", "Distance"):
            scaling = st.selectbox("Scale Each Column", list(HEATMAP_SCALINGS), index=1,
                                   help="Z-score / Min-max make columns with different units comparable.")
            options["scaling"] = _id(viz.HEATMAP_SCALING_IDS, scaling)
        if shown == "Values":
            variables_on = st.radio("Variables On", ["Y axis", "X axis"], horizontal=True)
            options["variables_on"] = "y" if variables_on == "Y axis" else "x"
        if shown in ("Correlation", "Distance"):
            auto = len(options["columns"]) <= viz.VALUES_SHOWN_UP_TO
            values = st.checkbox("Show values", value=auto, help="The number in each cell.")
            options["show_values"] = None if values == auto else values
        if shown == "By category" and x in data.columns:
            orders = custom_orders(data, [(x, None)], label_format="Custom Order for {var}", keep_empty=False)

    if shown != "By category":
        on_observations = shown == "Values" or (shown == "Distance" and options["between"] == "observations")
        on_variables = not (shown == "Distance" and options["between"] == "observations")
        with st.sidebar.expander("🌳 Clusters", expanded=False):
            if on_observations:
                order_labels = list(HEATMAP_ROW_ORDERS) if shown == "Values" else ["Original", "Cluster"]
                if st.session_state["heatmap_observation_order"] not in order_labels:
                    st.session_state["heatmap_observation_order"] = "Original"
                row_order = st.selectbox("Observation Order", order_labels, key="heatmap_observation_order",
                                         help="Cluster puts similar observations together.")
                options["row_order"] = _id(viz.HEATMAP_ROW_ORDER_IDS, row_order)
                if row_order == "Sort by column":
                    options["sort_by"] = st.selectbox("Sort Observations By", data.columns.tolist())
                    options["descending"] = st.checkbox("Descending", value=False)
            if on_variables:
                cluster_vars = st.checkbox("Sort variables into clusters", key="heatmap_cluster_variables",
                                           help="Similar variables next to each other.")
                options["cluster_columns"] = cluster_vars
                if shown in ("Values", "Correlation") and cluster_vars:
                    choices = [v for k, v in viz.VARIABLE_DISTANCE_IDS.items()
                               if shown == "Values" or k != "euclidean"]
                    if shown == "Values":
                        choices = [choices[-1], *choices[:-1]]  # Euclidean first.
                    distance = st.selectbox("Variables compared by", choices, index=0,
                                            help="1 − |r| puts strongly opposite variables together too.")
                    chosen = _id(viz.VARIABLE_DISTANCE_IDS, distance)
                    auto = "euclidean" if shown == "Values" else "correlation"
                    options["variable_distance"] = None if chosen == auto else chosen  # Short code.
            options["linkage"] = st.selectbox("Linkage", viz.LINKAGE_METHODS, index=0,
                                              help="How the distance between two clusters is measured. "
                                                   "Ward assumes Euclidean distances.")
            options["dendrograms"] = st.checkbox("Show dendrograms", key="heatmap_dendrograms",
                                                 help="The cluster tree beside each clustered axis.")

    if options.get("columns") is not None and set(options["columns"]) == set(numeric):
        options["columns"] = None  # All of them: the default, so the code stays short.
    show_id = _id(viz.HEATMAP_SHOW_IDS, shown)
    if show_id == "category" and x in (None, "None"):
        st.info("Pick a categorical X and a numeric Y above for this view.")
        return
    result = run(viz.heatmap, x=x if show_id == "category" else None,
                 y=y if show_id == "category" else None, show=show_id, **options,
                 colorscale=None if colorscale == "Auto" else colorscale, orders=orders or None, strict=False)
    if result:
        plotly_code = None
        if show_id == "correlation" and not options.get("cluster_columns"):
            plotly_code = codegen.correlation(method=options["method"],
                                              colorscale=None if colorscale == "Auto" else colorscale)
        show(result, plotly_code)


# -- scatter: points, density, fit and margins in layers ------------------------------------
SCATTER_PRESETS = {
    "Points": dict(scatter_points=True, scatter_density="None", scatter_fit=[]),
    "Density": dict(scatter_points=False, scatter_density="2D histogram", scatter_fit=[]),
    "Trend": dict(scatter_points=True, scatter_density="None", scatter_fit=["Polynomial"]),
}
SCATTER_DENSITIES = ("None", *viz.DENSITY_IDS.values())
CI_LABELS = {"No band": None, "68%": 0.68, "90%": 0.90, "95%": 0.95, "99%": 0.99}


def apply_scatter_preset(name):
    """Set scatter's layer controls to a shortcut: Points, Density (density 2) or Trend (regression)."""
    st.session_state.update(SCATTER_PRESETS[name])


def draw_scatter(data, x, y, hue, facet_col, facet_row, size, risk_it_all, numeric_cols, categorical_cols,
                 custom_orders, run, show, max_rows, strict):
    """The scatter plot with its layers; densities and fits use every row (``data`` is not sampled)."""
    faceted = bool(facet_col or facet_row)
    for key, value in SCATTER_PRESETS["Points"].items():
        st.session_state.setdefault(key, value)

    with st.sidebar.expander("⚙️ Plot Configuration", expanded=False):
        st.caption("Shortcuts")
        cols = st.columns(3)
        for col, (name, tip) in zip(cols, (("Points", "Points only."),
                                           ("Density", "A 2D histogram of every row (was density 2)."),
                                           ("Trend", "Points with a fitted line (was regression)."))):
            col.button(name, key=f"scatter_preset_{name}", on_click=apply_scatter_preset, args=(name,),
                       help=tip, use_container_width=True)
        plot_3d = st.checkbox("3D Scatter", value=False, help="Add a Z variable and rotate the plot with the mouse.")
        var_z, show_projections = None, False
        if plot_3d:
            z_options = [c for c in (data.columns.tolist() if risk_it_all else numeric_cols) if c not in (x, y)]
            if z_options:
                var_z = st.selectbox("Z Variable", z_options, index=0)
                show_projections = st.checkbox("Show Projections on Walls", value=False,
                                               help="Shadow of each point on the XY, XZ and YZ planes.")
        st.markdown("**Points**")
        points = st.checkbox("Show points", key="scatter_points")
        style_cols = ['None'] + (data.columns.tolist() if risk_it_all else categorical_cols)
        style = st.selectbox("Style (Symbol)", style_cols, index=0, disabled=not points)
        alpha = st.slider("Alpha (Opacity)", 0.0, 1.0, 0.8, 0.01, disabled=not points)
        size_max = st.slider("Max Marker Size", 5, 100, 10, 5, disabled=not points)
        enhance_size = st.selectbox("Enhance Size Differences", options=list(viz.SIZE_SCALE_IDS.values()), index=0,
                                    disabled=not points)
        fade = st.checkbox("Fade where sparse", value=False, disabled=not points or plot_3d,
                           help="Each point's opacity follows how crowded its neighbourhood is.")
        orders = custom_orders(data, [(hue or 'None', "Hue"), (facet_col or 'None', "Facet Column"),
                                      (facet_row or 'None', "Facet Row")],
                               label_format="Custom Order for {label} ({var})", keep_empty=False)

    density = st.session_state.get("scatter_density", "None")
    methods = st.session_state.get("scatter_fit", [])
    order, ci_label, lowess_frac, use_hue, counts = 1, "95%", 0.66, True, False
    marginal_x = marginal_y = "None"
    rug = False
    with st.sidebar.expander("🌫️ Density", expanded=density != "None"):
        density = st.radio("Density", SCATTER_DENSITIES, key="scatter_density", disabled=plot_3d,
                           help="Of every row: a 2D histogram (all colours together) or contours per colour.")
        if density == "2D histogram":
            counts = st.checkbox("Show counts instead of density", value=False)
    with st.sidebar.expander("📉 Fit", expanded=bool(methods)):
        methods = st.multiselect("Fit Methods", list(FIT_METHODS), key="scatter_fit", disabled=plot_3d,
                                 help="Polynomial: OLS fit with confidence band. LOWESS: locally weighted "
                                      "smoothing (no band). Fitted on every row.")
        if "Polynomial" in methods:
            order = st.selectbox("Order of Polynomial Fit", [1, 2, 3], index=0)
            ci_label = st.selectbox("Confidence Interval", list(CI_LABELS), index=3)
        if "LOWESS" in methods:
            lowess_frac = st.slider("LOWESS Fraction (smoothing span)", 0.05, 1.0, 0.66, 0.01,
                                    help="Share of points used for each local fit; larger is smoother.")
        if methods and hue:
            use_hue = st.checkbox("Use Hue for Fits?", value=True, help="Off: one fit for all rows.")
    with st.sidebar.expander("📐 Margins", expanded=False):
        if faceted or plot_3d:  # Marginal subplots cannot sit beside facet panels; a rug can go in each.
            rug = st.checkbox("Add Rug Plot?", value=False, key="scatter_rug", disabled=plot_3d,
                              help="Ticks along X and Y for each point, in every facet panel.")
        else:
            marginal_options = ["None", *MARGINAL_KINDS]
            marginal_x = st.selectbox("Marginal Plot for X", marginal_options, index=0)
            marginal_y = st.selectbox("Marginal Plot for Y", ["Same as X", *marginal_options], index=0,
                                      help="Defaults to the X choice so both axes get a marginal; pick another "
                                           "kind or None to change it.")
            if marginal_y == "Same as X":
                marginal_y = marginal_x
            if marginal_x == "None" and marginal_y == "None":
                rug = st.checkbox("Add Rug Plot?", value=False, key="scatter_rug",
                                  help="Ticks along X and Y for each point.")

    if plot_3d and var_z is None:
        st.warning("3D scatter needs a third numeric column for Z besides X and Y.")
        return
    if not (points or density != "None" or methods):
        st.warning("Nothing to draw: turn on the points, a density or a fit.")
        return
    density_id = next((k for k, v in viz.DENSITY_IDS.items() if v == density), None)
    fit = tuple(m.lower() for m in methods) or None
    result = run(viz.scatter, x=x, y=y, color=hue, facet_col=facet_col, facet_row=facet_row, size=size,
                 style=None if style == 'None' else style, z=var_z, points=points, opacity=alpha,
                 size_max=size_max, size_scale="minmax" if enhance_size == "Min-Max Normalize" else "none",
                 fade=fade, projections=show_projections, density=density_id, counts=counts,
                 fit=fit[0] if fit and len(fit) == 1 else fit, order=order, ci=CI_LABELS[ci_label],
                 lowess_frac=lowess_frac, per_color=use_hue,
                 marginal_x=None if marginal_x == "None" else marginal_x,
                 marginal_y="same" if marginal_y == marginal_x else (None if marginal_y == "None" else marginal_y),
                 rug=rug, orders=orders or None,
                 max_rows=max_rows, strict=strict)
    if result is None:
        return
    shown = result.values.get("px_kwargs")
    if shown is not None:
        shown = dict(shown)
        note = "# EDALens rescales the sizes to 10-50 (Min-Max Normalize)." \
            if isinstance(shown.get("size"), str) and enhance_size == "Min-Max Normalize" else None
        show(result, codegen.simple("scatter_3d" if var_z else "scatter",
                                    prep=codegen.size_block(data, shown.get("size")), note=note, **shown))
    else:
        show(result)
    if "summary" in result.tables:
        regression_table(result.table("summary"), x, y, order)
