"""Step 1: open one app page, change one option at a time, and save every Python code
block the page shows with the chart or tables on screen.

Usage: python repro_collect.py PAGE SECTION DATA_CSV OUT_DIR [clean]
With "clean", the data goes through the app's cleaning steps first (STEPS).
"""
import functools, hashlib, json, os, re, shutil, sys

import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest

from edalens.utils.data_processing import apply_operations, set_working_df

import edalens as eda
import edalens.views.time_series  # noqa: F401  (loaded before the platform is changed below)

page, section, csv, out = sys.argv[1:5]
cleaned = "clean" in sys.argv[5:]
os.makedirs(out, exist_ok=True)
name = os.path.basename(csv)
raw = eda.clean(csv)  # The file as the Load data page reads it.
STEPS = {  # Types, labels, order, bins, rows and dates: what a CSV file does not keep.
    "penguins.csv": [
        {"type": "cast_types", "numeric_cols": ["bill_len", "bill_dep", "flipper_len", "body_mass"], "categorical_cols": ["species", "island", "sex", "year"]},
        {"type": "recode_values", "column": "island", "mapping": {"Biscoe": "None", "Dream": "NA"}},
        {"type": "category_order", "column": "species", "order": ["Gentoo", "Adelie", "Chinstrap"]},
        {"type": "bin_numeric", "column": "flipper_len", "bins": 3, "method": "quantile", "name": "flipper_bin"},
        {"type": "filter_rows", "column": "year", "values": ["2007", "2009"]},
    ]}
DATES = {"type": "to_datetime", "column": "date", "dayfirst": False}
PAIRS = {"type": "cast_types", "numeric_cols": ["extra"], "categorical_cols": ["group", "ID"]}
steps = STEPS[name] if cleaned else [DATES] if section.endswith("weekdays") else [PAIRS] if section.endswith("paired") else []
df = apply_operations(raw, steps)
shutil.copy(csv, out)  # The user's file, which the EDALens code reads.
df.to_csv(f"{out}/processed_dataset.csv", index=False)  # "Download Processed Data as CSV", which the Plotly code reads.
shown = {"fig": None, "tables": [], "codes": []}

# Record what the page passes to Streamlit, in order: a chart, then its code.
def record(name, before):
    real = getattr(st, name)
    @functools.wraps(real)
    def wrapper(*args, **kwargs):
        before(*args, **kwargs)
        return real(*args, **kwargs)
    setattr(st, name, wrapper)

record("plotly_chart", lambda fig, *a, **k: shown.update(fig=fig))
record("dataframe", lambda data=None, *a, **k: shown["tables"].append(getattr(data, "data", data)))
record("code", lambda body, *a, **k: shown["codes"].append((body, shown["fig"])))

# Tables the page offers to "Add table to report" next to their code (PCA loadings are only there).
import edalens.views.statistics as statistics_view
real_table_to_report = statistics_view._table_to_report
def table_to_report(frame, *args, **kwargs):
    shown["tables"].append(frame)
    return real_table_to_report(frame, *args, **kwargs)
statistics_view._table_to_report = table_to_report

def statistics_page():
    from edalens.views.statistics import statistics
    statistics()
def time_series_page():
    from edalens.views.time_series import time_series_analysis
    time_series_analysis()
def visualization_page():
    from edalens.views.visualization import visualization
    visualization()

VIZ = {  # A mapping each plot accepts (penguins).
    "bars": dict(x="species", y="body_mass", color="sex"), "boxes": dict(x="species", y="body_mass", color="sex"),
    "lineplot": dict(x="year", y="body_mass", color="species"), "histogram": dict(x="body_mass", y="None", color="species"),
    "density 1": dict(x="body_mass", y="None", color="species"), "density 2": dict(x="bill_len", y="bill_dep", color="species"),
    "scatter": dict(x="bill_len", y="bill_dep", color="species"), "catplot": dict(x="species", y="body_mass", color="sex"),
    "missingno": {}, "correlation": {}, "clustermap": {}, "pairplot": dict(color="species"),
    "regression": dict(x="flipper_len", y="body_mass", color="species"), "heatmap": dict(x="species", y="body_mass"),
    "ridges": dict(x="body_mass", y="species"), "candlestick": dict(x="year", y="body_mass"), "waterfall": dict(x="year", y="body_mass"),
}

PRESETS = {  # The two paired comparisons of "Compare groups", with the columns they need.
    "Compare groups: paired": dict(stats_compare_kind="Paired measurements", stats_paired_values=["extra"], stats_paired_group="group", stats_paired_pair="ID"),
    "Compare groups: weekdays": dict(stats_compare_kind="Weekdays and weekends", stats_paired_values=["temp", "wind"]),
}

def new_app():
    pages = {"statistics": statistics_page, "timeseries": time_series_page, "visualization": visualization_page}
    app = AppTest.from_function(pages[page], default_timeout=300)
    state = dict(raw_df=raw, data_loaded=True, last_uploaded_file=name, **PRESETS.get(section, {}))
    set_working_df(state, df, [dict(s) for s in steps])
    if page == "visualization":
        none = dict(x=None, y=None, color="None", facet_col="None", facet_row="None", size="None")
        state["viz_state"] = {"plot_type": section, **none, **VIZ[section]}
        state["_plot_type_selector"] = section
    for key, value in state.items():
        app.session_state[key] = value
    run(app)
    if page == "statistics" and app.radio[0].value != section.split(":")[0]:
        app.radio[0].set_value(section.split(":")[0]); run(app)
    if page == "timeseries" and app.sidebar.radio[0].value != section:
        app.sidebar.radio[0].set_value(section); run(app)
    return app

def run(app):
    shown.update(fig=None, tables=[], codes=[])
    app.run()

cases, failures, tried = {}, [], 0
def save(option):
    for number, (code, fig) in enumerate(shown["codes"]):
        kind = "edalens" if "import edalens" in code else "plotly" if "plotly.express" in code else None
        if kind is None:
            continue
        key = hashlib.sha1(code.encode()).hexdigest()[:12]
        if key in cases:
            continue
        table = bool(re.search(r"^table = ", code, re.M))
        cases[key] = dict(id=key, page=page, section=section, option=option, kind=kind, output="table" if table else "figure")
        open(f"{out}/{key}.py", "w").write(code)
        if table:
            pd.to_pickle([t for t in shown["tables"] if isinstance(t, pd.DataFrame)], f"{out}/{key}.expected.pkl")
        else:
            open(f"{out}/{key}.expected.json", "w").write(fig.to_json())

SKIP = {"Section", "Analysis Section", "Select Analysis", "Chart image format", "Camera image", "Select data source"}
KINDS = ("selectbox", "radio", "checkbox", "slider", "number_input", "select_slider")

def values(widget, kind):
    if kind in ("selectbox", "radio", "select_slider"):
        return list(widget.options)[:12]
    if kind == "checkbox":
        return [not widget.value]
    if isinstance(widget.value, (tuple, list)) or widget.value is None:
        return []
    low, high = widget.min, widget.max
    step = getattr(widget, "step", None) or 1
    near = widget.value + step
    options = [near if high is None or near <= high else widget.value - step]
    if kind == "slider":
        options += [low, high]
    return [v for v in dict.fromkeys(options) if v != widget.value]

if page == "timeseries":
    sys.platform = "emscripten"  # The page then has a radio menu that AppTest can drive.
app = new_app()
if app.exception:
    failures.append(dict(option="default", error=app.exception[0].message))
save("default")
plan = []
for kind in KINDS:
    for index, widget in enumerate(app.get(kind)):
        if widget.label in SKIP or widget.disabled or (widget.key or "").startswith("_plot_type"):
            continue
        if page != "visualization" and index == 0 and kind == "radio" and widget.label == "Section":
            continue
        plan += [(kind, index, widget.label, v) for v in values(widget, kind)]
for kind, index, label, value in plan:
    option = f"{label} = {value}"
    try:
        app = new_app()
        widget = app.get(kind)[index]
        if widget.label != label:
            failures.append(dict(option=option, error="control moved")); continue
        if kind in ("selectbox", "radio") and str(value) == str(widget.value):
            continue
        if kind in ("selectbox", "radio", "select_slider"):
            widget.select_index(list(widget.options).index(value)) if hasattr(widget, "select_index") else widget.set_value(value)
        else:
            widget.set_value(value)
        tried += 1
        run(app)
        if app.exception:
            failures.append(dict(option=option, error=app.exception[0].message)); continue
        save(option)
    except Exception as exc:
        failures.append(dict(option=option, error=f"{type(exc).__name__}: {exc}"[:300]))
json.dump(dict(page=page, section=section, cleaned=cleaned, options_tried=tried, cases=list(cases.values()), failures=failures),
          open(f"{out}/cases.json", "w"), indent=1)
print(f"{page}/{section}: {tried} options, {len(cases)} code blocks, {len(failures)} problems")
