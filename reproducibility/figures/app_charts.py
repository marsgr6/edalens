"""The charts of figures 4 and 5, made in the app: its pages and controls, then its "Prepare PDF" button.

    python figures/app_charts.py [chart ...]    # no name: all of them -> figures/app_charts/<chart>.pdf
"""
import inspect, os, sys
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

import edalens
import edalens.views.report, edalens.views.statistics, edalens.views.time_series, edalens.views.visualization  # noqa: E401,F401
from edalens.utils import ui
from edalens.utils.modules import MODULE_ENV

HERE = Path(__file__).resolve().parent
QUITO = HERE.parent / "case_study/quito_pm25_wide.csv"
PENGUINS = "https://raw.githubusercontent.com/marsgr6/r-scripts/1a203db981bc508a918b1f01aff297cfdf30bb85/data/viz_data/Penguins.csv"
END = "2016-08-01"
TEXT_SIZE = "talk"  # "PDF text and line size" in the app.

# The app's menu is a component that a script cannot click: use its radio version (browser mode).
ui.in_browser = lambda: inspect.stack()[1].filename.endswith("ui.py") and inspect.stack()[1].function != "_chart_actions"
made, real = [], ui.figure_pdf
HEIGHT = {"density": 500, "violins": 500, "hours": 350}  # The others are 380.
WIDTH = {"hours": 1000}  # The others are drawn side by side: half the width of the page.
BUTTON = {"pairwise": 1}  # The second chart of its page; the others are the first one.
ON_TOP = dict(orientation="h", x=0, xanchor="left", y=0.99, yanchor="top", yref="container", title_text="")


def page_size(fig, context):
    """The app's own PDF, for the paper's width: smaller, and without the title, which the caption gives."""
    import plotly.graph_objects as go
    fig = go.Figure(fig).update_layout(width=WIDTH.get(current, 540), height=HEIGHT.get(current, 380), title=None,
                                       margin=dict(l=75, r=10, t=10, b=45))
    fig.update_yaxes(title_standoff=8); fig.update_xaxes(title_standoff=8)
    if current in ("density", "violins", "bills", "trend", "forecast"):  # The legend in one row above the chart.
        fig.update_layout(legend=ON_TOP, margin_t=40)
    if current == "bills":  # Only the species: the fitted lines and their bands have the same colors.
        species = ("Adelie", "Chinstrap", "Gentoo")
        fig.for_each_trace(lambda t: t.update(showlegend=t.name in species and t.mode == "markers"))
    if current == "heatmap":  # The numbers of 333 animals cannot be read here; nor is the axis name "Variable" needed.
        fig.for_each_xaxis(lambda a: a.update(showticklabels=False, ticks="", title_text=""))
        fig.for_each_yaxis(lambda a: a.update(title_text=""))
        fig.update_layout(margin=dict(l=5, r=190, t=5, b=5))
        fig.for_each_trace(lambda t: t.update(colorbar=dict(x=1.5, thickness=14)), selector=dict(type="heatmap"))
    if current == "masses":
        fig.update_layout(showlegend=False)
    if current == "pairwise":
        fig.update_layout(margin_l=170, showlegend=False)
    if current == "hours":
        fig.update_layout(margin=dict(b=75, r=10))
        fig.update_layout({axis: dict(colorbar_title_text="µg/m³") for axis in fig.layout if axis.startswith("coloraxis")})
        fig.for_each_trace(lambda t: t.update(colorbar_title_text="µg/m³"), selector=dict(type="heatmap"))
    if current in ("trend", "forecast"):
        fig.update_xaxes(title_text=""); fig.update_yaxes(title_text="PM2.5 (µg/m³)"); fig.update_layout(margin_b=30, legend_font_size=13)
    if current == "forecast":
        fig.update_layout(margin_t=65)
        fig.for_each_trace(lambda t: t.update(name="Anomaly") if t.name.startswith("Anomaly") else None)
    if current == "trend":
        fig.for_each_trace(lambda t: t.update(legendgroup=None, name=t.name.replace("BELISARIO_pm25 ", "").replace(" trend", "").replace(
            "linear", "Linear") if " " in t.name else "Monthly mean"))
        # The app draws the three lines in the color of the variable: here each one gets its own.
        looks = {"Monthly mean": ("#8fa9c4", 2), "Linear": ("#d55e00", 4), "LOWESS": ("#5b2a86", 4)}
        assert {t.name for t in fig.data} == set(looks), [t.name for t in fig.data]
        fig.for_each_trace(lambda t: t.update(line=dict(color=looks[t.name][0], width=looks[t.name][1]), opacity=1))
    made.append(real(fig, context)); return made[-1]


ui.figure_pdf, current = page_size, None


def penguins():
    return pd.read_csv(PENGUINS).dropna().reset_index(drop=True)


def control(app, kind, label):
    return next(w for w in getattr(app, kind) if w.label.startswith(label))


def run(app):
    app.run()
    assert not app.exception, app.exception
    return app


def start(module, state):
    os.environ[MODULE_ENV] = module
    app = AppTest.from_file(str(Path(edalens.__file__).parent / "app.py"), default_timeout=150)
    for key, value in {**state, ui.PDF_CONTEXT_KEY: TEXT_SIZE}.items():
        app.session_state[key] = value
    return run(app)


def quito():
    """The file after two cleaning steps of the app: the dates parsed, and the rows until the last complete month."""
    data = pd.read_csv(QUITO); data["Date_time"] = pd.to_datetime(data["Date_time"], dayfirst=True)
    return data[data["Date_time"] < END].reset_index(drop=True)


def series(page, variable=None, several=None, freq="Monthly"):
    app = start("timeseries", {"df": quito()})
    app.sidebar.radio[0].set_value(page); run(app)
    if several:
        control(app.sidebar, "checkbox", "🔢").check(); run(app)
        app.sidebar.multiselect(key="multi_var_select").set_value(several); run(app)
    else:
        app.sidebar.selectbox(key="ts_variable").set_value(variable)
    if freq:
        control(app, "selectbox", "Select summarization").set_value(freq)
    return run(app)


def plot(kind, **mapping):
    data = penguins(); numeric = list(data.select_dtypes("number"))
    app = start("visualization", dict(filtered_df=data, operations=[], current_numeric_cols=numeric,
                                      current_categorical_cols=[c for c in data if c not in numeric]))
    app.sidebar.radio[0].set_value("Visualization"); run(app)
    app.selectbox(key="_plot_type_selector").set_value(kind); run(app)
    for label, value in mapping.items():
        control(app, "selectbox", label).set_value(value); run(app)
    return app


def density():
    app = plot("scatter", X="bill_length_mm", Y="bill_depth_mm", Color="species")
    app.radio(key="scatter_density").set_value("Filled contours")
    return run(app)


def violins():
    app = plot("boxes", X="sex", Y="bill_length_mm", Color="species")
    control(app, "selectbox", "Plot Type").set_value("violin"); control(app, "checkbox", "Overlay Swarm").check()
    return run(app)


def heatmap():
    app = plot("heatmap")
    next(b for b in app.button if b.key == "heatmap_preset_Values").click()
    return run(app)


def bills():
    app = plot("scatter", X="bill_length_mm", Y="bill_depth_mm", Color="species")
    control(app, "multiselect", "Fit Methods").set_value(["Polynomial"])
    return run(app)


def compare():
    data = penguins(); numeric = list(data.select_dtypes("number"))
    app = start("statistics", dict(filtered_df=data, raw_df=data, operations=[], current_numeric_cols=numeric,
                                   current_categorical_cols=[c for c in data if c not in numeric]))
    app.sidebar.radio[0].set_value("Statistics"); run(app)
    app.radio(key="stats_section").set_value("Compare groups"); run(app)
    control(app, "selectbox", "Numeric column").set_value("body_mass_g")
    return run(app)


def masses():
    return compare()


def pairwise():
    return compare()


def hours():
    app = series("Heatmap Profiles", variable="BELISARIO_pm25", freq=None)
    app.selectbox(key="heatmap_profile_type").set_value("Hourly")
    return run(app)


def trend():
    app = series("Trend Analysis", "BELISARIO_pm25")
    app.multiselect(key="trend_kinds").set_value(["Linear", "LOWESS"])
    return run(app)


def forecast():
    app = series("Forecasting", "BELISARIO_pm25")
    model = control(app, "selectbox", "Model"); model.set_value(next(o for o in model.options if "ETS" in o)); run(app)
    control(app, "slider", "Forecast horizon").set_value(12)
    return run(app)


CHARTS = [density, violins, bills, masses, pairwise, heatmap, hours, trend, forecast]
if __name__ == "__main__":
    (HERE / "app_charts").mkdir(exist_ok=True)
    for chart in CHARTS:
        if sys.argv[1:] and chart.__name__ not in sys.argv[1:]:
            continue
        current = chart.__name__; app = chart(); made.clear()
        [b for b in app.button if b.label == "📄 Prepare PDF"][BUTTON.get(current, 0)].click(); run(app)
        (HERE / "app_charts" / f"{chart.__name__}.pdf").write_bytes(made[0])
        print(chart.__name__, "edalens", edalens.__version__, flush=True)
