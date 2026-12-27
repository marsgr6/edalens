"""Reach the analyses of figure 6 with the app's own pages and controls, and compare them with the notebook.

    python app_routes.py [hours|weekends|anomalies ...]    # no name: all three -> results/app_routes/<name>.csv
"""
import inspect
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

import edalens
import edalens.views.home, edalens.views.statistics, edalens.views.time_series, edalens.views.visualization  # noqa: E401,F401
from edalens.utils import ui
from edalens.views import home

# The app's menu and its table editor are components that a script cannot use: take their versions for browser mode.
ui.in_browser = lambda: inspect.stack()[1].filename.endswith("ui.py") and inspect.stack()[1].function != "_chart_actions"
home.in_browser = lambda: True

HERE = Path(__file__).resolve().parent
MAIN, END = "BELISARIO_pm25", "2016-07-31"
RAW = pd.read_csv(HERE / "quito_pm25_wide.csv")
STATIONS = [c for c in RAW.columns if c.endswith("_pm25") and not c.startswith("GUAMANI")]
drawn = []


def find(app, kind, label):
    return next(w for w in app.get(kind) if w.label.startswith(label))


def run(app):
    app.run()
    assert not app.exception, app.exception
    return app


def click(app, label):
    find(app, "button", label).click()
    return run(app)


def pick(app, kind, label, value):
    find(app, kind, label).set_value(value)
    return run(app)


def go(app, page):
    app.sidebar.radio[0].set_value(page)
    return run(app)


def start(data=RAW):
    app = AppTest.from_file(str(Path(edalens.__file__).parent / "app.py"), default_timeout=150)
    kinds = data.select_dtypes("number").columns.tolist()
    for key, value in dict(raw_df=data, filtered_df=data, operations=[], data_loaded=True, data_version=1, current_numeric_cols=kinds,
                           current_categorical_cols=[c for c in data if c not in kinds]).items():
        app.session_state[key] = value
    return run(app)


def hours():
    """Load data: date features, bins of the day of the week, labels. Visualization: a line plot."""
    until = pd.to_datetime(RAW.Date_time, dayfirst=True) <= f"{END} 23:59:59"  # The notebook stops there too.
    app = start(RAW[until].reset_index(drop=True))
    go(app, "Load data")
    pick(app, "selectbox", "Select Date Column to Extract", "Date_time")
    click(app, "Parse Date and Create Features")
    pick(app, "radio", "Tool", home.BINS)
    pick(app, "selectbox", "Column", "DayOfWeek")
    pick(app, "number_input", "Bins", 3)  # Monday to Wednesday, Thursday and Friday, Saturday and Sunday.
    click(app, "Create bins")
    data = app.session_state["filtered_df"]
    labels = data.groupby("DayOfWeek_bin", observed=True).DayOfWeek.agg(["min", "max"])
    assert labels.to_numpy().tolist() == [[0, 2], [3, 4], [5, 6]], labels
    pick(app, "radio", "Tool", home.RECODE)
    pick(app, "selectbox", "Column", "DayOfWeek_bin")
    for chosen, name in (([str(v) for v in labels.index[:2]], "Weekday"), ([str(labels.index[2])], "Weekend")):
        pick(app, "multiselect", "Values to change", chosen)
        pick(app, "text_input", "New value", name)
        click(app, "Apply recoding")
    go(app, "Visualization")
    app.selectbox(key="_plot_type_selector").set_value("lineplot"); run(app)
    pick(app, "selectbox", "X", "Hour"); pick(app, "selectbox", "Y", MAIN); pick(app, "selectbox", "Color", "DayOfWeek_bin")
    fig = drawn[-1]
    rows = [dict(day=t.name, hour=int(x), mean=float(y)) for t in fig.data if t.name in ("Weekday", "Weekend") and t.mode and "lines" in t.mode
            for x, y in zip(t.x, t.y)]
    table = pd.DataFrame(rows).pivot(index="hour", columns="day", values="mean")
    np.testing.assert_array_equal(table.round(1), pd.read_csv(HERE / "results/hour_by_day_type.csv", index_col=0)[table.columns])
    return table


def weekends():
    """Load data: parse the dates, filter them. Statistics: Compare groups, Weekdays and weekends."""
    app = start(); go(app, "Load data")
    pick(app, "radio", "Tool", home.DATES); pick(app, "selectbox", "Column", "Date_time"); click(app, "Parse dates")
    pick(app, "radio", "Tool", home.FILTER); pick(app, "selectbox", "Column", "Date_time")
    box = find(app, "date_input", "Keep dates"); box.set_value((box.value[0], pd.Timestamp(END).date())); run(app)
    click(app, "Apply filter")
    go(app, "Statistics")
    pick(app, "radio", "Section", "Compare groups"); pick(app, "radio", "Compare", "Weekdays and weekends")
    pick(app, "multiselect", "Numeric columns", STATIONS); pick(app, "number_input", "Values needed per day", 18)
    table = next(d.value for d in app.dataframe if "Difference" in d.value).set_index("Variable")[["Pairs", "Difference", "Lower", "Upper"]]
    known = pd.read_csv(HERE / "results/weekly_difference.csv").query("zeros == 'kept'").set_index("station")
    np.testing.assert_array_equal(table.astype(float).round(2), known.loc[table.index, ["weeks", "difference", "low", "high"]])
    return table


def anomalies():
    """Time Series: Anomaly Detection, daily means, 1% of the days. The page has no rule on the hours in a day."""
    until = pd.to_datetime(RAW.Date_time, dayfirst=True) <= f"{END} 23:59:59"
    app = start(RAW[until].reset_index(drop=True)); go(app, "Time Series")
    rows, known = [], pd.read_csv(HERE.parent / "results/new_year_days.csv")
    go_section = next(r for r in app.sidebar.radio if "Anomaly Detection" in r.options)
    go_section.set_value("Anomaly Detection"); run(app)
    for station in STATIONS:
        app.sidebar.selectbox(key="ts_variable").set_value(station); run(app)
        pick(app, "selectbox", "Select summarization", "Daily"); pick(app, "slider", "Contamination", 0.01)
        days = pd.DatetimeIndex(next(d.value for d in app.dataframe if isinstance(d.value.index, pd.DatetimeIndex)).index)
        found = sorted(days[(days.month == 1) & (days.day == 1)].year)
        code = sorted(known.query("station == @station and flagged").year)
        rows.append(dict(station=station, days_flagged=len(days), new_years=" ".join(map(str, found)), as_figure=found == code))
    return pd.DataFrame(rows).set_index("station")


show = ui.st.plotly_chart
def keep(fig, *a, **k):
    drawn.append(fig); return show(fig, *a, **k)
ui.st.plotly_chart = keep

if __name__ == "__main__":
    out = HERE / "results/app_routes"; out.mkdir(exist_ok=True)
    for route in (hours, weekends, anomalies):
        if not sys.argv[1:] or route.__name__ in sys.argv[1:]:
            table = route(); table.round(4).to_csv(out / f"{route.__name__}.csv")
            print(route.__name__, "edalens", edalens.__version__); print(table.head(12).to_string(), flush=True)
