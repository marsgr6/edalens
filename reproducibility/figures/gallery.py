"""Miniatures of the charts that EDALens draws, from the cases of the capsule notebook.

Each miniature is the chart of one case of ``capsule/examples.ipynb``, made by the notebook's own code. The
nine in EXTRA have their own call here: four use weekly or monthly means, given that more points are too dense at this size.
Only the look is changed for the small size: no titles, axis labels, numbers, legends or color
bars, and the cells of the calendar are not square.
Run: python gallery.py [file.pdf]
"""

import io
import sys
from pathlib import Path

import matplotlib
import nbformat
import plotly.basedatatypes
import plotly.graph_objects as go

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE.parent / "capsule" / "examples.ipynb"
COLUMNS, WIDTH, HEIGHT = 6, 420, 300  # Miniatures per row, and the size of each in pixels.

# (case in the notebook, which of its charts, name under the miniature)
CHARTS = [
    ("collisions", 0, "Missing values"),
    ("intervals", 0, "Bars, 95% intervals"),
    ("boxes", 0, "Box plot"),
    ("violins", 0, "Violins"),
    ("swarm", 0, "Swarm"),
    ("histogram", 0, "Histogram"),
    ("density", 0, "Density"),
    ("temperature", 0, "Ridges, temperature"),
    ("density_2d", 0, "Scatter, 2D density"),
    ("regression", 0, "Scatter, fitted lines"),
    ("margins", 0, "Scatter, margins"),
    ("pairs", 0, "Pair plot"),
    ("widths", 0, "Lines"),
    ("clusters", 0, "Correlations"),
    ("penguins_z", 0, "Clustered heatmap"),
    ("candles", 0, "Candlesticks"),
    ("waterfall", 0, "Waterfall"),
    ("groups", 1, "Pairwise intervals"),
    ("pca", 1, "PCA biplot"),
    ("fit", 0, "Fitted distributions"),
    ("stations", 0, "Time series"),
    ("hours", 0, "Hourly profile"),
    ("calendar", 0, "Calendar heatmap"),
    ("yearmonth", 0, "Month and year"),
    ("seasons", 0, "Decomposition"),
    ("seasons", 1, "ACF and PACF"),
    ("monthly_anomalies", 0, "Anomalies"),
    ("monthly_trend", 0, "Trends"),
    ("weekly_changes", 0, "Changepoints"),
    ("monthly_forecast", 0, "Forecast"),
]

# Traffic collisions in New York, the bills of a restaurant, hourly temperature at Belisario, the penguins of Figures 2a and 4d, weekly and monthly means of PM2.5 at
# Belisario.
COLLISIONS = "https://raw.githubusercontent.com/marsgr6/r-scripts/1a203db981bc508a918b1f01aff297cfdf30bb85/data/viz_data/NY_collision.csv"
EXTRA = {
    "collisions": """eda.viz.missing(eda.clean(COLLISIONS)).figure().show()""",
    "intervals": """eda.viz.bars(tips, x="day", y="total_bill", color="sex", agg="mean", error="ci95").figure().show()""",
    "temperature": """eda.viz.ridges(eda.clean(WEATHER), x="tmp_val", y="hour", style="overlap", peak=4).figure().show()""",
    "density_2d": """eda.viz.scatter(penguins, x="bill_length_mm", y="bill_depth_mm", color="species", density="filled").figure().show()""",
    "penguins_z": """eda.viz.heatmap(penguins, show="values", row_order="cluster", cluster_columns=True, strict=False).figure().show()""",
    "monthly_anomalies": """eda.ts.anomalies(pm25(freq="monthly"), contamination=0.05).figure().show()""",
    "monthly_trend": """eda.ts.trend(pm25(freq="monthly"), trends=("linear", "lowess")).figure().show()""",
    "weekly_changes": """eda.ts.changepoints(pm25(freq="weekly"), flexibility=0.5, yearly=True).figure().show()""",
    "monthly_forecast": """eda.ts.forecast(pm25(freq="monthly"), method="ets", horizon=12).figure().show()""",
}


def draw_cases() -> dict:
    """Runs the notebook's code for the chosen cases, then the calls in EXTRA, and collects the charts."""
    shown = []
    plotly.basedatatypes.BaseFigure.show = lambda self, *args, **options: shown.append(go.Figure(self))
    wanted, charts, names = {case for case, _, _ in CHARTS}, {}, {}
    weather = str(HERE.parent / "capsule" / "belisario_ridges.csv")
    for cell in nbformat.read(NOTEBOOK, 4).cells:
        case = cell.metadata.get("case")
        if cell.cell_type != "code" or not (case in wanted or ' = eda.clean("http' in cell.source or not names):
            continue
        shown.clear()
        exec(cell.source, names)
        charts[case] = list(shown)
    names.update(WEATHER=weather, COLLISIONS=COLLISIONS)
    for case, code in EXTRA.items():
        shown.clear()
        exec(code, names)
        charts[case] = list(shown)
    return charts


def miniature(fig: go.Figure):
    fig.update_layout(
        width=WIDTH, height=HEIGHT, margin=dict(l=4, r=4, t=4, b=4), showlegend=False, title=None,
        paper_bgcolor="white", plot_bgcolor="white",
    )
    fig.layout.annotations = [note.update(text="") for note in fig.layout.annotations if note.showarrow]
    blank = dict(showticklabels=False, title=None, ticks="")
    fig.update_xaxes(**blank)
    fig.update_yaxes(**blank, scaleanchor=None)  # The calendar has square cells: let it fill the space.
    fig.for_each_xaxis(lambda axis: axis.update(rangeslider_visible=False) if axis.rangeslider.visible else None)
    fig.update_layout({axis: dict(showscale=False) for axis in fig.layout if axis.startswith("coloraxis")})
    for trace in fig.data:
        if "showscale" in trace:
            trace.showscale = False
        if trace.type == "heatmap":  # The white lines between cells would hide the cells.
            trace.update(xgap=0, ygap=0)
        if trace.type in ("heatmap", "bar", "waterfall"):  # No numbers on the cells and bars.
            trace.update(text=None, texttemplate=None)
    return plt.imread(io.BytesIO(fig.to_image(format="png", scale=2)))


charts = draw_cases()
rows = -(-len(CHARTS) // COLUMNS)
plt.rcParams.update({"font.family": "sans-serif", "font.size": 6.5, "pdf.fonttype": 42})
sheet, axes = plt.subplots(rows, COLUMNS, figsize=(7.2, rows * 1.05))
for place, (case, which, name) in zip(axes.flat, CHARTS):
    place.imshow(miniature(charts[case][which]), interpolation="none")
    place.set_xlabel(name, labelpad=2)
    place.set(xticks=[], yticks=[])
    for side in place.spines.values():
        side.set(color="0.8", linewidth=0.5)
sheet.subplots_adjust(left=0.002, right=0.998, top=0.998, bottom=0.03, wspace=0.05, hspace=0.2)
out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "gallery.pdf"
sheet.savefig(out, dpi=600)
print(len(CHARTS), "miniatures in", out)
