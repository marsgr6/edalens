"""A chart does not depend on what the user's columns are called."""

import functools
import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pytest
from scipy.stats import studentized_range

import edalens as eda
from edalens.utils import codegen

# Names that Plotly Express or EDALens use for something of their own.
NAMES = [
    "size",
    "value",
    "error",
    "mean",
    "std",
    "count",
    "lower",
    "upper",
    "variable",
    "index",
    "color",
    "x",
    "y",
    "_weight",
    "_place",
    "size_for_plot",
    "step",
    "profile",
    "ds",
]
V = eda.viz


def frame() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 60
    return pd.DataFrame(
        {
            "num1": rng.normal(size=n),
            "num2": rng.normal(size=n) + 3,
            "num3": rng.integers(1, 5, n),
            "cat1": rng.choice(list("PQR"), n),
            "cat2": rng.choice(["u", "v"], n),
        }
    )


CHARTS = {
    "scatter": lambda d, a, b, c, g, h: V.scatter(d, x=a, y=b, color=g, facet_col=h),
    "scatter-sized": lambda d, a, b, c, g, h: V.scatter(
        d, x=a, y=b, color=g, size=c, size_scale="minmax"
    ),
    "scatter-3d": lambda d, a, b, c, g, h: V.scatter(d, x=a, y=b, z=c, color=g),
    "scatter-fit": lambda d, a, b, c, g, h: V.scatter(
        d, x=a, y=b, color=g, fit="polynomial"
    ),
    "boxes": lambda d, a, b, c, g, h: V.boxes(d, x=g, y=a, color=h),
    "violins": lambda d, a, b, c, g, h: V.boxes(d, x=g, y=a, color=h, kind="violin"),
    "bars-count": lambda d, a, b, c, g, h: V.bars(d, x=g, color=h),
    "bars-mean": lambda d, a, b, c, g, h: V.bars(
        d, x=g, y=a, color=h, agg="mean", error="sd"
    ),
    "bars-percent": lambda d, a, b, c, g, h: V.bars(d, x=g, color=h, scale="total"),
    "bars-heatmap": lambda d, a, b, c, g, h: V.bars(
        d, x=g, y=a, color=h, kind="heatmap"
    ),
    "line": lambda d, a, b, c, g, h: V.lineplot(
        d, x=c, y=a, color=g, style=h, interval="sd"
    ),
    "line-raw": lambda d, a, b, c, g, h: V.lineplot(d, x=c, y=a, color=g, agg="raw"),
    "histogram": lambda d, a, b, c, g, h: V.histogram(d, x=a, color=g, facet_col=h),
    "histogram-step": lambda d, a, b, c, g, h: V.histogram(
        d, x=a, color=g, facet_col=h, element="step"
    ),
    "histogram-common": lambda d, a, b, c, g, h: V.histogram(
        d, x=a, color=g, stat="percent", common_norm=True
    ),
    "density": lambda d, a, b, c, g, h: V.density(d, x=a, color=g, facet_col=h),
    "ridges": lambda d, a, b, c, g, h: V.ridges(d, x=a, y=g),
    "strip": lambda d, a, b, c, g, h: V.catplot(d, x=g, y=a, color=h),
    "swarm": lambda d, a, b, c, g, h: V.catplot(d, x=g, y=a, color=h, kind="swarm"),
    "pairplot": lambda d, a, b, c, g, h: V.pairplot(d, color=g, columns=[a, b]),
    "waterfall": lambda d, a, b, c, g, h: V.waterfall(d, x=g, y=a),
    "compare": lambda d, a, b, c, g, h: eda.stats.compare(d, a, g),
}


def drawn(result, name: str) -> list:
    """What each trace shows, with the tested column's name taken out."""
    out = []
    for fig in result.figures.values():
        for trace in json.loads(fig.to_json())["data"]:
            shown = {
                k: trace.get(k)
                for k in ("type", "x", "y", "z", "text", "name", "error_y")
            }
            shown["size"] = (trace.get("marker") or {}).get("size")
            out.append(json.dumps(shown).replace(json.dumps(name)[1:-1], "@"))
    return out


@pytest.mark.parametrize("chart", CHARTS)
def test_charts_do_not_depend_on_column_names(chart, monkeypatch):
    # The values never change here, so SciPy's slow distribution is asked once for each.
    for name in ("ppf", "sf"):
        slow = getattr(studentized_range, name)
        monkeypatch.setattr(studentized_range, name, functools.lru_cache(None)(slow))
    data = frame()
    problems = []
    for role in data:

        def result(name):
            return CHARTS[chart](
                data.rename(columns={role: name}),
                *[name if c == role else c for c in data],
            )

        expected = drawn(result("Plain name"), "Plain name")
        for name in NAMES:
            try:
                got = drawn(result(name), name)
            except Exception as exc:  # noqa: BLE001 - every failure is listed.
                problems.append(f"{role}={name}: {type(exc).__name__}: {str(exc)[:60]}")
                continue
            if len(name) > 1 and got != [t.replace(name, "@") for t in expected]:
                problems.append(f"{role}={name}: a different chart")
    assert not problems, "\n".join(problems)


def test_melted_data_can_be_drawn():
    melted = px.data.iris().melt(
        id_vars="species"
    )  # Columns: species, variable, value.
    fig = V.bars(melted, x="variable", y="value", color="species", agg="mean").figure()
    assert len(fig.data) == 3
    assert V.lineplot(melted, x="species", y="value", color="variable").figure().data


@pytest.mark.parametrize("name", ["value", "error", "spread", "n"])
def test_plotly_code_does_not_depend_on_column_names(name, tmp_path, monkeypatch):
    data = frame()
    shown = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(go.Figure, "show", lambda self, *a, **k: shown.append(self))

    def run(group):
        data.rename(columns={"cat1": group}).to_csv(
            "processed_dataset.csv", index=False
        )
        for code in (
            codegen.bars(
                group,
                "num1",
                "cat2",
                (),
                "Mean",
                "Values",
                "95% CI",
                False,
                {},
                "",
                "Mean",
            ),
            codegen.lineplot(
                "num3",
                "num1",
                [group],
                group,
                None,
                None,
                None,
                "Mean",
                "95% CI",
                True,
                {},
                "",
                "Mean",
            ),
        ):
            exec(code, {})
        return [
            json.dumps(
                [
                    [t.get(k) for k in ("x", "y", "error_y")]
                    for t in json.loads(f.to_json())["data"]
                ]
            )
            for f in (shown.pop(0), shown.pop(0))
        ]

    assert run(name) == run("Plain name")
