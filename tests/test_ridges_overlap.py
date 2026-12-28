"""Ridges with style="overlap": rows in one panel, each covering the ones behind it."""

import json

import numpy as np
import pandas as pd
import pytest

import edalens as eda
from test_reset import page_app


@pytest.fixture
def pulses():
    steps = np.arange(50)
    rows = []
    for pulse in range(120):
        height = 1 + pulse % 5
        signal = height * np.exp(-((steps - 25) ** 2) / 20)
        rows.append(pd.DataFrame({"pulse": pulse, "ms": steps, "signal": signal}))
    return pd.concat(rows, ignore_index=True)


def lines(fig):
    return [t for t in fig.data if t.fill != "toself"]


def test_value_rows_share_one_scale_and_keep_their_order(pulses):
    fig = eda.viz.ridges(
        pulses, x="ms", y="pulse", value="signal", style="overlap", peak=4
    ).figure()
    drawn = lines(fig)
    assert [t.name for t in drawn] == [str(i) for i in range(120)]
    heights = [max(t.y) - (119 - i) for i, t in enumerate(drawn)]
    assert max(heights) == pytest.approx(4)
    assert heights[0] == pytest.approx(4 / 5, rel=1e-3)  # A fifth of the tallest.
    assert drawn[0].y[0] > drawn[1].y[0]  # First level at the top.
    assert np.allclose(drawn[3].customdata, pulses[pulses.pulse == 3].signal)


def test_labels_sit_where_their_lines_start_when_the_curve_dips():
    """Humidity by hour: high at both ends, low at midday, and not equally high every week."""
    hours = np.arange(24)
    dip = np.exp(-((hours - 13) ** 2) / 12)
    data = pd.concat(
        pd.DataFrame({"week": w, "hour": hours, "hum": 80 + w % 4 - 40 * dip})
        for w in range(1, 54)
    )
    fig = eda.viz.ridges(
        data, x="hour", y="week", value="hum", style="overlap", peak=6
    ).figures["chart"]
    starts = {t.name: t.y[0] for t in lines(fig)}
    axis = fig.layout.yaxis
    assert len(axis.ticktext) > 10
    for label, position in zip(axis.ticktext, axis.tickvals):
        assert position == pytest.approx(starts[label])
    pixels = (fig.layout.height - 140) / (axis.range[1] - axis.range[0])
    assert np.diff(sorted(axis.tickvals)).min() * pixels > 12  # They do not overlap.


def test_no_label_for_a_line_whose_start_is_hidden():
    """Row b starts above row a and covers it there, so only b and c get a label."""
    data = pd.DataFrame(
        {"row": list("aabbcc"), "x": [0, 1] * 3, "v": [2.0, 9, 8, 0, 2, 1]}
    )
    fig = eda.viz.ridges(
        data, x="x", y="row", value="v", style="overlap", peak=5
    ).figures["chart"]
    assert list(fig.layout.yaxis.ticktext) == ["b", "c"]


def test_labels_stay_at_the_base_of_upward_peaks_and_densities(pulses):
    options = dict(x="ms", y="pulse", style="overlap", spacing=20)
    for value in ("signal", None):
        fig = eda.viz.ridges(pulses, value=value, **options).figures["chart"]
        np.testing.assert_allclose(
            fig.layout.yaxis.tickvals, range(119, -1, -1), atol=0.01
        )


def test_each_row_covers_the_rows_behind_it(pulses):
    fig = eda.viz.ridges(
        pulses, x="ms", y="pulse", value="signal", style="overlap", dark=True
    ).figure()
    assert [t.fill for t in fig.data[:4]] == ["toself", None, "toself", None]
    assert fig.data[0].fillcolor == fig.layout.plot_bgcolor == "black"
    assert fig.data[1].line.color == "white"


def test_value_is_the_mean_and_gaps_stay_gaps():
    frame = pd.DataFrame(
        {
            "g": list("aaabb"),
            "x": [0, 0, 1, 0, 2],
            "v": [1.0, 3.0, 5.0, 0.0, 10.0],
        }
    )
    a, b = lines(
        eda.viz.ridges(frame, x="x", y="g", value="v", style="overlap").figure()
    )
    assert list(a.customdata[:2]) == [2.0, 5.0] and np.isnan(a.y[2])
    assert b.customdata[0] == 0 and np.isnan(b.y[1])


def test_many_x_values_are_binned_with_a_note():
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"g": ["a", "b"] * 1000, "x": rng.random(2000), "v": 1.0})
    result = eda.viz.ridges(frame, x="x", y="g", value="v", style="overlap")
    assert [n.code for n in result.notes] == ["binned_x"]
    assert len(lines(result.figure())[0].x) == 200


def test_densities_match_the_panels_style():
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        {"g": list("abc") * 50, "h": list("xy") * 75, "x": rng.normal(size=150)}
    )
    for options in ({}, {"color": "h"}):
        panels = eda.viz.ridges(frame, x="x", y="g", **options).figure()
        drawn = lines(
            eda.viz.ridges(
                frame, x="x", y="g", style="overlap", peak=1, **options
            ).figure()
        )
        assert len(drawn) == len(panels.data)
        per_row = len(drawn) // 3
        for i, line in enumerate(drawn):
            base = 2 - i // per_row
            match = [
                p
                for p in panels.data[i // per_row * per_row :][:per_row]
                if np.allclose(np.asarray(line.y) - base, p.y)
            ]
            assert len(match) == 1
    legend = [t.name for t in drawn if t.showlegend]
    assert sorted(legend) == ["x", "y"]


def test_columns_as_rows_and_a_constant_column():
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"a": rng.normal(size=50), "b": 1.0, "c": rng.random(50)})
    fig = eda.viz.ridges(frame, columns=["a", "b", "c"], style="overlap").figure()
    assert [t.name for t in lines(fig)] == ["a", "c"]
    assert list(fig.layout.yaxis.ticktext) == ["a", "b", "c"]


@pytest.mark.parametrize(
    "options, message",
    [
        (dict(value="signal"), "overlap"),
        (dict(value="nope", style="overlap"), "numeric column"),
        (dict(value="signal", style="overlap", y=None), "needs y"),
        (dict(style="stacked"), "Unknown style"),
        (dict(style="overlap", peak=0), "peak"),
    ],
)
def test_wrong_options_say_so(pulses, options, message):
    with pytest.raises(eda.EDALensError, match=message):
        eda.viz.ridges(pulses, **{"x": "ms", "y": "pulse", **options})


def test_too_many_rows_for_a_value():
    frame = pd.DataFrame({"g": np.arange(401), "x": 0, "v": 1.0})
    with pytest.raises(eda.EDALensError, match="up to 400"):
        eda.viz.ridges(frame, x="x", y="g", value="v", style="overlap")


def test_the_page_draws_it_and_its_code_repeats_it(monkeypatch):
    app = page_app(monkeypatch, "viz.ridges").run()
    assert not app.exception
    next(r for r in app.radio if r.label == "Style").set_value("Overlapping lines")
    app.run()
    measure = next(s for s in app.selectbox if s.label == "Height of the lines")
    assert measure.options[0] == "Density of X"
    measure.set_value("Mean of w").run()
    assert not app.exception
    assert app.get("plotly_chart")[-1].proto.theme == ""  # Its own title colours.
    shown = json.loads(app.get("plotly_chart")[-1].proto.spec)["data"]
    code = next(c.value for c in app.code if "eda.viz.ridges(" in c.value)
    assert "style='overlap'" in code and "value='w'" in code
    call = code[code.index("eda.viz.ridges(") :].split(".figure()")[0]
    df = app.session_state["filtered_df"]
    again = json.loads(eval(call, {"eda": eda, "df": df}).figure().to_json())["data"]
    assert shown == again


@pytest.mark.parametrize("n", [2, 27, 60, 100])
def test_panels_draw_up_to_100_rows(n):
    """Over 26 rows the gap between panels left no room, and the plot stopped."""
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        {"g": [f"r{i:03}" for i in range(n)] * 5, "x": rng.random(5 * n)}
    )
    assert len(eda.viz.ridges(frame, x="x", y="g").figure().data) == n
    wide = pd.DataFrame(rng.random((9, n)), columns=[f"c{i}" for i in range(n)])
    assert len(eda.viz.ridges(wide).figure().data) == n
