"""The tool registry (options match the functions) and the notebook controls built from it."""

import inspect
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import edalens
from edalens import tools
from edalens.result import Result

ALL = tools.list_tools()


@pytest.mark.parametrize("tool", ALL, ids=[t.name for t in ALL])
def test_options_match_the_signature(tool):
    parameters = list(inspect.signature(tool.func).parameters.values())[
        1:
    ]  # After the data.
    parameters = [p for p in parameters if p.kind is not p.VAR_KEYWORD]
    assert [o.name for o in tool.options] == [p.name for p in parameters]
    for option, parameter in zip(tool.options, parameters):
        if parameter.default is inspect.Parameter.empty:
            assert option.required, option.name
        else:
            assert option.default == parameter.default, option.name


@pytest.mark.parametrize("tool", ALL, ids=[t.name for t in ALL])
def test_choices_are_identifiers_with_labels(tool):
    for option in tool.options:
        if option.kind == "choice":
            assert option.default in option.choices, option.name
            for choice in option.choices:
                assert option.label(choice), option.name
                if isinstance(choice, str):
                    assert choice == choice.lower() or option.name == "colorscale", (
                        choice
                    )
                    assert " " not in choice, choice


def test_series_tools_take_the_prepare_options():
    from edalens import ts

    for option in tools.PREPARE:
        assert option.name in inspect.signature(ts.prepare).parameters


def test_lookup_by_name_short_name_and_function():
    assert tools.get("ts.trend") is tools.get("trend") is tools.get(edalens.ts.trend)
    assert {t.module for t in ALL} == {"timeseries", "statistics", "visualization"}
    with pytest.raises(KeyError, match="No tool"):
        tools.get("nope")


def test_the_registry_does_not_import_streamlit_or_widgets():
    code = "import sys, edalens.tools; assert 'streamlit' not in sys.modules and 'ipywidgets' not in sys.modules"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]


def test_import_edalens_stays_light():
    code = "import sys, edalens; assert 'edalens.ts' not in sys.modules and 'streamlit' not in sys.modules"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]


# -- Widgets ---------------------------------------------------------------------------------
widgets = pytest.importorskip("ipywidgets")


@pytest.fixture(autouse=True)
def lite_prophet(monkeypatch):
    monkeypatch.setenv("EDALENS_PROPHET", "lite")


def frame() -> pd.DataFrame:
    rng = np.random.default_rng(2)
    return pd.DataFrame(
        {
            "x": rng.normal(0, 1, 90),
            "y": rng.normal(0, 1, 90),
            "id": np.arange(90),
            "g": np.repeat(["a", "b", "c"], 30),
        }
    )


def daily() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    dates = pd.date_range("2022-01-01", periods=200, freq="D")
    return pd.DataFrame(
        {
            "date": dates,
            "a": np.arange(200) * 0.1 + rng.normal(0, 1, 200),
            "b": rng.normal(5, 1, 200),
        }
    )


def test_pca_controls_come_from_its_options():
    panel = edalens.interact("stats.pca", frame())
    assert isinstance(panel.controls["columns"], widgets.SelectMultiple)
    assert list(panel.controls["columns"].options) == [
        ("x", "x"),
        ("y", "y"),
        ("id", "id"),
    ]
    assert isinstance(panel.controls["standardize"], widgets.Checkbox)
    assert isinstance(panel.result, Result) and panel.result.tool == "stats.pca"


def test_changing_a_control_reruns_the_tool():
    panel = edalens.interact(edalens.stats.correlations, frame())
    assert panel.result.params["method"] == "pearson"
    panel.controls["method"].value = "spearman"
    assert panel.result.params["method"] == "spearman"
    panel.controls["columns"].value = ("x", "y")
    assert panel.result.params["columns"] == ["x", "y"]


def test_fixed_options_get_no_control():
    panel = edalens.interact("stats.pca", frame(), standardize=False)
    assert (
        "standardize" not in panel.controls
        and panel.result.params["standardize"] is False
    )


def test_when_rules_disable_controls_like_the_app():
    panel = edalens.interact("ts.trend", daily(), variables=["a", "b"])
    assert panel.controls["same_y"].disabled is False  # layout = panels
    panel.controls["layout"].value = "overlay"
    assert panel.controls["same_y"].disabled is True
    assert panel.controls["agg"].disabled is True  # No frequency yet.
    panel.controls["freq"].value = "weekly"
    assert (
        panel.controls["agg"].disabled is False
        and panel.result.params["freq"] == "weekly"
    )


def test_series_tools_start_from_the_data_and_its_variables():
    panel = edalens.interact("ts.plot", daily())
    assert panel.controls["variables"].value == ("a",)
    panel.controls["variables"].value = ("a", "b")
    assert panel.result.params["variables"] == ["a", "b"]


def test_compare_starts_with_a_value_and_a_group_and_reports_errors():
    panel = edalens.interact("stats.compare", frame())
    assert panel.result.params["value"] == "x" and panel.result.params["group"] == "g"
    panel.controls["test"].value = "rank"
    assert panel.result.params["posthoc"] == "rank-pairs"


def test_an_error_is_shown_not_raised():
    panel = edalens.interact("stats.pca", frame())
    panel.controls["x"].value = "PC9"
    assert panel.error and "PC9" in panel.error


def test_optional_numbers_are_text_boxes_left_empty_for_auto():
    panel = edalens.interact("stats.outliers", frame())
    assert panel.result.params["threshold"] == 1.5
    panel.controls["threshold"].box.value = "2.5"
    assert panel.result.params["threshold"] == 2.5


def test_viz_tools_get_controls_and_axes_start_apart():
    panel = edalens.interact("viz.scatter", frame())
    assert panel.controls["x"].value == "x" and panel.controls["y"].value == "y"
    assert panel.controls["projections"].disabled is True  # No z.
    panel.controls["color"].value = "g"
    assert panel.result.tool == "viz.scatter" and len(panel.result.figure().data) == 3


def test_viz_options_follow_each_other():
    panel = edalens.interact("viz.histogram", frame())
    assert (
        panel.controls["fill"].disabled and not panel.controls["opacity"].box.disabled
    )
    panel.controls["element"].value = "step"
    assert (
        not panel.controls["fill"].disabled and panel.result.params["element"] == "step"
    )


def test_without_ipywidgets_the_message_names_the_extra(monkeypatch):
    import builtins

    real = builtins.__import__

    def no_widgets(name, *args, **kwargs):
        if name == "ipywidgets":
            raise ImportError(name)
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_widgets)
    with pytest.raises(ImportError, match=r"edalens\[widgets\]"):
        edalens.interact("stats.summary", frame())
