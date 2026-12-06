"""EDALens modules: the app with only the pages one task needs."""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from edalens import browser, launcher
from edalens.utils import data_processing
from edalens.utils.modules import MODULE_ENV, module_name

APP = str(Path(__file__).resolve().parents[1] / "edalens" / "app.py")


@pytest.mark.parametrize(
    "value, name",
    [
        ("timeseries", "timeseries"),
        ("TS", "timeseries"),
        ("time-series", "timeseries"),
        ("viz", "visualization"),
        ("Stats", "statistics"),
        ("all", None),
        (None, None),
    ],
)
def test_module_names_and_aliases(value, name):
    assert module_name(value) == name


def test_an_unknown_module_is_refused_everywhere():
    with pytest.raises(ValueError, match="timeseries, visualization, statistics"):
        module_name("maps")
    with pytest.raises(ValueError):
        launcher.show(module="maps", open_browser=False)
    with pytest.raises(SystemExit):
        launcher.main(["--module", "maps"])


def menu_app(monkeypatch, module, data=None) -> AppTest:
    monkeypatch.setattr(
        sys, "platform", "emscripten"
    )  # Radio menus, drivable in AppTest.
    monkeypatch.setenv(MODULE_ENV, module)
    if data is not None:
        monkeypatch.setenv(data_processing.PRESET_DATA_ENV, str(data))
    app = AppTest.from_file(APP, default_timeout=60)
    app.run()
    assert not app.exception
    return app


def test_time_series_module_menu_is_the_time_series_sections(monkeypatch):
    app = menu_app(monkeypatch, "timeseries")
    menu = app.sidebar.radio[0]
    assert menu.options[0] == "Load Data" and menu.options[-1] == "Report"
    assert "Visualization" not in menu.options and "Statistics" not in menu.options
    assert "Load data page" not in str(
        app.main
    )  # There is no such page in this module.
    menu.set_value("Report")
    app.run()
    assert not app.exception


@pytest.mark.parametrize(
    "module, page", [("visualization", "Visualization"), ("statistics", "Statistics")]
)
def test_visualization_and_statistics_modules_keep_their_data_pages(
    monkeypatch, tmp_path, module, page
):
    app = menu_app(monkeypatch, module)
    menu = app.sidebar.radio[0]
    assert menu.options == ["Load data", "Missing Data Imputation", page, "Report"]
    assert menu.value == "Load data"  # No data yet: start where it is loaded.
    path = tmp_path / "df.pkl"
    pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "c": list("abab")}).to_pickle(path)
    app = menu_app(monkeypatch, module, data=path)
    assert (
        app.sidebar.radio[0].value == page
    )  # Opened with data: straight to the module.


def test_a_url_parameter_overrides_the_environment(monkeypatch):
    monkeypatch.setattr(sys, "platform", "emscripten")
    monkeypatch.setenv(MODULE_ENV, "visualization")
    app = AppTest.from_file(APP, default_timeout=60)
    app.query_params["module"] = "stats"
    app.run()
    assert "Statistics" in app.sidebar.radio[0].options


def test_the_whole_app_is_unchanged_without_a_module(monkeypatch):
    monkeypatch.setattr(sys, "platform", "emscripten")
    monkeypatch.delenv(MODULE_ENV, raising=False)
    app = AppTest.from_file(APP, default_timeout=60)
    app.run()
    assert app.sidebar.radio[0].options == launcher_pages()


def launcher_pages():
    from edalens.app import PAGES

    return PAGES


def entrypoint(page: str) -> str:
    options = json.loads(page.split("mount(", 1)[1].rsplit(", document", 1)[0])
    return options["files"][options["entrypoint"]]


def test_browser_page_sets_the_module():
    assert f"os.environ[\"{MODULE_ENV}\"] = 'timeseries'" in entrypoint(
        browser.page_html(None, "timeseries")
    )
    assert MODULE_ENV not in entrypoint(browser.page_html(None))


def test_launcher_passes_the_module_to_the_server(monkeypatch):
    started = {}

    def fake_start(self, timeout):
        started.update(self.env)
        return self

    monkeypatch.setattr(launcher.EDALensServer, "start", fake_start)
    launcher.show(module="ts", open_browser=False)
    assert started[MODULE_ENV] == "timeseries"
