"""Exercise the real Streamlit entry point with a fresh session."""

from pathlib import Path

import pandas as pd

from streamlit.testing.v1 import AppTest


def test_home_renders_without_an_exception():
    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "edalens" / "app.py")
    )
    app.run(timeout=30)
    assert not app.exception
    assert app.session_state["data_loaded"] is False
    assert app.session_state["operations"] == []


def _app_with_a_broken_page():
    from edalens.app import main

    main()


def test_unexpected_errors_show_a_summary_not_a_traceback(monkeypatch):
    def broken(selected, plots=None):
        raise ValueError("could not convert string to float: 'abc'")

    monkeypatch.delenv("EDALENS_RAISE_ERRORS", raising=False)
    monkeypatch.setattr("edalens.app.show_page", broken)
    at = AppTest.from_function(_app_with_a_broken_page, default_timeout=30).run()
    assert not at.exception
    message = at.error[0].value
    assert "Something went wrong" in message
    assert "ValueError: could not convert string to float: 'abc'" in message
    assert (
        "(in app, broken)" not in message
    )  # The test's own function is not EDALens code.
    assert "Technical details (for a bug report)" in [e.label for e in at.expander]


def test_error_summary_names_the_failing_edalens_function():
    from edalens.result import EDALensError
    from edalens.utils.ui import error_summary

    plain = EDALensError("No numeric column 'Station'; choose one of: pm25ugm3.")
    assert error_summary(plain) == str(plain)
    try:
        from edalens import viz

        viz.histogram(pd.DataFrame({"a": [1.0]}), x="a", stat="nope")
    except Exception as exc:  # The library's own messages stay as they are.
        assert error_summary(exc) == str(exc).splitlines()[0]
    try:
        {}["Station"]
    except KeyError as exc:
        assert error_summary(exc) == "The column or option 'Station' was not found"
    assert error_summary(MemoryError()).startswith("Not enough memory")
