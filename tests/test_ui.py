"""Chart helpers shared by the app's pages."""

import sys

from streamlit.testing.v1 import AppTest


def chart_with_code():
    import plotly.graph_objects as go

    from edalens.utils.ui import plotly_chart

    fig = go.Figure(go.Scatter(x=[1, 2], y=[3, 4]), layout=dict(title="Sales by month"))
    plotly_chart(
        fig,
        code={
            "EDALens": "import edalens as eda\n",
            "Plotly": "import plotly.express as px\n",
        },
    )


def test_chart_code_downloads_as_py_files():
    app = AppTest.from_function(chart_with_code)
    app.run()
    assert not app.exception
    downloads = [
        d for d in app.get("download_button") if d.proto.label == "⬇️ Download .py"
    ]
    assert (
        len(downloads) == 2
    )  # One per tab: the EDALens code and the plotly express code.


def test_in_the_browser_the_code_downloads_through_a_link(monkeypatch):
    monkeypatch.setattr(sys, "platform", "emscripten")
    app = AppTest.from_function(chart_with_code)
    app.run()
    links = [m.value for m in app.markdown if "download=" in m.value]
    assert [link.split('download="')[1].split('"')[0] for link in links] == [
        "Sales_by_month_edalens.py",
        "Sales_by_month_plotly.py",
    ]
