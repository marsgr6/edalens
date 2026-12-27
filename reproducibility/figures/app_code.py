"""The code that the app exports for figure 2b -> app_code_2b.py, printed in Section 2.3; it is run here, too.

    python figures/app_code.py
"""
import plotly.graph_objects as go
from app_charts import HERE, control, run, start

import edalens

URL = "https://raw.githubusercontent.com/marsgr6/r-scripts/a462dbb3142e6b215bf2f0393ffe056eacd39357/data/quito_pm25_wide.csv"
app = start("timeseries", {})
app.sidebar.radio[0].set_value("Load Data"); run(app)
next(w for k in ("radio", "selectbox") for w in app.get(k) if "GitHub Link" in getattr(w, "options", [])).set_value("GitHub Link"); run(app)
next(t for t in app.text_input if t.label.startswith("Paste")).set_value(URL); run(app)
app.sidebar.radio[0].set_value("Time Series Visualization"); run(app)
app.sidebar.selectbox(key="ts_variable").set_value("BELISARIO_pm25"); run(app)
control(app, "selectbox", "Select summarization").set_value("Weekly"); run(app)
code = next(c.value for c in app.code if "eda." in c.value).strip()
drawn = []; go.Figure.show = lambda fig, *a, **k: drawn.append(fig)
exec(code, {})
assert len(drawn) == 1 and len(drawn[0].data), "the code draws no chart"
(HERE / "app_code_2b.py").write_text(code + "\n")
print(code); print("ran with edalens", edalens.__version__)
