"""EDALens, same tasks: ANOVA with its assumption checks and post-hoc table. The code the app shows is
run against the page's results in tests/test_apicode.py."""
import json, sys
from importlib.metadata import version
import pandas as pd, edalens as eda

df = pd.read_csv(sys.argv[1], parse_dates=["date"])
r = eda.stats.compare(df, value="score", group="group")
ts = eda.ts.prepare(df, date="date", variables="series")
print(json.dumps({"version": version("edalens"), "compare_tables": {k: r.table(k).to_dict("records") for k in r.tables},
  "compare_values": r.values, "exports": ["to_html", "Report.to_python"] if hasattr(eda.Report, "to_python") else [], "tools": len(eda.tools.list_tools()),
  "ts_functions": [n for n in ("decompose", "anomalies", "forecast", "changepoints", "trend", "calendar") if hasattr(eda.ts, n)]}, indent=1, default=str))
