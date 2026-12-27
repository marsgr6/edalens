"""D-Tale: drive its web routes without a browser; run the code it exports."""
import json, sys
import pandas as pd, scipy.stats as st
import dtale.app as app, dtale.global_state as gs
from dtale.views import startup

df = pd.read_csv(sys.argv[1], parse_dates=["date"])
out = {}
c = app.build_app(url="http://localhost:40000").test_client()
startup("http://localhost:40000", data=df, data_id="1", ignore_duplicate=True)
get = lambda u, **q: c.get(u, query_string=q).get_json()

# 1. A cleaning step (new column) and a filter, then the grid's code export.
r = get("/dtale/build-column/1", type="numeric", name="double",
        cfg=json.dumps({"left": {"col": "score"}, "operation": "sum", "right": {"col": "score"}}))
out["build_column"] = r.get("success")
r = get("/dtale/save-column-filter/1", col="score", cfg=json.dumps({"type": "float", "operand": ">", "value": 10}))
out["filter"] = r.get("success")
code = get("/dtale/code-export/1")["code"]
out["grid_code"] = code
ns = {"df": df.copy()}
try:
    exec(code, ns)
    shown = gs.get_data("1").query("`score` > 10")
    out["grid_code_runs_and_matches"] = bool(ns["df"]["double"].round(9).tolist() == shown["double"].round(9).tolist())
except Exception as e:
    out["grid_code_runs_and_matches"] = repr(e)
get("/dtale/save-column-filter/1", col="score", cfg=json.dumps({"type": "float", "operand": ">", "value": None}))

# 2. A normality test (its only hypothesis tests) and its code.
r = get("/dtale/variance/1", col="score")
out["normality"] = {k: r.get(k) for k in ("shapiroWilk", "jarqueBera")}
out["normality_code"] = "shapiro" in (r.get("code") or "")
# 3. Correlations and their code.
out["correlation_code"] = bool(get("/dtale/correlations/1").get("code"))
# 4. Decomposition: is there code in the answer?
r = get("/dtale/timeseries-analysis/1", type="stl", cfg=json.dumps({"index": "date", "col": "series"}))
out["stl"] = r.get("success"); out["stl_error"] = r.get("error"); out["stl_answer_has_code"] = "code" in r
# 5. Group comparison routes.
rules = sorted(str(x) for x in c.application.url_map.iter_rules())
out["routes_naming_a_group_test"] = [x for x in rules if any(k in x.lower() for k in ("anova", "ttest", "t-test", "kruskal", "hypothesis"))]
out["n_routes"] = len(rules)
print(json.dumps(out, indent=1, default=str))
