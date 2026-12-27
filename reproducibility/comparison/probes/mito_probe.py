"""Mito: the edits its spreadsheet sends, and whether the pandas code it writes gives the same table."""
import json, os, sys
import pandas as pd, mitosheet
from mitosheet.mito_backend import MitoBackend

df = pd.read_csv(sys.argv[1], parse_dates=["date"]); df.loc[::20, "score"] = None
b = MitoBackend(df.copy())
sm = b.steps_manager
if hasattr(b, "mito_send"): b.mito_send = lambda *a, **k: None
def edit(kind, i, **p): return b.receive_message({"event": "edit_event", "id": f"m{i}", "type": kind, "step_id": f"s{i}", "params": p})
cid = lambda c: sm.curr_step.column_ids.get_column_id_by_header(0, c)
ok1 = edit("fill_na_edit", 1, sheet_index=0, column_ids=[cid("score")], fill_method={"type": "mean"})
ok2 = edit("filter_column_edit", 2, sheet_index=0, column_id=cid("score"), operator="And",
           filters=[{"condition": "greater", "value": 10}])
from mitosheet.transpiler.transpile import transpile
try: code = transpile(sm, add_comments=False)
except TypeError: code = transpile(sm)
ns = {"df": df.copy(), "pd": pd}
imports = "import pandas as pd\nfrom mitosheet.public.v3 import *\n"
name = sm.curr_step.df_names[0]; ns[name] = df.copy()
exec(imports + "\n".join(code), ns)
steps = os.path.join(os.path.dirname(mitosheet.__file__), "step_performers")
print(json.dumps({"edits_ok": [bool(ok1), bool(ok2)], "code": code,
  "code_runs_and_matches": ns[name].reset_index(drop=True).equals(sm.curr_step.dfs[0].reset_index(drop=True)),
  "steps": sorted(f[:-3] for _, _, fs in os.walk(steps) for f in fs if f.endswith(".py") and f != "__init__.py")}, indent=1))
