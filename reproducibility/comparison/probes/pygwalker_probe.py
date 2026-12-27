"""PyGWalker (released version): code export, HTML without a server, statistics."""
import json, sys
from importlib.metadata import version
import pandas as pd, pygwalker as pyg
from pygwalker.api.pygwalker import PygWalker

df = pd.read_csv(sys.argv[1], parse_dates=["date"])
html = pyg.to_html(df)
print(json.dumps({"version": version("pygwalker"),
  "walker_has_to_code": hasattr(PygWalker, "to_code"),
  "export_methods": [m for m in dir(PygWalker) if "export" in m or "save" in m or m.startswith("to_")],
  "to_html_chars": len(html)}, indent=1))
