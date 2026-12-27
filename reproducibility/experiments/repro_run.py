"""Step 2: run one code block as its own script would run, in a new process, and save what it makes.

Usage: python repro_run.py CODE.py OUT_PREFIX   (in a folder with processed_dataset.csv)
"""
import sys
code, prefix = sys.argv[1:3]
import pandas as pd
import plotly.graph_objects as go
figures = []
go.Figure.show = lambda self, *a, **k: figures.append(self)  # Instead of opening a browser.
space = {"__name__": "__main__"}
exec(compile(open(code).read(), code, "exec"), space)
if isinstance(space.get("table"), pd.DataFrame):
    pd.to_pickle(space["table"], prefix + ".table.pkl")
fig = figures[-1] if figures else space.get("fig")
if fig is not None:
    open(prefix + ".figure.json", "w").write(fig.to_json())
