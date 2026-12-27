"""Automatic reports (ydata-profiling, Sweetviz, AutoViz) and Lux: do they run, and is there code to export?"""
import json, os, sys, tempfile, warnings
warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg")
import pandas as pd
tool, path = sys.argv[1:3]
df = pd.read_csv(path, parse_dates=["date"]); out = {"tool": tool}
tmp = tempfile.mkdtemp()
real, sys.stdout = sys.stdout, sys.stderr
try:
    if tool == "ydata":
        from ydata_profiling import ProfileReport
        rep = ProfileReport(df, tsmode=True, sortby="date", progress_bar=False)
        html = rep.to_html(); out["html_chars"] = len(html); out["json"] = bool(rep.to_json())
        out["mentions"] = {k: k.lower() in html.lower() for k in ("stationary", "seasonal", "Shapiro", "ANOVA", "forecast", "anomal")}
        out["public_methods"] = [m for m in dir(rep) if not m.startswith("_") and ("to_" in m or "code" in m)]
    elif tool == "sweetviz":
        import sweetviz as sv
        rep = sv.analyze(df); f = os.path.join(tmp, "r.html"); rep.show_html(f, open_browser=False)
        out["html_chars"] = os.path.getsize(f); out["public_methods"] = [m for m in dir(rep) if m.startswith(("show", "to_", "log"))]
    elif tool == "autoviz":
        from autoviz.AutoViz_Class import AutoViz_Class
        AutoViz_Class().AutoViz("", dfte=df, chart_format="png", save_plot_dir=tmp, verbose=2)
        out["files"] = sum(len(f) for _, _, f in os.walk(tmp))
    elif tool == "lux":
        import lux
        df = pd.read_csv(path)  # Lux adds its methods to tables made after its import.
        from lux.vis.Vis import Vis
        out["to_code"] = [m for m in dir(Vis) if m.startswith("to_")]
        out["chart_code_chars"] = len(Vis(["score", "group"], df).to_altair())
    out["runs"] = True
except Exception as e:
    out["runs"] = False; out["error"] = f"{type(e).__name__}: {e}"[:300]
sys.stdout = real
print(json.dumps(out, indent=1))
