"""3.4 Performance: median time of API calls by number of rows. Run it with nothing else running.

Chart times include building the figure and writing it as JSON, which is what the browser receives;
drawing in the browser is not measured. Usage: python performance.py RESULTS_DIR [REPETITIONS]
"""
import gc, os, platform, subprocess, sys, tempfile, time, warnings
from importlib.metadata import version
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import edalens as eda

results = sys.argv[1]; reps = int(sys.argv[2]) if len(sys.argv) > 2 else 5
def make(n):
    rng = np.random.default_rng(1); g = rng.choice(list("ABCD"), n); x = rng.normal(50, 10, n)
    return pd.DataFrame({"date": pd.date_range("1900-01-01", periods=n, freq="h"), "group": g, "kind": rng.choice(["x", "y"], n),
                         "a": x + (g == "D") * 2, "b": 0.6 * x + rng.normal(0, 8, n), "c": rng.gamma(3, 2, n), "d": rng.normal(0, 1, n)})
fig = lambda r: (len(r.figure().to_json()), r)
T = {  # name: (kind, function of the frame and the CSV path)
    "read_csv": ("load", lambda f, p: (0, pd.read_csv(p))),
    "viz.scatter (default)": ("chart", lambda f, p: fig(eda.viz.scatter(f, x="a", y="b", color="group"))),
    "viz.scatter (all rows)": ("chart", lambda f, p: fig(eda.viz.scatter(f, x="a", y="b", color="group", max_rows=None))),
    "viz.histogram": ("chart", lambda f, p: fig(eda.viz.histogram(f, x="a", color="group"))),
    "viz.boxes": ("chart", lambda f, p: fig(eda.viz.boxes(f, x="group", y="a"))),
    "viz.bars (mean)": ("chart", lambda f, p: fig(eda.viz.bars(f, x="group", y="a", agg="mean"))),
    "stats.summary": ("statistics", lambda f, p: (0, eda.stats.summary(f.drop(columns="date")))),
    "stats.compare": ("statistics", lambda f, p: (0, eda.stats.compare(f, "a", "group"))),
    "stats.compare (rank)": ("statistics", lambda f, p: (0, eda.stats.compare(f, "a", "group", test="rank"))),
    "stats.paired (weekdays)": ("statistics", lambda f, p: (0, eda.stats.paired(f, "a", date="date", min_per_day=18, block=1 if len(f) < 2000 else 4))),
    "stats.association": ("statistics", lambda f, p: (0, eda.stats.association(f, "group", "kind"))),
    "stats.correlations": ("statistics", lambda f, p: (0, eda.stats.correlations(f, ["a", "b", "c", "d"]))),
    "stats.pca": ("statistics", lambda f, p: (0, eda.stats.pca(f, ["a", "b", "c", "d"]))),
    "ts.trend (daily means)": ("time series", lambda f, p: fig(eda.ts.trend(f, date="date", variables="a", freq="daily"))),
    "ts.decompose (period 24)": ("time series", lambda f, p: (0, eda.ts.decompose(f, date="date", variables="a", period=24))),
    "ts.anomalies": ("time series", lambda f, p: fig(eda.ts.anomalies(f, date="date", variables="a"))),
}
rows = []
tmp = tempfile.mkdtemp()
for name, (kind, call) in T.items():  # Warm up imports and caches.
    f = make(1000); f.to_csv(f"{tmp}/w.csv", index=False); call(f, f"{tmp}/w.csv")
for n in (10**3, 10**4, 10**5, 10**6):
    f = make(n); path = f"{tmp}/{n}.csv"; f.to_csv(path, index=False)
    for name, (kind, call) in T.items():
        times, size, notes, error = [], 0, "", ""
        for _ in range(reps):
            gc.collect(); t = time.perf_counter()
            try:
                size, r = call(f, path)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"[:150]; break
            times.append(time.perf_counter() - t)
            notes = " | ".join(x.text for x in getattr(r, "notes", []) if "sampl" in x.code or "random" in x.text)
            del r
            if sum(times) > 40: break
        rows.append(dict(rows=n, kind=kind, call=name, repetitions=len(times), median_s=np.median(times) if times else None, min_s=min(times, default=None), max_s=max(times, default=None), figure_mb=size / 1e6, sampled=notes, error=error))
d = pd.DataFrame(rows); d.to_csv(f"{results}/performance.csv", index=False)
cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip() if sys.platform == "darwin" else platform.processor()
mem = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
pd.Series({"edalens_commit": os.environ.get("EDALENS_COMMIT", "release"), "cpu": cpu, "memory_gb": round(mem), "cores": os.cpu_count(), "os": platform.platform(), "python": platform.python_version(), **{p: version(p) for p in ("edalens", "pandas", "numpy", "scipy", "plotly", "statsmodels", "scikit-learn")}}).to_csv(f"{results}/environment.csv", header=["value"], index_label="item")
pd.set_option("display.width", 200); print(d.pivot(index="call", columns="rows", values="median_s").loc[list(T)].round(3).to_string()); print(d.pivot(index="call", columns="rows", values="figure_mb").round(1).max(axis=1).to_string())
print(d[(d.sampled != "") | (d.error != "")][["rows", "call", "sampled", "error"]].to_string())
