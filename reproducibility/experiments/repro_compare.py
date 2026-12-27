"""Step 3: compare what each script made with what the page showed: all the numbers and labels
in every trace of a chart, or the values of a table. Never pixels.

Usage: python repro_compare.py WORK_DIR RESULTS_DIR
"""
import glob, json, os, pickle, sys
import numpy as np, pandas as pd

work, results = sys.argv[1:3]
from figure_diff import TOL, decode, diff

def table_diff(shown, made):
    """Is every column a page table shares with the script's table equal? The page may show fewer
    columns, or the table transposed (Outliers)."""
    shown = list(shown) + [t.T for t in shown if set(map(str, t.index)) == set(map(str, made.columns))]
    best = "no table on the page has the script's columns"
    for t in shown:
        t, m = t.reset_index(), made.reset_index()
        common = [c for c in t.columns if c in m.columns and c != "index"]
        if not common or len(common) < min(len(t.columns), len(m.columns)) - 2:
            continue
        if len(t) != len(m):
            best = f"{len(t)} rows on the page, {len(m)} in the script"; continue
        bad = None
        for c in common:
            d = diff(t[c].tolist(), m[c].tolist(), str(c))
            if d:
                bad = d; break
        if bad is None:
            return None
        best = bad
    return best

def intervals_only(page, script):
    """Do the charts differ only in their prediction bands (Prophet simulates them, with no seed)?"""
    return len(page) == len(script) and all(
        diff(a, b) is None or "interval" in str(a.get("name")) for a, b in zip(page, script))

def coordinates(traces):
    """What a chart draws, without its styling: the numbers of each trace's x, y and z, sorted."""
    def flat(v):
        return tuple(sorted(str(round(x, 6)) if isinstance(x, float) else str(x) for x in np.ravel(np.asarray(decode(v), dtype=object)).tolist()))
    alone = len(traces) == 1  # Then its name is not shown (plotly express calls a lone heatmap "0").
    return sorted(("" if alone else str(t.get("name") or ""), *(flat(t[k]) if t.get(k) is not None else () for k in "xyz")) for t in traces)

rows, options, failed = [], 0, []
for path in sorted(glob.glob(f"{work}/*/cases.json")):
    folder = os.path.dirname(path); info = json.load(open(path)); options += info["options_tried"]
    failed += [dict(page=info["page"], section=info["section"], data=os.path.basename(folder).split("__")[-1], option=f["option"], error=f["error"].split("\n")[0]) for f in info["failures"]]
    for case in info["cases"]:
        base = f"{folder}/{case['id']}"; case["data"] = os.path.basename(folder).split("__")[-1]; case["cleaned"] = info["cleaned"]
        error = open(base + ".err").read().strip().splitlines()[-1:] if os.path.exists(base + ".err") else []
        try:
            if case["output"] == "table":
                d = table_diff(pickle.load(open(base + ".expected.pkl", "rb")), pd.read_pickle(base + ".table.pkl"))
            else:
                page, script = json.load(open(base + ".expected.json")), json.load(open(base + ".figure.json"))
                d = diff(page["data"], script["data"], "data")
                if d and case["kind"] == "plotly":  # A simpler chart by design: compare only what it draws.
                    d = None if coordinates(page["data"]) == coordinates(script["data"]) else "draws other values: " + d
                elif d and intervals_only(page["data"], script["data"]):
                    case["status"], case["detail"] = "intervals differ", d
                    rows.append(case); continue
            case["status"], case["detail"] = ("match", "") if d is None else ("differs", d)
        except FileNotFoundError:
            case["status"], case["detail"] = "error", (error or ["no output"])[0][:200]
        rows.append(case)
r = pd.DataFrame(rows); r.to_csv(f"{results}/reproducibility_cases.csv", index=False)
pd.DataFrame(failed, columns=["page", "section", "data", "option", "error"]).to_csv(f"{results}/reproducibility_app_errors.csv", index=False)
s = r.groupby(["kind", "cleaned", "page", "section", "output"]).status.value_counts().unstack(fill_value=0).reset_index(); s.to_csv(f"{results}/reproducibility_summary.csv", index=False)
pd.set_option("display.width", 200, "display.max_rows", 200, "display.max_colwidth", 150)
print(options, "options changed;", len(failed), "app problems"); print(s.to_string()); print(r.groupby(["kind", "cleaned"]).status.value_counts())
bad = r[(r.status != "match") & (r.kind == "edalens")]; print(bad.assign(d=bad.detail.str.replace(r"\[\d+\]|\d[\d.e+-]*", "#", regex=True)).groupby(["section", "output", "status", "d"]).agg(n=("id", "size"), example=("option", "first"), id=("id", "first")).to_string())
