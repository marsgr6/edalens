"""3.1 Numerical correctness: EDALens against R (numerical_reference.R) and, where it calls a
Python library, against that library called directly.

Usage: python numerical.py DATA_DIR RESULTS_DIR
"""
import logging, sys, warnings
from importlib.metadata import version
warnings.filterwarnings("ignore"); logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
import numpy as np, pandas as pd
import edalens as eda

data, results = sys.argv[1:3]
rd = lambda n: pd.read_csv(f"{data}/{n}.csv")
got = {}
def add(func, name, quantity, value):
    value = np.atleast_1d(np.asarray(value, float))
    for i, v in enumerate(value, 1):
        got[(func, name, f"{quantity}[{i}]" if len(value) > 1 else quantity)] = v

p = rd("penguins")
for posthoc in ("tukey", "games-howell"):
    r = eda.stats.compare(p, "body_mass", "species", equal_var=posthoc == "tukey", posthoc=posthoc); t = r.values["result"]; pw = r.table("pairwise")
    for _, row in pw.iterrows():
        b, a = row["Comparison"].split(" - ")
        if posthoc == "tukey":
            for col, q in (("Difference", "diff"), ("Lower", "lwr"), ("Upper", "upr"), ("p-value (adj.)", "p adj")):
                add("compare", "penguins", f"tukey {b}-{a} {q}", row[col])
        else:
            add("compare", "penguins", f"games-howell {b}-{a} lwr", row["Lower"]); add("compare", "penguins", f"games-howell {b}-{a} p", row["p-value (adj.)"])
    n = "anova" if posthoc == "tukey" else "welch anova"
    add("compare", "penguins", f"{n} F", t.statistic); add("compare", "penguins", f"{n} p", t.p_value); add("compare", "penguins", "eta2", t.effect)
add("compare", "penguins", "levene W", r.values["levene"]); add("compare", "penguins", "levene p", r.values["levene_p"])
for _, row in r.table("assumptions").iterrows():
    add("compare", "penguins", f"shapiro W {row['species']}", row["Shapiro-Wilk W"]); add("compare", "penguins", f"shapiro p {row['species']}", row["p-value"])
r = eda.stats.compare(p, "body_mass", "species", test="rank"); t = r.values["result"]; pw = r.table("pairwise")
add("compare", "penguins", "kruskal H", t.statistic); add("compare", "penguins", "kruskal p", t.p_value); add("compare", "penguins", "epsilon2", t.effect)
for _, row in pw.iterrows():
    b, a = row["Comparison"].split(" - ")
    add("compare", "penguins", f"rank shift {b}-{a}", row["Difference"])
    add("compare", "penguins", f"rank interval {b}-{a} lwr", row["Lower"]); add("compare", "penguins", f"rank interval {b}-{a} upr", row["Upper"])
add("compare", "penguins", "rank holm p", pw["p-value (adj.)"])
g = rd("toothgrowth"); t = eda.stats.compare(g, "len", "supp").values["result"]
add("compare", "toothgrowth", "welch t", t.statistic); add("compare", "toothgrowth", "welch p", t.p_value); add("compare", "toothgrowth", "cohen d", t.effect)
t = eda.stats.compare(g, "len", "supp", test="rank").values["result"]
add("compare", "toothgrowth", "mann-whitney U", t.statistic); add("compare", "toothgrowth", "mann-whitney p", t.p_value)
add("compare", "toothgrowth", "rank-biserial", t.effect)
t = eda.stats.compare(g, "len", "supp", equal_var=True).values["result"]; add("compare", "toothgrowth", "student t", t.statistic); add("compare", "toothgrowth", "student p", t.p_value)
r = eda.stats.paired(rd("sleep"), "extra", "group", "ID", levels=(2, 1)); t = r.table("summary").iloc[0]
for q, v in (("difference", t["Difference"]), ("lwr", t["Lower"]), ("upr", t["Upper"]), ("p", r.values["p_value"]), ("dz", t["Effect size dz"])): add("paired", "sleep", f"paired t {q}", v)
h = rd("haireye")
for a, b in (("Hair", "Eye"), ("Sex", "Hair")):
    t = eda.stats.association(h, a, b).values["result"]
    for q, v in (("chi2", t.statistic), ("p", t.p_value), ("cramer V", t.effect)): add("association", "haireye", f"{q} {a}x{b}", v)
t = eda.stats.association(h[h.Eye.isin(["Brown", "Blue"])], "Sex", "Eye").values["result"]
add("association", "haireye", "chi2 2x2", t.statistic); add("association", "haireye", "p 2x2", t.p_value)
cols = ["bill_len", "bill_dep", "flipper_len", "body_mass"]
for m in ("pearson", "spearman", "kendall"):
    r = eda.stats.correlations(p, cols, method=m); R, P = r.table("r"), r.table("p")
    R = R.set_index(R.columns[0]) if R.columns[0] not in cols else R; P = P.set_index(P.columns[0]) if P.columns[0] not in cols else P
    for i, a in enumerate(cols):
        for b in cols[i + 1:]: add("correlations", "penguins", f"{m} r {a} {b}", R.loc[a, b]); add("correlations", "penguins", f"{m} p {a} {b}", P.loc[a, b])
i = rd("iris"); ic = list(i.columns[:4])
for std in (True, False):
    r = eda.stats.pca(i, ic, standardize=std); n = "scaled" if std else "unscaled"
    add("pca", "iris", f"{n} eigenvalue", r.table("variance")["Eigenvalue"]); add("pca", "iris", f"{n} |PC1 score|", r.table("scores")["PC1"].abs()[:5])
    add("pca", "iris", f"{n} |loading|", r.table("loadings")[["PC1", "PC2", "PC3", "PC4"]].abs().to_numpy().T.ravel())
x = p[["body_mass"]].dropna() / 1000
f = eda.stats.fit_distribution(x, "body_mass", fix_loc=True).table().set_index("Distribution")
for n in ("Normal", "Log-normal", "Gamma", "Weibull", "Exponential"): add("fit_distribution", "penguins", f"AIC {n}", f.loc[n, "AIC"])
for n in ("Normal", "Gamma"): add("fit_distribution", "penguins", f"KS D {n}", f.loc[n, "KS D"])
f = eda.stats.fit_distribution(rd("quine"), "Days", discrete=True).table().set_index("Distribution")
for n in f.index:
    if n == "Poisson" or n.lower().startswith("negative"): add("fit_distribution", "quine", "AIC Poisson" if n == "Poisson" else "AIC Negative binomial", f.loc[n, "AIC"])
c = rd("co2"); r = eda.ts.decompose(c, date="date"); k = r.table("components"); cg = r.table("correlogram")
add("decompose", "co2", "trend", k["trend"].iloc[[6, 99, 299, 461]]); add("decompose", "co2", "seasonal", k["seasonal"].iloc[:12])
add("decompose", "co2", "acf lag", cg["ACF"].iloc[1:25]); add("decompose", "co2", "pacf lag", cg["PACF"].iloc[1:25])
r = eda.ts.trend(c, date="date", trends=("linear", "quadratic", "lowess")); s = r.table().iloc[0]
add("trend", "co2", "slope per day", s["Slope per day"]); add("trend", "co2", "R2 linear", s["R² (linear)"]); add("trend", "co2", "R2 quadratic", s["R² (quadratic)"])
add("trend", "co2", "lowess", r.values["fits"]["co2"]["lowess"].iloc[[0, 99, 233, 467]])
add("trend", "nottem", "slope p", eda.ts.trend(rd("nottem"), date="date").table().iloc[0]["p-value (slope)"])
for n in ("airpassengers", "co2"):
    for m in ("ets", "sarima"):
        f = eda.ts.forecast(rd(n), date="date", method=m, horizon=12).table().tail(12)
        add("forecast", n, f"{m} mean", f["forecast"]); add("forecast", n, f"{m} lower", f["lower"])

ref = pd.read_csv(f"{results}/numerical_reference.csv")
ref["edalens"] = [got.get(k, np.nan) for k in zip(ref.func, ref.data, ref.quantity)]
ref["abs_diff"] = (ref.edalens - ref.reference).abs()
ref["rel_diff"] = ref.abs_diff / ref.reference.abs().clip(lower=1e-300)
ref["group"] = ref.quantity.str.replace(r"\[\d+\]", "", regex=True)
ref.to_csv(f"{results}/numerical_vs_r.csv", index=False)
print("missing:", ref[ref.edalens.isna()].quantity.tolist())

# Direct calls to the libraries EDALens wraps: these check the wrapper, not the method.
rows = []
def direct(func, what, a, b):
    a, b = np.asarray(a, float), np.asarray(b, float); d = np.nanmax(np.abs(a - b))
    rows.append(dict(func=func, compared=what, values=a.size, max_abs_diff=d, max_rel_diff=np.nanmax(np.abs(a - b) / np.maximum(np.abs(b), 1e-300))))
from prophet import Prophet
from sklearn.ensemble import IsolationForest
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.seasonal import seasonal_decompose
for n in ("airpassengers", "co2"):
    d = rd(n); y = pd.Series(d[d.columns[1]].astype(float).to_numpy(), pd.DatetimeIndex(d.date, freq="MS"))
    f = lambda m: eda.ts.forecast(d, date="date", method=m, horizon=12).table().tail(12)["forecast"]
    direct("forecast", f"ets, {n}: statsmodels ETSModel", f("ets"), ETSModel(y, error="add", trend="add", damped_trend=True, seasonal="add", seasonal_periods=12).fit(disp=False).forecast(12))
    direct("forecast", f"sarima, {n}: statsmodels SARIMAX", f("sarima"), SARIMAX(y, order=(1, 1, 1), seasonal_order=(1, 1, 1, 12), enforce_stationarity=False, enforce_invertibility=False).fit(disp=False).forecast(12))
    m = Prophet().fit(pd.DataFrame(dict(ds=y.index, y=y.to_numpy()))); direct("forecast", f"prophet, {n}: Prophet", f("prophet"), m.predict(m.make_future_dataframe(12, freq="MS")).yhat.tail(12))
    direct("decompose", f"{n}: statsmodels seasonal_decompose", eda.ts.decompose(d, date="date").table("components")["trend"], seasonal_decompose(y, period=12).trend)
pd.DataFrame(rows).to_csv(f"{results}/numerical_vs_wrapped.csv", index=False)
pd.set_option("display.width", 200, "display.max_rows", 300, "display.max_colwidth", 60)
agg = ref.groupby(["func", "data", "group", "method"], sort=False).agg(n=("abs_diff", "size"), max_abs=("abs_diff", "max"), max_rel=("rel_diff", "max")).reset_index()
print(agg[agg.max_rel > 1e-6].to_string()); print(len(agg[agg.max_rel <= 1e-6]), "groups agree within 1e-6 relative"); print(pd.DataFrame(rows).to_string())
print("edalens", version("edalens"))
