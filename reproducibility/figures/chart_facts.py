"""The numbers the text gives about figures 4 and 5, and about the penguins -> results/chart_facts.csv."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import edalens as eda

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from app_charts import QUITO, penguins, quito  # noqa: E402

facts = {}
p = penguins(); L, D = "bill_length_mm", "bill_depth_mm"
facts["penguins"] = len(p)
facts["corr_all"] = p[L].corr(p[D])
within = p.groupby("species")[[L, D]].apply(lambda g: g[L].corr(g[D]))
facts["corr_within_low"], facts["corr_within_high"] = within.min(), within.max()

# The heatmap's first split of the animals, as the app clusters them, against the species it was not told.
from scipy.cluster.hierarchy import fcluster  # noqa: E402

from edalens.utils.plot_utils import cluster_tree, scale_columns  # noqa: E402

two = fcluster(cluster_tree(scale_columns(p.select_dtypes("number"), "Z-score").to_numpy(), method="average"), 2, "maxclust")
print(pd.crosstab(two, p["species"]))
side = two == pd.Series(two)[p["species"] == "Gentoo"].mode()[0]
facts["gentoo"], facts["split_gentoo"], facts["split_others"] = int((p.species == "Gentoo").sum()), int((side & (p.species == "Gentoo")).sum()), int((side & (p.species != "Gentoo")).sum())

# Body mass by species, as on the Statistics page.
mass = eda.stats.compare(p, value="body_mass_g", group="species", posthoc="games-howell"); result = mass.values["result"]
print(mass.values["sentence"]); assert result.test == "Welch's ANOVA" and result.p_value < 0.001
facts["mass_statistic"], facts["mass_eta2"] = result.statistic, result.effect
for row in mass.table("pairwise").itertuples(index=False):
    key = "mass_" + row.Comparison.lower().replace(" - ", "_")
    facts[key], facts[key + "_low"], facts[key + "_high"], facts[key + "_significant"] = row.Difference, row.Lower, row.Upper, row.Significant

raw = pd.read_csv(QUITO)
def monthly(col):
    return eda.ts.prepare(quito(), date="Date_time", variables=[col], freq="monthly")
def weekly(col):
    return eda.ts.prepare(raw, date="Date_time", variables=[col], freq="weekly", dayfirst=True)
a = eda.ts.anomalies(weekly("BELISARIO_pm25"))
facts["weeks"] = int(a.values["flags"]["BELISARIO_pm25"].size); facts["weeks_flagged"] = a.values["counts"]["BELISARIO_pm25"]
t = eda.ts.trend(monthly("BELISARIO_pm25"), trends=("linear", "lowess")).tables["summary"].iloc[0]
print(t)
facts["trend_slope_year"] = t["Slope per year"]; facts["trend_r2"] = t["R² (linear)"]; facts["trend_p"] = t["p-value (slope)"]
y = monthly("BELISARIO_pm25").data["BELISARIO_pm25"].dropna(); line = np.polyval(np.polyfit(np.arange(len(y)), y, 1), np.arange(len(y)))
facts["trend_residual_autocorr"] = pd.Series(np.asarray(y) - line).autocorr(1)
c = eda.ts.changepoints(weekly("CARAPUNGO_pm25"), yearly=True); found = c.tables["changepoints"]
print(found)
frame = weekly("CARAPUNGO_pm25").data["CARAPUNGO_pm25"]; frame = frame[frame.first_valid_index():frame.last_valid_index()]
facts["changepoint_candidates"] = min(50, max(5, len(frame) // 10)); facts["changepoints"] = len(found)
x = raw.set_index(pd.to_datetime(raw["Date_time"], dayfirst=True))["CARAPUNGO_pm25"].sort_index()
w = x.resample("W").agg(["mean", "count"]); top = w["mean"].idxmax(); print("Highest week", top, w.loc[top].to_dict(), w["mean"].nlargest(3).to_dict())
facts["top_week_mean"], facts["top_week_hours"], facts["top_week_end"] = w.loc[top, "mean"], int(w.loc[top, "count"]), str(top.date())
f = eda.ts.forecast(monthly("BELISARIO_pm25"), method="ets", horizon=12)
fr = next(iter(f.tables.values())); fut = fr[fr["forecast"].notna()]; print(f.values["details"])
facts["forecast_months"] = len(fut); facts["forecast_half_width"] = ((fut.upper - fut.lower) / 2).mean()
by_hour = quito().set_index("Date_time")["BELISARIO_pm25"]; by_hour = by_hour.groupby([by_hour.index.year, by_hour.index.hour]).mean().unstack()
print(by_hour.idxmax(axis=1).to_dict()); facts["years"], facts["years_peak_8"] = len(by_hour), int((by_hour.idxmax(axis=1) == 8).sum())
h = raw.set_index(pd.to_datetime(raw["Date_time"], dayfirst=True))["EL CAMAL_pm25"].sort_index()
facts["camal_last"] = str(h.last_valid_index().date())
g = p[p.species == "Gentoo"].groupby("sex")[L].max(); facts["gentoo_female_max"], facts["gentoo_male_max"] = g["Female"], g["Male"]
m = p.groupby(["species", "sex"])[L].median().unstack(); gap = m["Male"] - m["Female"]  # The violins.
facts["male_longer_low"], facts["male_longer_high"] = gap.min(), gap.max()
facts["edalens"] = eda.__version__
pd.Series(facts, name="value").rename_axis("fact").to_csv(HERE.parent / "results/chart_facts.csv"); print(pd.Series(facts))
