"""Figure 6: weekdays and weekends, and the New Year's Days that the anomaly detection flags (run from any folder).

Every value comes from EDALens: lineplot (a), stats.paired (b) and ts.anomalies (c, d); Matplotlib draws the panels.
The script stops if they differ from the results of ../case_study/quito_pm25.ipynb.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import edalens as eda

HERE = Path(__file__).resolve().parent
CASE = HERE.parent / "case_study"
MAIN, SHARE, END = "BELISARIO_pm25", 0.01, "2016-07-31"
known = pd.read_csv(CASE / "results/new_year.csv").query("share == @SHARE").set_index("station")
raw = pd.read_csv(CASE / "quito_pm25_wide.csv")
hourly = eda.ts.prepare(raw, date="Date_time", variables=list(known.index), dayfirst=True).raw.loc[:END]
days = hourly.resample("D").mean().where(hourly.resample("D").count() >= 18)

found = {}
for station in known.index:
    flagged = eda.ts.anomalies(days[[station]], variables=station, contamination=SHARE).table("flagged").index
    values = days[station].dropna()
    first = values[(values.index.month == 1) & (values.index.day == 1)]
    found[station] = (first, first.index.isin(flagged), flagged)
    counts = (len(flagged), len(first), int(first.index.isin(flagged).sum()))
    assert counts == tuple(known.loc[station, ["days_flagged", "new_years", "new_years_flagged"]]), (station, counts)

# (a) The mean of each hour, on weekdays and weekends.
clock = pd.DataFrame({"pm25": hourly[MAIN], "hour": hourly.index.hour,
                      "day": np.where(hourly.index.day_of_week < 5, "Weekday", "Weekend")}).dropna()
lines = {line.name: pd.Series(line.y, line.x) for line in eda.viz.lineplot(clock, x="hour", y="pm25", color="day").figure().data if line.name}
expected = pd.read_csv(CASE / "results/hour_by_day_type.csv", index_col=0)
assert set(lines) == set(expected) and all(np.allclose(lines[d].sort_index(), expected[d], atol=0.051) for d in lines)

# (b) The weekly differences of each station.
paired = eda.stats.paired(hourly.rename_axis("time").reset_index(), list(known.index), date="time", min_per_day=18).table("summary")
paired = paired.set_index("Variable").sort_values("Difference")
weekly = pd.read_csv(CASE / "results/weekly_difference.csv").query("zeros == 'kept'").set_index("station").loc[paired.index]
assert np.allclose(paired[["Difference", "Lower", "Upper"]], weekly[["difference", "low", "high"]], atol=0.0051)

name = lambda station: station[:-5].title()
RED, BLUE, GREY = "#c0392b", "#8fa9c4", "#d9dde2"
plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 8, "axes.titlelocation": "left"})
fig, ((hours, weeks), (top, low)) = plt.subplots(2, 2, figsize=(7.4, 5.2), width_ratios=[1, 1.05])
for day, color in (("Weekday", "#1f6f8b"), ("Weekend", "#e08a1e")):
    hours.plot(lines[day].sort_index(), "o-", color=color, ms=3, lw=1.3, label=day + "s")
hours.set(title="(a) Mean by hour, Belisario", xlabel="Hour of the day", ylabel="PM2.5 (µg/m³)", xticks=range(0, 24, 4), ylim=(0, None))
hours.legend(frameon=False)
weeks.errorbar(paired.Difference, [name(s) for s in paired.index], xerr=[paired.Difference - paired.Lower, paired.Upper - paired.Difference],
               fmt="o", color="#2b5c8a", capsize=3)
weeks.axvline(0, color="grey", lw=1)
weeks.set(title="(b) Weekdays minus weekends, by station", xlabel="Mean weekly difference (µg/m³)")

first, hit, flagged = found[MAIN]
top.plot(days.index, days[MAIN], color=BLUE, lw=0.6)
others = flagged.difference(first.index)
top.plot(others, days.loc[others, MAIN], "o", mfc="none", mec=RED, ms=4, mew=0.8, label="Other flagged day")
top.plot(first.index[hit], first[hit], "D", color=RED, ms=5, label="1 January, flagged")
top.plot(first.index[~hit], first[~hit], "D", mfc="white", mec="black", ms=5, label="1 January, not flagged")
top.set(title="(c) Daily means, Belisario", ylabel="PM2.5 (µg/m³)", ylim=(0, top.get_ylim()[1] * 1.3))
top.set_xticks([pd.Timestamp(f"{y}-01-01") for y in range(2008, 2018, 2)], range(2008, 2018, 2))
top.legend(frameon=False, loc="upper right", fontsize=7, handletextpad=0.2)

years = range(days.index[0].year, days.index[-1].year + 1)
order = [MAIN, *(s for s in known.index if s != MAIN)]
for y, station in enumerate(order):
    first, hit, _ = found[station]
    by_year = {d.year: (v, h) for d, v, h in zip(first.index, first, hit)}
    for x, year in enumerate(years):
        value, is_hit = by_year.get(year, (None, False))
        color = RED if is_hit else GREY if value is not None else "white"
        low.add_patch(plt.Rectangle((x - 0.47, y - 0.44), 0.94, 0.88, color=color, lw=0))
        low.text(x, y, "–" if value is None else f"{value:.0f}", ha="center", va="center", color="white" if is_hit else "black", fontsize=7)
low.set(xlim=(-0.5, len(years) - 0.5), ylim=(len(order) - 0.5, -0.5))
low.set_xticks(range(len(years)), years, fontsize=7)
low.set_yticks(range(len(order)), [f"{name(s)} ({known.new_years_flagged[s]} of {known.new_years[s]})" for s in order])
low.tick_params(length=0); low.spines[:].set_visible(False)
low.set_title("(d) Mean on 1 January (µg/m³); red, flagged")
fig.tight_layout(); fig.savefig(HERE / "weekend_new_year.pdf", metadata={"CreationDate": None})
table = pd.concat([pd.DataFrame(dict(station=s, year=f.index.year, mean=f.to_numpy(), flagged=h)) for s, (f, h, _) in found.items()])
table.round(2).to_csv(HERE.parent / "results/new_year_days.csv", index=False)
