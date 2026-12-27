"""3.3 Browser mode: LiteProphet (NumPy) against Prophet on public series.

Prophet's point forecast is repeatable; its intervals are simulated, so Prophet is also run with
two seeds to show how much of the interval difference is chance. Run on CPython, not in a browser.
Usage: python prophet_lite.py DATA_DIR RESULTS_DIR
"""
import logging, sys, time, warnings
warnings.filterwarnings("ignore"); logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
import numpy as np, pandas as pd
from prophet import Prophet
from edalens.utils.prophet_lite import LiteProphet

data, results = sys.argv[1:3]; rows, cps = [], []
def run(cls, train, n, freq, seed=0, **kw):
    np.random.seed(seed); t = time.perf_counter(); m = cls(interval_width=0.95, **kw).fit(train)
    return m, m.predict(m.make_future_dataframe(n, freq=freq)).reset_index(drop=True), time.perf_counter() - t
mape = lambda y, f: 100 * np.mean(np.abs(np.asarray(f) - np.asarray(y)) / np.abs(np.asarray(y)))
for name, col, freq, n in (("co2", "co2", "MS", 24), ("airpassengers", "passengers", "MS", 24), ("nottem", "temp", "MS", 24), ("lungdeaths", "male", "MS", 12), ("airquality", "temp", "D", 21)):
    d = pd.read_csv(f"{data}/{name}.csv"); d = pd.DataFrame({"ds": pd.to_datetime(d.date), "y": d[col].astype(float)}); train, test = d[:-n], d[-n:]
    m, a, ta = run(Prophet, train, n, freq); _, a2, _ = run(Prophet, train, n, freq, seed=1); l, b, tb = run(LiteProphet, train, n, freq); sd = train.y.std(); h = len(train)
    width = lambda f: (f.yhat_upper - f.yhat_lower)[h:].mean()
    gap = (a.yhat - b.yhat).abs()
    rows.append(dict(series=name, variable=col, train=h, horizon=n, seasonalities="+".join(sorted(m.seasonalities)), lite_seasonalities="+".join(sorted(l.seasonalities)),
      fitted_mean_diff_pct_sd=100 * gap[:h].mean() / sd, forecast_mean_diff_pct_sd=100 * gap[h:].mean() / sd, forecast_max_diff_pct_sd=100 * gap[h:].max() / sd, forecast_max_diff_pct_value=100 * (gap[h:] / a.yhat[h:].abs()).max(),
      prophet_mape=mape(test.y, a.yhat[h:]), lite_mape=mape(test.y, b.yhat[h:]), interval_width_ratio=width(b) / width(a), prophet_seed_width_ratio=width(a2) / width(a),
      prophet_coverage=100 * np.mean((test.y.values >= a.yhat_lower[h:]) & (test.y.values <= a.yhat_upper[h:])), lite_coverage=100 * np.mean((test.y.values >= b.yhat_lower[h:]) & (test.y.values <= b.yhat_upper[h:])), prophet_s=ta, lite_s=tb))
    # The changepoint tool's own settings: do both pick the same five dates?
    kw = dict(yearly_seasonality=False, weekly_seasonality=False, daily_seasonality=False, n_changepoints=min(50, max(5, len(d) // 10)), changepoint_range=0.95, changepoint_prior_scale=0.15)
    top = {}
    for label, cls in (("prophet", Prophet), ("lite", LiteProphet)):
        c = cls(**kw).fit(d); delta = np.abs(np.array(c.params["delta"]).mean(axis=0)); top[label] = set(pd.to_datetime(c.changepoints.iloc[np.argsort(delta)[::-1][:5]]))
    step = (d.ds.iloc[-1] - d.ds.iloc[0]) / kw["n_changepoints"] * 0.95
    near = sum(min(abs(x - y) for y in top["prophet"]) <= step * 1.01 for x in top["lite"])
    cps.append(dict(series=name, candidates=kw["n_changepoints"], top5_same=len(top["prophet"] & top["lite"]), top5_same_or_next=near))
r = pd.DataFrame(rows); r.to_csv(f"{results}/prophet_lite.csv", index=False); pd.DataFrame(cps).to_csv(f"{results}/prophet_lite_changepoints.csv", index=False)
print(r.round(2).T.to_string()); print(pd.DataFrame(cps).to_string())
