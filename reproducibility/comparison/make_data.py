"""Write the small dataset every probe uses (fixed seed; no real data)."""
import sys
import numpy as np, pandas as pd

rng = np.random.default_rng(20261223)
n = 240
group = np.repeat(["A", "B", "C"], n // 3)
value = rng.normal(np.select([group == "A", group == "B"], [10.0, 11.0], 12.5), 2.0)
date = pd.date_range("2024-01-01", periods=n, freq="D")
series = 20 + 0.02 * np.arange(n) + 3 * np.sin(2 * np.pi * np.arange(n) / 7) + rng.normal(0, 0.5, n)
pd.DataFrame({"date": date, "group": group, "score": value.round(4), "series": series.round(4)}).to_csv(sys.argv[1], index=False)
