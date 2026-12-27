"""Rebuild the wide PM2.5 file from the hourly table of the author's tidying exercise and compare every value.

The table, data/csv_quito/03pm25ugm3.csv in marsgr6/EN-online, has one row per station and hour.
The exercise (data_tidying.ipynb) makes it from the city's Excel file. Nothing is saved but the result.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
COMMIT = "b05929a9075448daf95eeec59838732f57b0d622"
URL = f"https://raw.githubusercontent.com/marsgr6/EN-online/{COMMIT}/data/csv_quito/03pm25ugm3.csv"


def main():
    long = pd.read_csv(URL)
    station, when, value = long.columns[:3]
    long[when] = pd.to_datetime(long[when], dayfirst=True)
    repeated = int(long.duplicated([station, when]).sum())
    source = long.drop_duplicates([station, when]).pivot(index=when, columns=station, values=value)

    wide = pd.read_csv(HERE / "quito_pm25_wide.csv", index_col=0)
    wide.index = pd.to_datetime(wide.index, dayfirst=True)
    wide.columns = [c.removesuffix("_pm25") for c in wide.columns]

    hours = wide.index.intersection(source.index)
    stations = [c for c in wide.columns if c in source.columns]
    a, b = wide.loc[hours, stations], source.loc[hours, stations]
    same = np.isclose(a, b, rtol=0, atol=1e-9, equal_nan=True)
    result = {
        "commit": COMMIT,
        "source_rows": len(long),
        "source_repeated_rows": repeated,
        "hours_wide": len(wide),
        "hours_source": len(source),
        "hours_in_both": len(hours),
        "stations_only_in_wide": sorted(set(wide.columns) - set(source.columns)),
        "stations_only_in_source": sorted(set(source.columns) - set(wide.columns)),
        "values_compared": int(same.size),
        "values_equal_or_both_missing": int(same.sum()),
        "measurements_wide": int(wide.notna().sum().sum()),
        "measurements_source": int(source.notna().sum().sum()),
        "differences_by_station": {s: int(n) for s, n in zip(stations, (~same).sum(axis=0)) if n},
        "first_hour": str(wide.index.min()),
        "last_hour": str(wide.index.max()),
    }
    (HERE / "results" / "source_comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
