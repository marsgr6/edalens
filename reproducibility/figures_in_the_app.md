# How to rebuild Figures 4 to 6 in the app

These steps use EDALens 0.6.5. Options that are not mentioned keep their defaults.

```bash
pip install "edalens==0.6.5"
edalens
```

The data:

- Penguins: <https://raw.githubusercontent.com/marsgr6/r-scripts/1a203db981bc508a918b1f01aff297cfdf30bb85/data/viz_data/Penguins.csv>
- PM2.5 in Quito: <https://raw.githubusercontent.com/marsgr6/r-scripts/a462dbb3142e6b215bf2f0393ffe056eacd39357/data/quito_pm25_wide.csv>

To load a file, open **Load data**, paste its link and click **Load from GitHub**. Loading it again undoes every cleaning step.
**Prepare PDF**, under each chart, saves it. For the paper, the page size was changed, the titles were removed and some legends were moved or shortened,
so the charts in the app look slightly different. Their values are the same.

## Figure 4: penguins

Load the penguins. In **Missing Data Imputation**, click **Remove Rows with Any Missing Values** (333 rows remain).

| Figure | Page | Options |
|---|---|---|
| 4a | Visualization, scatter | X `bill_length_mm`, Y `bill_depth_mm`, Color `species`; Fit Methods: Polynomial (degree 1) |
| 4b | Visualization, boxes | X `sex`, Y `bill_length_mm`, Color `species`; Plot Type: violin; Overlay Swarm on |
| 4c | Statistics, PCA | Color by `species`: the second chart |
| 4d | Visualization, heatmap | click **Values** (z-scores, Euclidean distance, average linkage) |

## Before Figures 5 and 6: dates

Load the Quito file. In **Load data**, under Data Cleaning:

1. **Parse a column as dates:** `Date_time`, with **Day first** on. Click **Parse dates**.
2. **Filter rows:** `Date_time`, until **31 July 2016**. Click **Apply filter**: 75,240 of 76,272 rows are kept.

Make Figure 6a last, because its step 1 turns the dates back into text.

## Figure 5: Belisario

Open **Time Series** and choose `BELISARIO_pm25`.

| Figure | Section | Frequency | Other options |
|---|---|---|---|
| 5a | Heatmap Profiles | None | Select Profile Type: Hourly |
| 5b | Trend Analysis | Monthly, Mean | Trends: Linear, LOWESS (span 0.3) |
| 5c | Forecasting | Monthly, Mean | Model: Holt-Winters (ETS); Forecast horizon: 12 |

## Figure 6b: weekdays and weekends

**Statistics → Compare groups → Weekdays and weekends**

- Numeric columns: every station except `GUAMANI_pm25`, which has only 16 values
- Values needed per day: **18**
- Weeks per block: 4. Confidence: 95%

The first chart is the figure; the paper draws the same numbers with Matplotlib.

| Station | Weeks | Difference (µg/m³) | 95% interval |
|---|---|---|---|
| El Camal | 334 | 3.37 | 2.73 to 3.96 |
| Belisario | 424 | 3.29 | 2.87 to 3.71 |
| Centro | 428 | 2.70 | 2.24 to 3.16 |
| Cotocollao | 422 | 2.33 | 1.90 to 2.76 |
| Carapungo | 416 | 2.13 | 1.69 to 2.61 |
| Los Chillos | 130 | 1.28 | 0.71 to 1.91 |

## Figures 6c and 6d: New Year's Days

**Time Series → Anomaly Detection**, one station at a time: frequency Daily, Mean; Contamination 0.01. Open **Show the … flagged dates** and look for 1 January.

For all the stations at once (6d), turn on **Use multiple variables**, select the six stations and keep the other options. In the table of flagged dates, the column
**Anomalous in** names the stations flagged on each day: look for 1 January of each year.

The app does not leave out days with few hours of data, as the paper does (at least 18 hours), so the flagged days differ slightly.

| Station | Flagged days, app | Flagged days, paper | New Year's Days, app | New Year's Days, paper |
|---|---|---|---|---|
| Belisario | 31 | 31 | 5 | 5 |
| Carapungo | 31 | 31 | 8 (2012 is added) | 7 |
| Centro | 31 | 31 | 7 | 7 |
| Cotocollao | 32 | 30 | 9 | 9 |
| El Camal | 25 | 24 | 7 | 7 |
| Los Chillos | 10 | 10 | 2 | 2 |

The app has no chart like those in the paper. To get its exact values, use `capsule/figures.ipynb`, or `case_study/quito_pm25.ipynb` and `figures/weekend_new_year.py`.

## Figure 6a: mean by hour

In **Load data**:

1. **Date Feature Engineering:** `Date_time`. Click **Parse Date and Create Features**, which adds `Hour` and `DayOfWeek` (0 is Monday).
2. **Bin a numeric column:** `DayOfWeek`, 3 bins, equal-width. Click **Create bins**.
3. **Recode values of a category:** `DayOfWeek_bin`. Change `(-0.006, 2.0]` and `(2.0, 4.0]` to `Weekday`, and `(4.0, 6.0]` to `Weekend`. Click **Apply recoding**.

In **Visualization**: lineplot, X `Hour`, Y `BELISARIO_pm25`, Color `DayOfWeek_bin`. At 08:00 the means are 31.2 (weekdays) and 20.4 (weekends).

## How this was checked

`figures/app_charts.py` makes Figures 4 and 5 with these options in the app. `case_study/app_routes.py` follows the steps of Figure 6 in the app and
compares them with the notebook. It recodes with the control of the app's browser mode, not with the table that the desktop app shows.
