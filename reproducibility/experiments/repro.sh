#!/bin/bash
# 3.2 App to code. Usage: repro.sh PYTHON DATA_DIR WORK_DIR (new) RESULTS_DIR
set -u
HERE=$(cd "$(dirname "$0")" && pwd); PY=$1; DATA=$(cd "$2" && pwd); mkdir -p "$3" "$4"; W=$(cd "$3" && pwd); R=$(cd "$4" && pwd); cd "$W"
export OMP_NUM_THREADS=1 HERE PY DATA W
one() { IFS='|' read -r page section data clean <<< "$1"; d="$W/$(echo "$page $section" | tr -c 'A-Za-z0-9\n' '_')__$data${clean:+_$clean}"
  "$PY" "$HERE/repro_collect.py" "$page" "$section" "$DATA/$data.csv" "$d" $clean 2> "$d.err"; [ -f "$d/cases.json" ] || echo "FAILED $1"; }
run() { d=$(dirname "$1"); b=$(basename "$1" .py); cd "$d" && "$PY" "$HERE/repro_run.py" "$b.py" "$b" 2> "$b.err" > /dev/null; }
export -f one run
{ for c in "" "|clean"; do  # As loaded, and after the cleaning steps.
  for s in Summary "Compare groups" Correlations Outliers PCA Distributions; do echo "statistics|$s|penguins$c"; done
  for p in bars boxes lineplot histogram "density 1" "density 2" scatter catplot missingno correlation clustermap pairplot regression heatmap ridges candlestick waterfall; do echo "visualization|$p|penguins$c"; done; done
  echo "statistics|Compare groups: paired|sleep"; echo "statistics|Compare groups: weekdays|airquality"
  for s in "Time Series Visualization" "Decomposition & ACF/PACF" "Anomaly Detection" "Temporal Profiles" "Calendar Heatmap" "Heatmap Profiles" Forecasting "Changepoint Analysis" "Trend Analysis"; do for d in lungdeaths airquality; do echo "timeseries|$s|$d"; done; done
} | tr '\n' '\0' | xargs -0 -n1 -P6 bash -c 'one "$0"'
find "$W" -name '*.py' -print0 | xargs -0 -n1 -P8 bash -c 'run "$0"'
"$PY" "$HERE/repro_compare.py" "$W" "$R"
