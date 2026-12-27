#!/bin/bash
# Run every probe on the same data. Usage: run.sh DIR RESULTS   (R probes: set CMP_RLIB, a library with jmv and radiant)
set -u
HERE=$(cd "$(dirname "$0")" && pwd); DIR=$1; mkdir -p "$2"; OUT=$(cd "$2" && pwd); cd "$DIR"; export LC_ALL=en_US.UTF-8
"$DIR/edalens/bin/python" "$HERE/make_data.py" "$OUT/data.csv"; D=$OUT/data.csv
for t in dtale pygwalker mito edalens; do "$DIR/$t/bin/python" "$HERE/probes/${t}_probe.py" "$D" > "$OUT/$t.json" 2> "$DIR/$t.err" & done; wait
for t in ydata sweetviz autoviz lux; do "$DIR/$t/bin/python" "$HERE/probes/report_probe.py" $t "$D" > "$OUT/$t.json" 2> "$DIR/$t.err" & done; wait
if [ -n "${CMP_RLIB:-}" ]; then for t in jmv radiant; do Rscript "$HERE/probes/${t}_probe.R" "$D" > "$OUT/$t.txt" 2> "$DIR/$t.err" & done; wait; fi
for t in pygwalker dtale ydata sweetviz autoviz mito lux edalens; do echo "$t: $("$DIR/$t/bin/python" -m pip list 2>/dev/null | grep -E '^(pygwalker|dtale|ydata-profiling|sweetviz|autoviz|mitosheet|lux-api|edalens|pandas|numpy) ' | tr -s ' ' | tr '\n' ';')"; done > "$OUT/versions.txt"
