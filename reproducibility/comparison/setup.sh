#!/bin/bash
# Install each tool in its own environment, as tested on 2026-12-23.
# Usage: setup.sh DIR [PYTHON312] [PYTHON310]   (Lux needs the older Python and pandas)
set -eu
DIR=$1; PY=${2:-python3.12}; PY310=${3:-python3.10}; mkdir -p "$DIR"
make_env() { n=$1; py=$2; shift 2; "$py" -m venv "$DIR/$n"; "$DIR/$n/bin/python" -m pip install -q "$@" 2>"$DIR/$n.log" || { echo "$n failed, see $DIR/$n.log"; return 1; }; }
make_env pygwalker "$PY" pygwalker==0.5.0.5 & make_env dtale "$PY" dtale==3.23.0 &
make_env sweetviz "$PY" sweetviz==2.3.3 & make_env mito "$PY" mitosheet==0.2.69 & wait
# setuptools<81: these import pkg_resources, which newer versions no longer have.
make_env ydata "$PY" ydata-profiling==4.18.4 "setuptools<81" &
make_env autoviz "$PY" autoviz==0.1.905 "setuptools<81" ipython "pandas<3" &
make_env lux "$PY310" lux-api==0.5.1 "pandas<1.5" "numpy<1.24" "setuptools<81" &
make_env edalens "$PY" edalens==0.5.9 & wait
