"""Use the EDALens app as a person would: open sections of the Time Series page with the Quito
file, set options, click "Add to report", and save the report and its Python script.

Usage: python app_report.py CSV OUT_DIR
The app runs headless, through Streamlit's own test driver (AppTest).
"""
import shutil
import sys
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

import edalens.views.time_series  # noqa: F401  (loaded before the platform is changed below)

def page():
    from edalens.views.time_series import time_series_analysis
    time_series_analysis()

STATION = "BELISARIO_pm25"
# Section -> options to change from their defaults.
STEPS = [
    ("Time Series Visualization", {"Select summarization frequency": "Daily"}),
    ("Temporal Profiles", {"Plot type": "Lineplot"}),
    ("Heatmap Profiles", {"Select Profile Type": "Hourly"}),
    ("Calendar Heatmap", {}),
    ("Anomaly Detection", {"Select summarization frequency": "Daily", "Contamination": 0.01}),
]

def widget(app, label):
    for kind in ("selectbox", "radio", "slider", "number_input", "checkbox"):
        for w in app.get(kind):
            if w.label == label and not w.disabled:
                return w
    raise LookupError(f"No control named {label!r}")

def main(csv, out):
    csv = Path(csv); frame = pd.read_csv(csv)
    sys.platform = "emscripten"  # The page then shows its menu as a radio, which AppTest can use.
    app = AppTest.from_function(page, default_timeout=300)
    app.session_state["filtered_df"] = frame
    app.session_state["raw_df"] = frame
    app.session_state["last_uploaded_file"] = csv.name
    app.session_state["operations"] = []
    app.session_state["data_loaded"] = True
    app.session_state["data_version"] = 1
    app.run()
    for section, options in STEPS:
        app.sidebar.radio[0].set_value(section).run()
        for label, value in {"Select a variable to analyze": STATION, **options}.items():
            w = widget(app, label)
            if w.value != value:
                w.set_value(value).run()
        assert not app.exception, (section, app.exception[0].message)
        [b for b in app.button if b.label.endswith("Add to report")][0].click().run()
        assert not app.exception, (section, app.exception[0].message)
    report = app.session_state["report"]
    assert len(report.items) == len(STEPS)
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    report.save(out / "from_app.json")
    # The script as the Report page gives it, plus one line to save what it rebuilt.
    (out / "report.py").write_text(report.to_python("report") + '\nreport.save("from_code.json")\n')
    shutil.copy(csv, out)  # The script reads the file that was uploaded.

if __name__ == "__main__":
    main(*sys.argv[1:3])
