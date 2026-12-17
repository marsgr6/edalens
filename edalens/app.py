import os

import streamlit as st

from edalens.utils import keep
from edalens.utils.data_processing import load_preset_data
from edalens.utils.modules import MODULE_ENV, MODULES, module_base, module_name, module_plots, module_title
from edalens.utils.ui import export_settings, show_error, sidebar_menu

# Set (e.g. by the tests) to let errors through as tracebacks instead of a summary.
RAISE_ERRORS_ENV = "EDALENS_RAISE_ERRORS"
PAGES = ["Load data", "Missing Data Imputation", "Statistics", "Visualization", "Time Series", "Report", "About"]
ICONS = {
    "Load data": "house", "Missing Data Imputation": "gear", "Statistics": "calculator",
    "Visualization": "bar-chart", "Time Series": "clock", "Report": "journal-richtext", "About": "info-circle",
}


def current_module():
    """The module to show (None: the whole app): a ?module= URL parameter, else EDALENS_MODULE."""
    for value in (st.query_params.get("module"), os.environ.get(MODULE_ENV)):
        if value:
            try:
                return module_name(value)
            except ValueError as error:
                st.error(str(error))
                st.stop()
    return None


def show_page(selected, plots=None):
    if selected == "Load data":
        from edalens.views.home import home
        home()
    elif selected == "Missing Data Imputation":
        from edalens.views.missing_data import missing_data_imputation
        missing_data_imputation()
    elif selected == "Statistics":
        from edalens.views.statistics import statistics
        statistics()
    elif selected == "Visualization":
        from edalens.views.visualization import visualization
        visualization(plots=plots)
    elif selected == "Time Series":
        from edalens.views.time_series import time_series_analysis
        time_series_analysis()
    elif selected == "Report":
        from edalens.views.report import report_page
        report_page()
    elif selected == "About":
        from edalens.views.about import about
        about()


def sidebar_tools(selected):
    if selected in ("Statistics", "Visualization", "Time Series", "Report"):
        export_settings()
    from edalens.views.session import session_panel
    session_panel()


def main():
    """Run the app; an unexpected error shows a short summary instead of a traceback."""
    try:
        _main()
    except Exception as exc:  # Streamlit's stop and rerun are BaseExceptions and pass through.
        if os.environ.get(RAISE_ERRORS_ENV):
            raise
        show_error(exc)


def _main():
    module = current_module()
    base = module_base(module)
    title, pages = MODULES[base] if module else ("EDALens App", PAGES)
    label = module_title(module) or title
    st.set_page_config(layout="wide", page_title=f"EDALens · {label}" if module else title, page_icon="🚀")
    keep.start_run()  # Controls keep their choices while their page is not shown.
    published = st.query_params.get("report")
    if published:  # A link from "Publish link" on the Report page.
        from edalens.views.report import show_published
        show_published(published)
        return
    preset = load_preset_data(st.session_state) or st.session_state.get("preset_data_loaded")

    if base == "timeseries":
        # The Time Series sections are the main menu; the Report is its last entry.
        from edalens.views.time_series import time_series_analysis
        selected = time_series_analysis(title="EDALens · Time Series", extra_sections=("Report",),
                                        sidebar=lambda section: sidebar_tools("Time Series"), standalone=True)
        if selected == "Report":
            from edalens.views.report import report_page
            report_page()
        return

    with st.sidebar:
        # A module opened with data (show(df, module=...)) starts on its own page.
        start = pages.index(title) if module and preset else 0
        selected = sidebar_menu(
            f"EDALens · {label}" if module else "EDALens", pages, icons=[ICONS[p] for p in pages],
            menu_icon="cast", default=start,
        )
        sidebar_tools(selected)
    show_page(selected, plots=module_plots(module))


if __name__ == "__main__":
    main()
