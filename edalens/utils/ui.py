"""Small UI helpers shared by the app's pages."""

import sys
from typing import Optional, Sequence

import re
from pathlib import Path
import streamlit as st

from edalens.utils.export import CONTEXTS, DEFAULT_CONTEXT, ExportError, figure_pdf
from edalens.utils.report import Report

# Formats the chart toolbar's camera button can save (Plotly.js, in the browser).
IMAGE_FORMATS = ("png", "svg", "jpeg", "webp")
IMAGE_FORMAT_KEY = "chart_image_format"
PDF_CONTEXT_KEY = "chart_pdf_context"
REPORT_KEY = "report"
_CHART_COUNT_KEY = "_chart_count"


def in_browser() -> bool:
    """True under Pyodide (stlite, ``edalens.walk(mode="browser")``).

    stlite cannot serve a custom component's frontend files, so option_menu
    never shows there.
    """
    return sys.platform == "emscripten"


def sidebar_menu(
    title: str,
    options: Sequence[str],
    icons: Sequence[str],
    menu_icon: Optional[str] = None,
    key: Optional[str] = None,
    default: int = 0,
) -> str:
    """A navigation menu: option_menu on a server, a plain radio in the browser.

    Call it inside ``with st.sidebar:``. Returns the selected option; ``default``
    is the index of the one selected at first.
    """
    if in_browser():
        st.markdown(f"### {title}")
        return st.radio(title, list(options), index=default, label_visibility="collapsed", key=key)
    from streamlit_option_menu import option_menu

    return option_menu(
        menu_title=title,
        options=list(options),
        icons=list(icons),
        menu_icon=menu_icon,
        default_index=default,
        key=key,
    )


def export_settings() -> None:
    """Sidebar controls: the camera button's format and the PDF context."""
    with st.expander("📷 Chart export", expanded=False):
        st.selectbox(
            "Camera button saves as",
            IMAGE_FORMATS,
            key=IMAGE_FORMAT_KEY,
            help="The camera icon in each chart's toolbar. SVG is vector, like PDF.",
        )
        if not in_browser():
            st.selectbox(
                "PDF text and line size",
                list(CONTEXTS),
                index=list(CONTEXTS).index(DEFAULT_CONTEXT),
                key=PDF_CONTEXT_KEY,
                help="Like seaborn's contexts: paper 0.8x, notebook 1x, talk 1.5x, poster 2x "
                "for axis text, titles, legends, lines and markers.",
            )


def start_charts() -> None:
    """Call at the top of a page: numbers its charts so their buttons keep keys across reruns."""
    st.session_state[_CHART_COUNT_KEY] = 0


def _chart_key() -> str:
    count = st.session_state.get(_CHART_COUNT_KEY, 0) + 1
    st.session_state[_CHART_COUNT_KEY] = count
    return f"chart_{count}"


def _file_name(fig, default: str) -> str:
    title = ""
    if hasattr(fig, "layout"):
        title = fig.layout.title.text or ""
    elif fig.axes:
        title = fig.axes[0].get_title()
    return (re.sub(r"[^\w-]+", "_", title).strip("_")[:60] or default) + ".pdf"


def report() -> Report:
    """This session's report (the charts saved with "Add to report")."""
    if REPORT_KEY not in st.session_state:
        st.session_state[REPORT_KEY] = Report()
    return st.session_state[REPORT_KEY]


def _add_to_report(fig) -> None:
    item = report().add(fig)
    count = len(report().items)
    st.toast(f"Added “{item.title}” to the report ({count} chart{'s' if count != 1 else ''}).", icon="➕")


def _toolbar():
    """A row for the buttons under a chart (a plain block on Streamlit < 1.46)."""
    try:
        return st.container(horizontal=True, gap="small")
    except TypeError:
        return st.container()


def _chart_actions(fig, key: str) -> None:
    """"Add to report" and, on a server, "Prepare PDF" then its download.

    The PDF is rendered only on request (kaleido takes a few seconds). It is not
    offered in the browser (stlite), where kaleido cannot run and downloads do not work.
    """
    with _toolbar():
        st.button("➕ Add to report", key=f"{key}_report", type="tertiary", on_click=_add_to_report, args=(fig,))
        if in_browser() or not st.button("📄 Prepare PDF", key=f"{key}_pdf", type="tertiary"):
            return
        try:
            with st.spinner("Rendering PDF..."):
                data = figure_pdf(fig, st.session_state.get(PDF_CONTEXT_KEY, DEFAULT_CONTEXT))
        except ExportError as exc:
            st.warning(str(exc))
            return
        st.download_button(
            "⬇️ Download PDF",
            data,
            file_name=_file_name(fig, key),
            mime="application/pdf",
            key=f"{key}_pdf_download",
            on_click="ignore",
        )


CODE_CAPTIONS = {
    "EDALens": "Recreates this chart with EDALens in a notebook or script (pip install edalens).",
    "Plotly": "Recreates this chart with pandas and plotly express alone.",
}


def plotly_chart(fig, code=None, **kwargs) -> None:
    """``st.plotly_chart`` with the chosen camera format, "Add to report" and a PDF download.

    ``code``: Python that recreates the chart, shown in a "Python code" expander; a dict
    ({"EDALens": ..., "Plotly": ...}) shows each in its own tab.
    """
    image_format = st.session_state.get(IMAGE_FORMAT_KEY, "png")
    config = {
        "toImageButtonOptions": {
            "format": image_format,
            "filename": "edalens_chart",
            "scale": 1 if image_format == "svg" else 2,
        }
    }
    key = _chart_key()
    st.plotly_chart(fig, config=config, key=key, **kwargs)
    _chart_actions(fig, key)
    if isinstance(code, dict):
        code = {label: text for label, text in code.items() if text}
        if len(code) == 1:
            ((label, text),) = code.items()
            code = text
    if isinstance(code, dict):
        with st.expander("🐍 Python code"):
            for tab, (label, text) in zip(st.tabs(list(code)), code.items()):
                with tab:
                    st.caption(CODE_CAPTIONS.get(label, ""))
                    st.code(text, language="python")
    elif code:
        with st.expander("🐍 Python code"):
            st.caption("Recreates this chart with pandas and plotly express in a notebook or script."
                       if "plotly.express" in code else CODE_CAPTIONS["EDALens"])
            st.code(code, language="python")


def show_notes(notes, skip: Sequence[str] = (), wording: Optional[dict] = None) -> None:
    """Show a result's notes: a quiet caption, an info box or a warning.

    ``skip``: note codes to leave out (the page shows them its own way). ``wording``:
    code -> the page's own text, or a function of the note's text.
    """
    for note in notes:
        if note.code in skip:
            continue
        text = (wording or {}).get(note.code, note.text)
        text = text(note.text) if callable(text) else text
        if note.level == "warning":
            st.warning(f"⚠️ {text}")
        elif note.level == "info":
            st.info(f"ℹ️ {text}")
        else:
            st.caption(f"ℹ️ {text}")


def pyplot(fig, **kwargs) -> None:
    """``st.pyplot`` with "Add to report" and a PDF download."""
    key = _chart_key()
    st.pyplot(fig, **kwargs)
    _chart_actions(fig, key)


ERROR_HINT = (
    "Try other options or columns; if the data changed, reload it. The rest of the app still works."
)


def error_summary(exc: BaseException) -> str:
    """One plain sentence for an unexpected error: what went wrong and, for EDALens'
    own code, where."""
    import traceback

    from edalens.result import EDALensError

    message = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
    if isinstance(exc, EDALensError):
        return message
    if isinstance(exc, MemoryError):
        return "Not enough memory for this step: subsample the data (Load data page) or pick fewer columns."
    if isinstance(exc, KeyError):
        what = f"The column or option {message} was not found"
    else:
        kind = type(exc).__name__
        what = f"{kind}: {message}" if message else kind
    # EDALens' own frames (files inside the installed package, whatever the folder around it is
    # called), without the router (app.py), which every page goes through.
    package = Path(__file__).resolve().parents[1]
    frames = []
    for frame in traceback.extract_tb(exc.__traceback__):
        try:
            inside = Path(frame.filename).resolve().relative_to(package)
        except ValueError:
            continue
        if inside.as_posix() != "app.py":
            frames.append((frame, inside))
    if frames:
        last, inside = frames[-1]
        module = inside.with_suffix("").as_posix().replace("/", ".")
        what += f" (in {module}, {last.name})"
    return what


def show_error(exc: BaseException) -> None:
    """A short summary of an unexpected error instead of Streamlit's traceback, which
    stays available under "Technical details" for bug reports."""
    import traceback

    st.error(f"⚠️ Something went wrong on this page. {error_summary(exc)}", icon=None)
    st.caption(ERROR_HINT)
    with st.expander("Technical details (for a bug report)"):
        st.code("".join(traceback.format_exception(type(exc), exc, exc.__traceback__)), language="text")
