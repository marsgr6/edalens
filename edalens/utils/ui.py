"""Small UI helpers shared by the app's pages."""

import base64
import inspect
import sys
from typing import Optional, Sequence

import re
from pathlib import Path
import streamlit as st

from edalens.utils.apicode import LOAD_PROCESSED, ApiCode, viz_code
from edalens.utils.export import CONTEXTS, DEFAULT_CONTEXT, ExportError, figure_pdf
from edalens.utils.report import Report
from edalens.utils.source import PLAIN_READ, load_lines, processed_lines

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


def reset_buttons(own: str, shared: Optional[str] = None, shared_help: str = "", label: str = "plot",
                  on_own=None, on_shared=None) -> None:
    """Sidebar buttons that put controls back to their defaults: those of the plot shown
    (scope ``own``, see ``keep.reset``) and those it shares with the page's other plots."""
    own_place, shared_place = st.sidebar.columns(2, gap="small") if shared else (st.sidebar, None)  # One row.
    own_place.button(f"↺ Reset {label}", key="reset_own", on_click=on_own or _keep.reset, width="stretch",
                     args=() if on_own else (own,),
                     help=f"This {label}'s own options go back to their defaults. The others keep theirs.")
    if shared:
        shared_place.button("↺ Reset shared", key="reset_shared", on_click=on_shared or _keep.reset, width="stretch",
                            args=() if on_shared else (shared,), help=shared_help)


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


# Runs in the page (not the component's frame): remembers, per page and chart slot, the
# series hidden from a Plotly legend, and hides them again when Streamlit redraws the chart
# after a control changes (it builds a new chart, so Plotly's own uirevision cannot help).
_LEGEND_MEMORY_JS = """
(function () {
  if (window.__edalensLegends) return;
  window.__edalensLegends = true;
  var store = window.sessionStorage;
  function keyOf(gd) {
    var box = gd.closest('[class*="st-key-chart_"]');
    var m = box && box.className.match(/st-key-(chart_[0-9]+)/);
    return m ? 'edalens-legends:' + (window.__edalensPage || '') + ':' + m[1] : null;
  }
  // A legend entry stands for its group (a variable and its spread) or, ungrouped, the trace.
  function entry(t) { return t.legendgroup || t.name; }
  function save(gd) {
    var key = keyOf(gd);
    if (!key) return;
    var shown = [], hide = [];
    gd.data.forEach(function (t) {
      var e = entry(t);
      if (!e) return;
      (t.visible === 'legendonly' ? hide : shown).push(e);
    });
    var kept = JSON.parse(store.getItem(key) || '[]').filter(function (n) {
      return shown.indexOf(n) < 0;  // Shown again here: forget it.
    });
    hide.forEach(function (n) { if (kept.indexOf(n) < 0) kept.push(n); });
    store.setItem(key, JSON.stringify(kept));
  }
  function apply(gd) {
    var key = keyOf(gd), Plotly = window.Plotly;
    if (!key || !Plotly) return;
    var names = JSON.parse(store.getItem(key) || '[]'), idx = [];
    gd.data.forEach(function (t, i) {
      if (names.indexOf(entry(t)) >= 0 && t.visible !== 'legendonly') idx.push(i);
    });
    if (idx.length) Plotly.restyle(gd, {visible: 'legendonly'}, idx);
  }
  function check(gd) {
    if (!gd.data || !gd._fullLayout || typeof gd.on !== 'function') return;
    if (!gd.__edalensHooked) {
      gd.__edalensHooked = true;
      gd.on('plotly_restyle', function () { save(gd); });
      // Fires as Plotly finishes drawing, before the page is painted: hiding the series
      // here means they never show for a moment when the chart is redrawn.
      gd.on('plotly_afterplot', function () { check(gd); });
    }
    if (gd.__edalensData !== gd.data) {  // A new or redrawn chart.
      gd.__edalensData = gd.data;
      apply(gd);
    }
  }
  function scan() { document.querySelectorAll('.js-plotly-plot').forEach(check); }
  // A new chart is caught as soon as it enters the page; the timer is a fallback.
  new MutationObserver(scan).observe(document.body, {childList: true, subtree: true});
  setInterval(scan, 250);
})();
"""


def _legend_memory(page: str) -> None:
    """Keeps legend clicks across reruns (see ``_LEGEND_MEMORY_JS``), in a hidden frame."""
    try:
        from streamlit.components.v1 import html
    except ImportError:  # pragma: no cover - very old Streamlit.
        return
    script = f"window.__edalensPage = {page!r};\n{_LEGEND_MEMORY_JS}"
    with st.sidebar:
        html(
            "<script>var w = window.parent; w.Function(" + repr(script) + ")();"
            # Its job done in the page, the empty frame need not take a row of the sidebar.
            "var box = window.frameElement && window.frameElement.closest("
            "'[data-testid=\"stElementContainer\"]'); if (box) box.style.display = 'none';"
            "</script>",
            height=0,
        )


def start_charts(page: str = "") -> None:
    """Call at the top of a page: numbers its charts so their buttons keep keys across reruns,
    and keeps each chart's legend clicks (hidden series) when its controls change."""
    st.session_state[_CHART_COUNT_KEY] = 0
    _legend_memory(page)


def _chart_key() -> str:
    count = st.session_state.get(_CHART_COUNT_KEY, 0) + 1
    st.session_state[_CHART_COUNT_KEY] = count
    return f"chart_{count}"


def _file_name(fig, default: str, suffix: str = ".pdf") -> str:
    title = ""
    if hasattr(fig, "layout"):
        title = fig.layout.title.text or ""
    elif fig.axes:
        title = fig.axes[0].get_title()
    return (re.sub(r"[^\w-]+", "_", title).strip("_")[:60] or default) + suffix


def report() -> Report:
    """This session's report (the charts saved with "Add to report")."""
    if REPORT_KEY not in st.session_state:
        st.session_state[REPORT_KEY] = Report()
    return st.session_state[REPORT_KEY]


def _add_to_report(fig, api: Optional[ApiCode] = None) -> None:
    item = report().add(fig, code=api.to_dict() if api else None)
    count = len(report().items)
    st.toast(f"Added “{item.title}” to the report ({count} chart{'s' if count != 1 else ''}).", icon="➕")


def _toolbar():
    """A row for the buttons under a chart (a plain block on Streamlit < 1.46)."""
    try:
        return st.container(horizontal=True, gap="small")
    except TypeError:
        return st.container()


def _chart_actions(fig, key: str, api: Optional[ApiCode] = None) -> None:
    """"Add to report" and, on a server, "Prepare PDF" then its download.

    The PDF is rendered only on request (kaleido takes a few seconds). It is not
    offered in the browser (stlite), where kaleido cannot run and downloads do not work.
    """
    with _toolbar():
        st.button("➕ Add to report", key=f"{key}_report", type="tertiary", on_click=_add_to_report, args=(fig, api))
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


def _supported(kwargs: dict) -> dict:
    """``kwargs`` this Streamlit's ``st.plotly_chart`` takes: before 1.51 it has no ``width``
    (``use_container_width`` instead), and any other name is taken for a Plotly option and
    shows a deprecation warning."""
    params = inspect.signature(st.plotly_chart).parameters
    kwargs = dict(kwargs)
    if "width" in kwargs and "width" not in params:
        kwargs["use_container_width"] = kwargs.pop("width") == "stretch"
    return {k: v for k, v in kwargs.items() if k in params and k != "kwargs"}


LOAD_LINES_KEY = "_load_lines"  # (what they were made for, eda.clean lines, plain pandas lines)


def _load_lines() -> tuple:
    """The lines that load this session's data, for EDALens code and for pandas-only code."""
    state = st.session_state
    data = state.get("filtered_df")
    made_for = (id(data), state.get("data_version"), state.get("last_uploaded_file"))
    if state.get(LOAD_LINES_KEY, (None,))[0] != made_for:
        plain = processed_lines(data) if data is not None else [LOAD_PROCESSED]
        state[LOAD_LINES_KEY] = (made_for, load_lines(state), plain)
    return state[LOAD_LINES_KEY][1:]


def with_session_data(api: Optional[ApiCode]) -> Optional[ApiCode]:
    """``api`` loading the data as this session did: from the raw file, with its cleaning steps."""
    if api is None or LOAD_PROCESSED not in api.setup:
        return api
    setup = [new for line in api.setup for new in (_load_lines()[0] if line == LOAD_PROCESSED else [line])]
    return ApiCode(api.expr, setup, api.comment)


def _code_with_session_data(code: Optional[str]) -> Optional[str]:
    if not code:
        return code
    cleaned, plain = _load_lines()
    if LOAD_PROCESSED in code:
        return code.replace(LOAD_PROCESSED, "\n".join(cleaned))
    if plain == [LOAD_PROCESSED]:
        return code
    return code.replace(PLAIN_READ, "\n".join([plain[0].split("  # ")[0], *plain[1:]]))


def plotly_chart(fig, code=None, api: Optional[ApiCode] = None, **kwargs) -> None:
    """``st.plotly_chart`` with the chosen camera format, "Add to report" and a PDF download.

    ``code``: Python that recreates the chart, shown in a "Python code" expander; a dict
    ({"EDALens": ..., "Plotly": ...}) shows each in its own tab. ``api``: the ``edalens``
    call behind the chart (shown when ``code`` is None); "Add to report" keeps it, so the
    report can be downloaded as Python. For ``eda.viz`` code it is read from ``code``.
    """
    if api is None and code:
        edalens_code = code.get("EDALens") if isinstance(code, dict) else code
        api = viz_code(edalens_code) if edalens_code else None
    api = with_session_data(api)
    code = {k: _code_with_session_data(v) for k, v in code.items()} if isinstance(code, dict) else \
        _code_with_session_data(code)
    if code is None and api is not None:
        code = api.script()
    image_format = st.session_state.get(IMAGE_FORMAT_KEY, "png")
    config = {
        "toImageButtonOptions": {
            "format": image_format,
            "filename": "edalens_chart",
            "scale": 1 if image_format == "svg" else 2,
        }
    }
    key = _chart_key()
    st.plotly_chart(fig, config=config, key=key, **_supported(kwargs))
    _chart_actions(fig, key, api)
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
                    _code_download(text, _file_name(fig, key, f"_{label.lower()}.py"), f"{key}_py_{label}")
    elif code:
        with st.expander("🐍 Python code"):
            st.caption("Recreates this chart with pandas and plotly express in a notebook or script."
                       if "plotly.express" in code else CODE_CAPTIONS["EDALens"])
            st.code(code, language="python")
            _code_download(code, _file_name(fig, key, ".py"), f"{key}_py")


def code_expander(api: Optional[ApiCode], file_name: str, key: str) -> None:
    """A "Python code" expander for a table: its ``edalens`` call and a .py download."""
    if api is None:
        return
    api = with_session_data(api)
    with st.expander("🐍 Python code"):
        st.caption(CODE_CAPTIONS["EDALens"].replace("chart", "table"))
        code = api.script()
        st.code(code, language="python")
        _code_download(code, re.sub(r"[^\w-]+", "_", file_name).strip("_")[:60] + ".py", f"{key}_py")


def _code_download(code: str, file_name: str, key: str) -> None:
    """The chart's code as a .py file (a data: link in the browser, where downloads need one)."""
    if in_browser():
        data = base64.b64encode(code.encode()).decode()
        st.markdown(f'<a download="{file_name}" href="data:text/x-python;base64,{data}">⬇️ Download {file_name}</a>',
                    unsafe_allow_html=True)
        return
    st.download_button("⬇️ Download .py", code, file_name=file_name, mime="text/x-python", key=key,
                       on_click="ignore", type="tertiary")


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

from edalens.utils import keep as _keep  # noqa: E402

_keep.install()  # Every view imports this module: its widgets get kept keys.
