"""Controls keep their choices when their page is not drawn (another page, the Report...).

Streamlit forgets a widget's value as soon as a run does not draw it, so going to the Report
and back reset every control to its default. Here every input widget the app creates gets a
key (from where it is called, when the code gives none), and each run starts by writing those
keys back into the session state, which tells Streamlit to keep them. A kept value that no
longer fits the widget (a column of other data, a number out of range) is dropped, so the
widget starts from its default instead of failing.

Controls also belong to a scope: a plot or section (``"viz:scatter"``), or the page's shared
controls (``"viz"``). ``reset`` puts one scope's controls back to their defaults and leaves
the others alone.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import inspect
import os
from typing import Any, Optional

import streamlit as st

PACKAGE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEPT_KEYS = "_edalens_kept_keys"
AUTO_PREFIX = "_kept:"

# Input widgets: the parameter holding their default (dropped once the key has a value, so
# Streamlit does not warn about a default and a session value both set), and where their
# options are, for those that have options.
WIDGETS = {
    "selectbox": ("index", 1),
    "radio": ("index", 1),
    "multiselect": ("default", 1),
    "select_slider": ("value", 1),
    "pills": ("default", 1),
    "segmented_control": ("default", 1),
    "slider": ("value", None),
    "number_input": ("value", None),
    "checkbox": ("value", None),
    "toggle": ("value", None),
    "text_input": ("value", None),
    "text_area": ("value", None),
    "date_input": ("value", None),
    "time_input": ("value", None),
    "color_picker": ("value", None),
}
NUMERIC = ("slider", "number_input")
SCOPE = "_edalens_scope"  # The scope of the controls being drawn (None: not resettable).
SCOPE_KEYS = "_edalens_scope_keys"  # Scope -> the keys of its controls drawn so far.
RESET_KEYS = "_edalens_reset_keys"  # Controls to start from their default when next drawn.
_NONE = object()


def _kept() -> set:
    return st.session_state.setdefault(KEPT_KEYS, set())


def start_run() -> None:
    """Call first thing in each run, before any widget: keeps every kept control's value."""
    install()
    state = st.session_state
    state[SCOPE] = None
    for key in list(_kept()):
        if key in state:
            try:
                state[key] = state[key]
            except Exception:  # pragma: no cover - a widget Streamlit will not let us set.
                _kept().discard(key)


def set_scope(name: Optional[str]) -> None:
    """The controls drawn from here on belong to ``name``."""
    st.session_state[SCOPE] = name


@contextlib.contextmanager
def scope(name: Optional[str]):
    """The controls drawn inside belong to ``name``."""
    before = st.session_state.get(SCOPE)
    set_scope(name)
    try:
        yield
    finally:
        set_scope(before)


def reset(name: str, *also: str) -> None:
    """Put the controls of scope ``name`` back to their defaults, on the next run; ``also``:
    other session values to forget. For a button's ``on_click``."""
    state = st.session_state
    keys = state.get(SCOPE_KEYS, {}).get(name, ())
    for key in (*keys, *also):
        if key in state:
            del state[key]
    state.setdefault(RESET_KEYS, set()).update(keys)


def _default(name: str, bound: inspect.BoundArguments, signature: inspect.Signature,
             options: Optional[list]) -> Any:
    """The value the widget starts from (``_NONE``: let Streamlit decide)."""
    default_name = WIDGETS[name][0]
    value = bound.arguments.get(default_name, signature.parameters[default_name].default)
    if name in ("selectbox", "radio"):
        return _NONE if not options else None if value is None else options[value]
    if name == "multiselect":
        return [] if value is None else [value] if isinstance(value, str) else list(value)
    if name in ("checkbox", "toggle"):
        return bool(value)
    if name == "select_slider":
        return value if value is not None else options[0] if options else _NONE
    if name in NUMERIC and value not in (None, "min"):
        return value
    return _NONE


def _caller() -> Optional[str]:
    """``file:line`` of the EDALens code that created the widget (None: not EDALens code)."""
    frame = inspect.currentframe()
    try:
        frame = frame.f_back.f_back  # Past _caller and the wrapper.
        while frame is not None:
            path = os.path.abspath(frame.f_code.co_filename)
            if path.startswith(PACKAGE_DIR) and not path.endswith(os.path.join("utils", "keep.py")):
                return f"{os.path.relpath(path, PACKAGE_DIR)}:{frame.f_lineno}"
            if "streamlit" not in path:  # Called by code that is not EDALens (a user's script).
                return None
            frame = frame.f_back
        return None
    finally:
        del frame


def _used_this_run(key: str) -> bool:
    try:
        from streamlit.runtime.scriptrunner_utils.script_run_context import get_script_run_ctx

        ctx = get_script_run_ctx()
        if ctx is None:
            return False
        shared = getattr(ctx, "shared", None)  # Streamlit 1.6x keeps them there.
        keys = getattr(shared, "widget_user_keys_this_run", None)
        if keys is None:
            keys = getattr(ctx, "widget_user_keys_this_run", ())
        return key in keys
    except Exception:  # pragma: no cover - older or newer Streamlit internals.
        return False


def _auto_key(where: str, label: Any, default: Any) -> str:
    """A key from where the widget is made and its label. Its default is part of it, as it is
    of Streamlit's own widget ids: a default that follows another control (bar opacity 1
    once bars are stacked) gives a fresh widget, each default keeping its own choice."""
    base = f"{AUTO_PREFIX}{where}:{label}"
    if default is not _NONE:
        base += ":" + hashlib.md5(repr(default).encode()).hexdigest()[:8]
    key, n = base, 1
    while _used_this_run(key):  # The same line in a loop: one key per widget.
        n += 1
        key = f"{base}:{n}"
    return key


def _options(bound: inspect.BoundArguments, position: int) -> Optional[list]:
    values = bound.arguments.get("options")
    if values is None:
        return None
    try:
        if hasattr(values, "columns") and not hasattr(values, "tolist"):  # A DataFrame.
            values = values.iloc[:, 0]
        return list(values)
    except TypeError:
        return None


def _fits(name: str, value: Any, bound: inspect.BoundArguments, options: Optional[list]) -> bool:
    """Whether a kept ``value`` can still be shown by the widget as it is now."""
    try:
        if options is not None:
            chosen = value if isinstance(value, (list, tuple)) else [value]
            if name == "select_slider" and isinstance(value, tuple):
                chosen = list(value)
            return all(v is None or v in options for v in chosen)
        if name in NUMERIC:
            low = bound.arguments.get("min_value")
            high = bound.arguments.get("max_value")
            values = value if isinstance(value, (list, tuple)) else [value]
            for v in values:
                if v is None:
                    continue
                if low is not None and v < low or high is not None and v > high:
                    return False
        return True
    except Exception:  # Values that do not compare: let Streamlit judge.
        return True


def _wrap(name: str, func):
    default_name, options_at = WIDGETS[name]
    signature = inspect.signature(func)

    @functools.wraps(func)
    def widget(self, *args, **kwargs):
        try:
            bound = signature.bind(self, *args, **kwargs)
        except TypeError:
            return func(self, *args, **kwargs)  # Let Streamlit report the bad call.
        key = bound.arguments.get("key")
        if key is None:
            where = _caller()
            if where is None:
                return func(self, *args, **kwargs)
            label = bound.arguments.get("label", "")
            default = bound.arguments.get(default_name, _NONE)
            key = bound.arguments["key"] = _auto_key(where, label, default)
        elif not isinstance(key, str) or _caller() is None:
            return func(self, *args, **kwargs)
        _kept().add(key)
        state = st.session_state
        if state.get(SCOPE):
            state.setdefault(SCOPE_KEYS, {}).setdefault(state[SCOPE], set()).add(key)
        pending = state.get(RESET_KEYS)
        if pending and key in pending:
            pending.discard(key)
            if key not in state:
                # Written, not only left out: the browser still shows the old value otherwise.
                value = _default(name, bound, signature, _options(bound, options_at))
                if value is not _NONE:
                    state[key] = value
        if key in state:
            options = _options(bound, options_at) if options_at is not None else None
            if _fits(name, state[key], bound, options):
                bound.arguments.pop(default_name, None)  # The kept value wins anyway.
            elif name == "multiselect" and options is not None:
                state[key] = [v for v in state[key] if v in options]
                bound.arguments.pop(default_name, None)
            else:
                del state[key]  # It no longer fits: start from the default.
        return func(*bound.args, **bound.kwargs)

    widget._edalens_kept = True
    return widget


_installed = False


def install() -> None:
    """Wraps Streamlit's input widgets (once per process); see the module's docstring."""
    global _installed
    if _installed:
        return
    from streamlit.delta_generator import DeltaGenerator

    main = getattr(st, "_main", None)
    for name in WIDGETS:
        func = getattr(DeltaGenerator, name, None)
        if func is None or getattr(func, "_edalens_kept", False):
            continue
        wrapped = _wrap(name, func)
        setattr(DeltaGenerator, name, wrapped)
        if main is not None and hasattr(st, name):  # st.selectbox is bound to the main area.
            setattr(st, name, wrapped.__get__(main, DeltaGenerator))
    _installed = True
