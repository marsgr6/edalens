"""Notebook controls for any EDALens tool, built from its options (ipywidgets).

>>> import edalens as eda
>>> eda.interact("ts.anomalies", df)            # sliders and dropdowns; the chart follows them
>>> eda.interact(eda.stats.pca, df, standardize=False)   # fixed options get no control
>>> panel = eda.interact("stats.compare", df); panel.result   # the latest Result

Needs ipywidgets (``pip install edalens[widgets]``) and a running kernel; no
server or browser app is involved.
"""

from __future__ import annotations

from typing import Any, Optional

from edalens import tools
from edalens.result import EDALensError

INSTALL = "Notebook controls need ipywidgets: pip install edalens[widgets]"
TOGGLE_MAX = 3  # Choices up to this many show as toggle buttons, more as a dropdown.


def _ipywidgets():
    try:
        import ipywidgets
    except ImportError as exc:
        raise ImportError(INSTALL) from exc
    return ipywidgets


def _column_choices(option: tools.Option, frame) -> list:
    from edalens.utils import stats as core

    if option.columns == "numeric":
        return core.numeric_columns(frame)
    if option.columns == "categorical":
        return core.categorical_columns(frame)
    return list(frame.columns)


def _optional_number(text: str, kind: str):
    text = text.strip()
    if not text:
        return None
    return int(float(text)) if kind == "int" else float(text)


class _OptionalNumber:
    """A text box for a number that may be left empty (None: the tool's automatic value)."""

    def __init__(self, w, option: tools.Option):
        self.kind = option.kind
        self.box = w.Text(
            value="",
            placeholder="auto",
            description=option.name,
            continuous_update=False,
        )

    @property
    def value(self):
        try:
            return _optional_number(self.box.value, self.kind)
        except ValueError:
            return None


def control(option: tools.Option, frame=None, w=None):
    """The widget for one option: a dropdown, toggles, slider, checkbox or column picker."""
    w = w or _ipywidgets()
    style = {"description_width": "initial"}
    tip = option.help or ""
    if option.kind == "choice":
        pairs = [(option.label(c), c) for c in option.choices]
        cls = w.ToggleButtons if len(pairs) <= TOGGLE_MAX else w.Dropdown
        return cls(
            options=pairs,
            value=option.default,
            description=option.name,
            tooltip=tip,
            style=style,
        )
    if option.kind == "bool":
        return w.Checkbox(
            value=bool(option.default), description=option.name, indent=False
        )
    if option.kind in ("int", "float"):
        if option.default is None or option.range is None:
            return _OptionalNumber(w, option)
        low, high, step = option.range
        cls = w.IntSlider if option.kind == "int" else w.FloatSlider
        return cls(
            value=option.default,
            min=low,
            max=high,
            step=step,
            description=option.name,
            continuous_update=False,
            style=style,
        )
    if option.kind == "column":
        names = _column_choices(option, frame) if frame is not None else []
        pairs = ([("None", None)] if not option.required else []) + [
            (str(c), c) for c in names
        ]
        first = pairs[0][1] if pairs else None
        if option.start and frame is not None:
            kind = tools.Option(option.name, "column", columns=option.start)
            first = next(iter(_column_choices(kind, frame)), first)
        return w.Dropdown(
            options=pairs,
            value=first,
            description=option.name,
            style=style,
        )
    if option.kind == "columns":
        names = _column_choices(option, frame) if frame is not None else []
        return w.SelectMultiple(
            options=[(str(c), c) for c in names],
            value=(),
            description=option.name,
            rows=min(6, max(2, len(names))),
            style=style,
        )
    return w.Text(
        value="" if option.default is None else str(option.default),
        description=option.name,
        continuous_update=False,
        style=style,
    )


def _value(option: tools.Option, widget):
    if isinstance(widget, _OptionalNumber):
        return widget.value
    value = widget.value
    if option.kind == "columns":
        return list(value) or None  # Nothing picked: the tool's default columns.
    if option.kind == "text":
        return value or None
    return value


def _element(widget):
    return widget.box if isinstance(widget, _OptionalNumber) else widget


class Interactive:
    """Controls for a tool and the output they drive. ``result`` is the latest Result."""

    def __init__(self, tool, data, **fixed):
        w = _ipywidgets()
        self.tool = tools.get(tool)
        self.fixed = dict(fixed)
        self.result = None
        self.error: Optional[str] = None
        self._data = data
        self._frame = self._source_frame()
        options = list(self.tool.options)
        if self.tool.data == "series":
            options = list(tools.PREPARE) + options
        self.options = [o for o in options if o.widget and o.name not in self.fixed]
        self.controls = {o.name: control(o, self._frame, w) for o in self.options}
        self._preset()
        self.output = w.Output()
        for widget in self.controls.values():
            _element(widget).observe(lambda _change: self.update(), names="value")
        boxes = [_element(c) for c in self.controls.values()]
        self.widget = w.VBox(
            [w.HTML(f"<b>{self.tool.title}</b>"), w.VBox(boxes), self.output]
        )
        self.update()

    def _source_frame(self):
        from edalens import ts

        if self.tool.data == "series":
            if isinstance(self._data, ts.TimeSeries):
                self._series = self._data
            else:
                self._series = ts.prepare(
                    self._data,
                    date=self.fixed.pop("date", None),
                    dayfirst=self.fixed.pop("dayfirst", None),
                )
            return self._series.raw
        if self.tool.data == "result":
            return None
        return self._data

    def _preset(self):
        """Start column pickers where the tool would (e.g. the variables of a TimeSeries)."""
        if self.tool.data == "series" and "variables" in self.controls:
            self.controls["variables"].value = tuple(self._series.variables)
        for name in ("value", "a"):
            box = self.controls.get(name)
            if box is not None and box.options:
                box.value = box.options[0][1]
        if (
            "b" in self.controls
            and self.tool.name == "stats.association"
            and len(self.controls["b"].options) > 1
        ):
            self.controls["b"].value = self.controls["b"].options[1][1]
        if "group" in self.controls and self.controls["group"].options:
            self.controls["group"].value = self.controls["group"].options[0][1]
        x, y = self.controls.get("x"), self.controls.get("y")
        if (
            x is not None
            and y is not None
            and getattr(y, "options", None)
            and x.value is not None
            and y.value == x.value
        ):  # Two plot axes start on different columns.
            others = [value for _, value in y.options if value not in (None, x.value)]
            if others:
                y.value = others[0]

    def values(self) -> dict:
        values = {o.name: _value(o, self.controls[o.name]) for o in self.options}
        values.update(self.fixed)
        return values

    def _refresh_enabled(self, values: dict) -> None:
        for option in self.options:
            if option.when is not None:
                _element(self.controls[option.name]).disabled = not option.when(values)

    def kwargs(self) -> dict:
        """The arguments of the next call: options whose ``when`` is false are left at their defaults."""
        values = self.values()
        self._refresh_enabled(values)
        enabled = {o.name for o in self.options if o.when is None or o.when(values)}
        return {k: v for k, v in values.items() if k in enabled or k in self.fixed}

    def call(self):
        kwargs = self.kwargs()
        if self.tool.data == "series":
            prepare = {
                k: kwargs.pop(k)
                for k in ("variables", "freq", "agg", "smooth")
                if k in kwargs
            }
            if prepare.get("variables") is None:
                prepare.pop("variables", None)
            return self.tool.func(self._series, **prepare, **kwargs)
        return self.tool.func(self._data, **kwargs)

    def update(self) -> None:
        from IPython.display import display

        try:
            self.result, self.error = self.call(), None
        except (EDALensError, ValueError, KeyError) as exc:
            self.error = str(exc)
        with self.output:
            self.output.clear_output(wait=True)
            if self.error:
                print(f"⚠️ {self.error}")
            else:
                display(self.result)

    def _ipython_display_(self) -> None:
        from IPython.display import display

        display(self.widget)

    def __repr__(self) -> str:
        return f"<Interactive {self.tool.name}: {len(self.controls)} controls>"


def interact(tool: Any, data, **fixed) -> Interactive:
    """Notebook controls for ``tool`` (a name such as "ts.trend", or the function) on ``data``.

    Options passed as keywords stay fixed and get no control. For Time Series tools,
    ``data`` is a DataFrame (``date=`` and ``dayfirst=`` may be fixed) or a TimeSeries;
    the variables, frequency, aggregation and smoothing get controls too.
    """
    return Interactive(tool, data, **fixed)
