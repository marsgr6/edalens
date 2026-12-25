"""The ``edalens`` call behind a chart or table, as Python code.

An ``ApiCode`` is the code that recreates one output of the app with the
library: ``setup`` lines (load the data, prepare a time series) and one
expression (``eda.stats.compare(df, value="x", group="g").table("groups")``).
Pages show it under the output; the report keeps it, so a whole report can be
rebuilt as one Python script (``edalens.utils.report.Report.to_python``).
"""

from __future__ import annotations

import datetime
import inspect
import math
import re
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

IMPORTS = "import pandas as pd\nimport edalens as eda\n"
PROCESSED_CSV = "processed_dataset.csv"
WIDTH = 80  # Longer calls get one argument per line.
LOAD_PROCESSED = f'df = pd.read_csv("{PROCESSED_CSV}")  # Load data page → "Download Processed Data as CSV".'


class Source(str):
    """Code written as it is (a variable name), not quoted: ``literal(Source("values"))``."""


def literal(value) -> str:
    """Python source for a value: lists, dicts, numpy scalars and plain values."""
    if isinstance(value, Source):
        return str(value)
    if isinstance(value, dict):
        return "{" + ", ".join(f"{literal(k)}: {literal(v)}" for k, v in value.items()) + "}"
    if isinstance(value, (list, tuple)):
        items = ", ".join(literal(v) for v in value)
        return f"[{items}]" if isinstance(value, list) else f"({items}{',' if len(value) == 1 else ''})"
    if isinstance(value, (np.datetime64, datetime.date)):  # Timestamps and datetimes are dates too.
        return f"pd.Timestamp({str(pd.Timestamp(value))!r})"
    if hasattr(value, "item") and not hasattr(value, "__len__"):  # numpy scalars
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return f"float({str(value)!r})"
    return repr(value)


def _same(a, b) -> bool:
    try:
        return bool(a == b) if not isinstance(a, (list, tuple)) else list(a) == list(b or [])
    except (TypeError, ValueError):
        return False


def call(tool: str, first: str, params: dict, skip=(), room: int = 0) -> str:
    """``eda.<tool>(<first>, key=value, ...)`` with only the options that differ from the
    function's defaults, in the order of its signature. ``tool``: "stats.compare". A call
    longer than WIDTH (less ``room``, kept for what follows it) has one argument per line."""
    import edalens

    module, name = tool.split(".")
    func = getattr(getattr(edalens, module), name)
    signature = inspect.signature(func).parameters
    shown = []
    for index, (key, parameter) in enumerate(signature.items()):
        if index == 0 or key in skip or key not in params:
            continue
        value = params[key]
        if parameter.default is not inspect.Parameter.empty and _same(value, parameter.default):
            continue
        shown.append(f"{key}={literal(value)}")
    one_line = f"eda.{tool}({', '.join([first, *shown])})"
    if len(one_line) + room <= WIDTH:
        return one_line
    body = "".join(f"    {arg},\n" for arg in [first, *shown])
    return f"eda.{tool}(\n{body})"


@dataclass
class ApiCode:
    """``setup`` lines, then ``expr``: a figure (``.figure(...)``) or a table (``.table(...)``)."""

    expr: str
    setup: list = field(default_factory=lambda: [LOAD_PROCESSED])
    comment: str = ""  # A note printed above the expression.

    @property
    def is_table(self) -> bool:
        return ".table(" in self.expr

    def script(self) -> str:
        """A notebook cell or script that shows the output."""
        lines = [IMPORTS, *self.setup]
        if self.comment:
            lines.append(self.comment)
        if self.is_table:
            lines.append(f"table = {self.expr}\ntable  # In a script: print(table)")
        else:
            lines.append(f"{self.expr}.show()")
        return "\n".join(lines) + "\n"

    def to_dict(self) -> dict:
        return {"expr": self.expr, "setup": list(self.setup), "comment": self.comment}

    @classmethod
    def from_dict(cls, data: Optional[dict]) -> Optional["ApiCode"]:
        return cls(**data) if data else None


def needed_setup(setup: list, current: dict) -> list:
    """The ``setup`` lines a script still has to run, given ``current``: the line that last
    set each variable (updated here). A line is left out only while its variable holds what
    the line would give it, so the data is loaded once but a changed ``series`` is made again."""
    needed = []
    for line in setup:
        name = line.split(" = ", 1)[0]
        if current.get(name) == line:
            continue
        needed.append(line)
        # What was made from the old value is out of date.
        for other in [o for o, made in current.items() if re.search(rf"\b{re.escape(name)}\b", made.split(" = ", 1)[-1])]:
            del current[other]
        current[name] = line
    return needed


def result_code(result, pick: str = "figure", name: Optional[str] = None, first: str = "df",
                setup: Optional[list] = None, skip=(), comment: str = "") -> ApiCode:
    """The code for one figure or table of a ``Result`` (``pick``: "figure" or "table")."""
    suffix = f".{pick}({literal(name) if name is not None else ''})"
    expr = call(result.tool, first, result.params, skip=skip, room=len(suffix) + len(".show()")) + suffix
    return ApiCode(expr, [LOAD_PROCESSED] if setup is None else list(setup), comment)


def viz_code(code: str) -> Optional[ApiCode]:
    """The ``ApiCode`` of an ``eda.viz`` result's code (``result.values["code"]``)."""
    lines = code.strip().splitlines()
    calls = [line for line in lines if line.startswith("eda.viz.")]
    if not calls or not calls[-1].endswith(".show()"):
        return None
    setup = [line for line in lines if line.startswith("df = ")] or [LOAD_PROCESSED]
    return ApiCode(calls[-1][: -len(".show()")], setup)
