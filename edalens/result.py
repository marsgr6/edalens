"""What every EDALens analysis returns: figures, tables, values and notes.

A tool such as ``edalens.ts.anomalies`` or ``edalens.stats.pca`` returns a
:class:`Result`. It shows itself in a notebook, saves as a standalone HTML page
and adds its charts and tables to a :class:`~edalens.utils.report.Report`.
Front-ends (the Streamlit app, notebook widgets) render the same object, so
the library never depends on any of them.
"""

from __future__ import annotations

import html
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Union

import pandas as pd

NOTE_LEVELS = ("note", "info", "warning")
_ICONS = {"note": "", "info": "ℹ️ ", "warning": "⚠️ "}


class EDALensError(ValueError):
    """The input cannot be analysed; the message says why, in words for users."""


@dataclass(frozen=True)
class Note:
    """A message that goes with a result.

    ``level``: "note" (a quiet remark), "info" or "warning". ``code`` names the
    kind of message, so a front-end can word it its own way (e.g. "invalid_dates").
    """

    level: str
    text: str
    code: str = ""

    def __post_init__(self):
        if self.level not in NOTE_LEVELS:
            raise ValueError(
                f"Note level must be one of {NOTE_LEVELS}, not {self.level!r}."
            )


@dataclass
class Result:
    """The outcome of one analysis.

    ``figures`` and ``tables`` are ordered by name, the first being the main one.
    ``values`` holds scalars and objects for follow-up work (p-values, fitted
    models). ``params`` are the options used, defaults included.
    """

    tool: str
    title: str
    params: dict = field(default_factory=dict)
    figures: dict = field(default_factory=dict)
    tables: dict = field(default_factory=dict)
    values: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)

    # -- Access -------------------------------------------------------------------------
    def figure(self, name: Optional[str] = None):
        """A figure by name; the first one when ``name`` is None."""
        return self._pick(self.figures, name, "figure")

    def table(self, name: Optional[str] = None) -> pd.DataFrame:
        """A table by name; the first one when ``name`` is None."""
        return self._pick(self.tables, name, "table")

    def _pick(self, items: dict, name: Optional[str], kind: str):
        if not items:
            raise KeyError(f"{self.tool} returned no {kind}.")
        if name is None:
            return next(iter(items.values()))
        if name not in items:
            raise KeyError(
                f"No {kind} {name!r} in {self.tool}; choose one of: {', '.join(map(str, items))}."
            )
        return items[name]

    def note(self, level: str, text: str, code: str = "") -> "Result":
        self.notes.append(Note(level, text, code))
        return self

    def __repr__(self) -> str:
        parts = [f"{len(self.figures)} figure(s)", f"{len(self.tables)} table(s)"]
        if self.notes:
            parts.append(f"{len(self.notes)} note(s)")
        return f"<Result {self.tool}: {self.title!r}, {', '.join(parts)}>"

    # -- Showing ------------------------------------------------------------------------
    def show(self) -> None:
        """Show every figure (``fig.show()``), then the tables and notes."""
        for fig in self.figures.values():
            fig.show()
        try:
            from IPython.display import display
        except ImportError:  # A plain script: print instead.
            display = print
        for name, frame in self.tables.items():
            print(name)
            display(frame)
        for note in self.notes:
            print(f"{_ICONS[note.level]}{note.text}")

    def _ipython_display_(self) -> None:
        from IPython.display import HTML, display

        display(HTML(self._header_html()))
        for fig in self.figures.values():
            display(fig)
        for name, frame in self.tables.items():
            display(HTML(f"<h4>{html.escape(str(name))}</h4>"))
            display(frame)

    def _header_html(self) -> str:
        notes = "".join(
            f"<p>{_ICONS[n.level]}{html.escape(n.text)}</p>" for n in self.notes
        )
        return f"<h3>{html.escape(self.title)}</h3>{notes}"

    def to_html(self, embed_plotly: bool = True) -> str:
        """A standalone HTML page with the title, notes, figures and tables."""
        include: Union[bool, str] = True if embed_plotly else "cdn"
        body = [self._header_html()]
        for fig in self.figures.values():
            body.append(fig.to_html(full_html=False, include_plotlyjs=include))
            include = False  # plotly.js once per page.
        for name, frame in self.tables.items():
            body.append(f"<h4>{html.escape(str(name))}</h4>{frame.to_html(border=0)}")
        return (
            "<!DOCTYPE html><html><head><meta charset='utf-8'>"
            f"<title>{html.escape(self.title)}</title>"
            "<style>body{font-family:sans-serif;margin:2em}table{border-collapse:collapse}"
            "td,th{padding:2px 8px;border-bottom:1px solid #ddd}</style></head>"
            f"<body>{''.join(body)}</body></html>"
        )

    def _repr_html_(self) -> str:
        return self.to_html(embed_plotly=False)

    def save_html(self, path: Union[str, Path], embed_plotly: bool = True) -> Path:
        path = Path(path)
        path.write_text(self.to_html(embed_plotly), encoding="utf-8")
        return path

    def to_report(self, report: Any = None):
        """Add the figures and tables, in order, to ``report`` (a new Report if None)."""
        from edalens.utils.report import Report

        report = report if report is not None else Report()
        for name, fig in self.figures.items():
            title = (
                fig.layout.title.text
                if fig.layout.title.text
                else f"{self.title}: {name}"
            )
            report.add(fig, title=title)
        for name, frame in self.tables.items():
            report.add_table(frame, title=f"{self.title}: {name}")
        return report
