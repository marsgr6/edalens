"""Streamlit-free figure export: Plotly and matplotlib figures as PDF bytes."""

import io
import json
import re
import sys

import plotly.graph_objects as go
from plotly.utils import PlotlyJSONEncoder

PDF_HELP = (
    "PDF export renders the chart with kaleido: `pip install -U 'edalens[pdf]'` "
    "(it also brings plotly 6.1.1 or newer, which kaleido 1.x needs). kaleido 1.x "
    "also needs Google Chrome or Chromium; without one, run "
    "`import kaleido; kaleido.get_chrome_sync()` once."
)

# Like seaborn's plotting contexts: one scale for text, lines and markers.
CONTEXTS = {"paper": 0.8, "notebook": 1.0, "talk": 1.5, "poster": 2.0}
DEFAULT_CONTEXT = "notebook"
# Plotly.js defaults, used when a figure leaves them unset.
PLOTLY_FONT_PX = 12
PLOTLY_LINE_PX = 2
PLOTLY_MARKER_PX = 6
PLOTLY_MARGIN_PX = dict(l=80, r=80, t=100, b=80)
# Page size for figures that follow the container width on screen.
PDF_SIZE_PX = (1000, 600)
# Larger text needs wider gaps between subplots; panels keep at least this share.
MIN_PANEL_SHARE = 0.5


# In the app, Plotly's default template is Streamlit's: its colours are placeholders
# ("#000001", "#000002"...) that Streamlit's page replaces while drawing. Anywhere else they
# are all black. These are the ones its light theme draws, by role: the placeholders' numbers
# change between Streamlit versions.
_CATEGORIES = ("#0068c9", "#83c9ff", "#ff2b2b", "#ffabab", "#29b09d", "#7defa1", "#ff8700", "#ffd16a", "#6d3fc0",
               "#d5dae5")
_SEQUENTIAL = ("#e4f5ff", "#c7ebff", "#a6dcff", "#83c9ff", "#60b4ff", "#3d9df3", "#1c83e1", "#0068c9", "#0054a3",
               "#004280")
_DIVERGING = ("#7d353b", "#bd4043", "#ff4b4b", "#ff8c8c", "#ffc7c7", "#a6dcff", "#60b4ff", "#1c83e1", "#0054a3",
              "#004280")
_ROLES = {"INCREASING": "#29b09d", "DECREASING": "#ff2b2b", "TOTAL": "#0068c9", "FADED_TEXT_70": "#7f838c",
          "GRAY_70": "#7f838c", "BODY_TEXT": "#31333f", "GRAY_90": "#31333f", "BG_COLOR": "#ffffff",
          "FADED_TEXT_05": "#f9f9fb", "BG_MIX": "#c8d4e3",
          **{f"CATEGORY_{i}": c for i, c in enumerate(_CATEGORIES)},
          **{f"SEQUENTIAL_{i}": c for i, c in enumerate(_SEQUENTIAL)},
          **{f"DIVERGING_{i}": c for i, c in enumerate((*_DIVERGING, _DIVERGING[-1]))}}  # Some versions have 11.
_PLACEHOLDER = re.compile(r'"(#0000\d\d)"')


def _placeholders() -> dict:
    """Each placeholder colour of the Streamlit in use, and the colour it stands for. Empty
    outside the app: nothing here loads Streamlit."""
    theme = sys.modules.get("streamlit.elements.lib.streamlit_plotly_theme")
    found = {getattr(theme, role, None): color for role, color in _ROLES.items()}
    return {k: v for k, v in found.items() if isinstance(k, str)}


def with_real_colors(fig: go.Figure) -> go.Figure:
    """``fig`` with Streamlit's placeholder colours replaced by those shown on screen (the
    figure itself when it has none)."""
    colors = _placeholders()
    if not colors:
        return fig
    text = json.dumps(fig.to_plotly_json(), cls=PlotlyJSONEncoder)
    if not any(found in colors for found in _PLACEHOLDER.findall(text)):
        return fig
    return go.Figure(json.loads(_PLACEHOLDER.sub(lambda m: f'"{colors.get(m[1], m[1])}"', text)))


class ExportError(RuntimeError):
    """A figure could not be exported; the message is shown to users."""


def _scale_fonts(node, scale: float) -> None:
    """Multiply every explicit font size (font, tickfont, textfont, ...) in place."""
    if isinstance(node, dict):
        for key, value in node.items():
            if key.endswith("font") and isinstance(value, dict) and isinstance(value.get("size"), (int, float)):
                value["size"] = value["size"] * scale
            _scale_fonts(value, scale)
    elif isinstance(node, list):
        for item in node:
            _scale_fonts(item, scale)


def _widen_gaps(layout: dict, axis: str, scale: float) -> None:
    """Grow the gaps between side-by-side (or stacked) subplots by ``scale``.

    Panels shrink to make room; nothing changes unless the axes' domains tile
    the figure without overlapping (subplots, marginals).
    """
    names = [k for k in layout if k == axis or (k.startswith(axis) and k[len(axis):].isdigit())]
    domains = {tuple(layout[n]["domain"]) for n in names if isinstance(layout[n], dict) and "domain" in layout[n]}
    spans = sorted(domains)
    if len(spans) < 2 or any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
        return
    gaps = [b[0] - a[1] for a, b in zip(spans, spans[1:])]
    panels = sum(b - a for a, b in spans)
    total = spans[-1][1] - spans[0][0]
    new_gaps = [g * scale for g in gaps]
    room = total - MIN_PANEL_SHARE * panels
    if sum(new_gaps) > room:
        new_gaps = [g * room / sum(new_gaps) for g in new_gaps]
    shrink = (total - sum(new_gaps)) / panels
    start, moved = spans[0][0], {}
    for i, (a, b) in enumerate(spans):
        moved[(a, b)] = [start, start + (b - a) * shrink]
        start = moved[(a, b)][1] + (new_gaps[i] if i < len(new_gaps) else 0)
    for n in names:
        if isinstance(layout[n], dict) and "domain" in layout[n]:
            old = tuple(layout[n]["domain"])
            # Rounding can land a hair outside [0, 1] (1.0000000000000002), which plotly refuses.
            layout[n]["domain"] = [min(max(v, 0.0), 1.0) for v in moved[old]]
    # Facet titles sit just above their panel's top edge: keep them there.
    tops = {round(b, 6): moved[(a, b)][1] for a, b in spans}
    ref = "yref" if axis == "yaxis" else "xref"
    coord = "y" if axis == "yaxis" else "x"
    for note in layout.get("annotations", []):
        if note.get(ref) == "paper" and round(note.get(coord, -1), 6) in tops:
            note[coord] = tops[round(note[coord], 6)]


def scaled_figure(fig: go.Figure, context: str = DEFAULT_CONTEXT) -> go.Figure:
    """A copy of ``fig`` with text, lines and markers scaled for ``context``."""
    scale = CONTEXTS[context]
    spec = with_real_colors(fig).to_dict()
    layout = spec.setdefault("layout", {})
    _scale_fonts(spec, scale)
    # Unset sizes inherit layout.font (titles are 1.4x it), so this scales the rest.
    font = layout.setdefault("font", {})
    font.setdefault("size", PLOTLY_FONT_PX * scale)
    for trace in spec.get("data", []):
        line = trace.get("line")
        if trace.get("type") in ("scatter", "scattergl") or isinstance(line, dict):
            trace.setdefault("line", {})
            width = trace["line"].get("width", PLOTLY_LINE_PX)
            if isinstance(width, (int, float)):
                trace["line"]["width"] = width * scale
        marker = trace.get("marker")
        if trace.get("type") in ("scatter", "scattergl") and isinstance(marker, dict):
            size = marker.get("size", PLOTLY_MARKER_PX)
            if isinstance(size, (int, float)):
                marker["size"] = size * scale
    if scale > 1:
        margin = layout.setdefault("margin", {})
        for side, px in PLOTLY_MARGIN_PX.items():
            margin[side] = margin.get(side, px) * scale
        for name, axis in layout.items():  # Larger labels: fewer of them.
            if name.startswith(("xaxis", "yaxis")) and isinstance(axis, dict) and axis.get("nticks"):
                axis["nticks"] = max(int(axis["nticks"] / scale), 2)
        _widen_gaps(layout, "yaxis", scale)
        _widen_gaps(layout, "xaxis", scale)
    layout.setdefault("width", PDF_SIZE_PX[0])
    layout.setdefault("height", PDF_SIZE_PX[1])
    _clear_the_top(spec, scale)
    _clear_the_bottom(spec, scale)
    return go.Figure(spec)


def _legend_rows(layout: dict, groups: list, font: float) -> int:
    """About how many rows a horizontal legend wraps to across the plot. ``groups``: the names
    in each legend group; Plotly stacks a group's names in a column, columns side by side."""
    margin = layout.get("margin", {})
    width = layout["width"] - margin.get("l", PLOTLY_MARGIN_PX["l"]) - margin.get("r", PLOTLY_MARGIN_PX["r"])
    widths = [max(len(str(name)) for name in names) * 0.6 * font + 3.5 * font for names in groups]  # Text, sample, gaps.
    if all(len(names) == 1 for names in groups) and sum(widths) > width:  # Equal columns, as Plotly wraps them.
        columns = max(int(width // max(widths)), 1)
        return -(-len(groups) // columns)
    rows, tallest, used = 0, 0, 0.0
    for names, entry in zip(groups, widths):
        if used and used + entry > width:
            rows, tallest, used = rows + tallest, 0, 0.0
        used += entry
        tallest = max(tallest, len(names))
    return rows + tallest


def _legend_groups(spec: dict) -> list:
    """The names in the legend, by legend group (a trace without one is its own group)."""
    entries: dict = {}
    for i, t in enumerate(spec.get("data", [])):
        if t.get("name") and t.get("showlegend", True):
            entries.setdefault(t.get("legendgroup") or f"trace {i}", []).append(t["name"])
    return list(entries.values())


def _clear_the_bottom(spec: dict, scale: float) -> None:
    """A legend under the plot goes below the axis labels and title, with room for its rows:
    placed as a share of the plot, it would cover the axis title when the text is larger."""
    layout = spec["layout"]
    legend = layout.get("legend") or {}
    if legend.get("orientation") != "h" or (legend.get("y") or 0) >= 0:
        return
    font = layout.get("font", {}).get("size", PLOTLY_FONT_PX * scale)
    axis_px = 5 * font  # Tick labels, then the axis title.
    margin = layout.setdefault("margin", {})
    before, tall = margin.get("b", PLOTLY_MARGIN_PX["b"]), layout["height"]
    margin["b"] = axis_px + _legend_rows(layout, _legend_groups(spec), font) * font * 1.6 + 8 * scale
    layout["height"] = tall + max(margin["b"] - before, 0)  # The page grows, not the plot shrinks.
    title = layout.get("title")
    if isinstance(title, dict) and title.get("yref") == "container" and "y" in title:  # As far from the top as before.
        layout["title"] = {**title, "y": 1 - (1 - title["y"]) * tall / layout["height"]}
    plot_px = layout["height"] - margin.get("t", PLOTLY_MARGIN_PX["t"]) - margin["b"]
    layout["legend"] = {**legend, "yanchor": "top", "y": -axis_px / max(plot_px, 1)}


def _clear_the_top(spec: dict, scale: float) -> None:
    """The title pinned to the top of the page with room for all its lines, then a legend
    above the plot with room for its rows: at PDF sizes they would cover each other and the
    plot."""
    layout = spec["layout"]
    font = layout.get("font", {}).get("size", PLOTLY_FONT_PX * scale)
    legend = layout.get("legend") or {}
    above = legend.get("orientation") == "h" and (legend.get("y") or 0) >= 1
    entries = _legend_groups(spec)
    shown = sum(len(names) for names in entries)
    legend_px = _legend_rows(layout, entries, font) * font * 1.6 + 8 * scale if above and shown > 1 else 0
    # Panel titles (make_subplots) sit just above the top panel: the legend goes above them.
    panel_titles = any(a.get("yref") == "paper" and (a.get("y") or 0) >= 0.99 and a.get("yanchor") == "bottom"
                       for a in layout.get("annotations", []))
    lift = font * 1.5 if legend_px and panel_titles else 0
    legend_px += lift
    title = layout.get("title") or {}
    if isinstance(title, str):
        title = {"text": title}
    text = title.get("text")
    if not text and not legend_px:
        return
    size = (title.get("font") or {}).get("size") or font * 17 / 12  # Plotly's title size.
    longest = max((len(re.sub(r"<[^>]*>", "", line)) for line in (text or "").split("<br>")), default=0)
    if longest * 0.56 * size > layout["width"] * 0.96:  # Wider than the page: smaller, not cut off.
        size = layout["width"] * 0.96 / (longest * 0.56)
        title = {**title, "font": {**(title.get("font") or {}), "size": size}}
    pad = 16 * scale
    title_px = size * 1.3 * (text.count("<br>") + 1) if text else 0
    margin = layout.setdefault("margin", {})
    needed = pad + title_px + 12 * scale + legend_px + (12 * scale if legend_px else 0)
    margin["t"] = max(margin.get("t", PLOTLY_MARGIN_PX["t"]), needed)
    if text:
        layout["title"] = {**title, "yref": "container", "y": 1 - pad / layout["height"], "yanchor": "top"}
    if above:  # Just above the plot (and its panel titles), under the title.
        plot_px = layout["height"] - margin["t"] - margin.get("b", PLOTLY_MARGIN_PX["b"])
        layout["legend"] = {**legend, "yanchor": "bottom", "y": 1.02 + lift / max(plot_px, 1)}


def _matplotlib_pdf(fig, scale: float) -> bytes:
    from matplotlib.lines import Line2D
    from matplotlib.text import Text

    texts = [(t, t.get_fontsize()) for t in fig.findobj(Text)]
    lines = [(line, line.get_linewidth(), line.get_markersize()) for line in fig.findobj(Line2D)]
    try:
        for text, size in texts:
            text.set_fontsize(size * scale)
        for line, width, marker in lines:
            line.set_linewidth(width * scale)
            line.set_markersize(marker * scale)
        buffer = io.BytesIO()
        fig.savefig(buffer, format="pdf", bbox_inches="tight")
        return buffer.getvalue()
    finally:  # The figure may be shown again; leave it as it was.
        for text, size in texts:
            text.set_fontsize(size)
        for line, width, marker in lines:
            line.set_linewidth(width)
            line.set_markersize(marker)


def figure_pdf(fig, context: str = DEFAULT_CONTEXT) -> bytes:
    """PDF bytes of a Plotly figure or a matplotlib figure, scaled for ``context``."""
    if context not in CONTEXTS:
        raise ValueError(f"Unknown context {context!r}; choose one of {', '.join(CONTEXTS)}.")
    if hasattr(fig, "savefig"):  # matplotlib needs nothing extra.
        return _matplotlib_pdf(fig, CONTEXTS[context])
    try:
        import kaleido
    except ImportError as exc:
        raise ExportError(PDF_HELP) from exc
    fig = scaled_figure(fig, context)
    try:
        if hasattr(kaleido, "calc_fig_sync"):
            # kaleido >= 1: works with plotly 5 and 6 (plotly 5's to_image does not).
            return kaleido.calc_fig_sync(fig, opts=dict(format="pdf"))
        return fig.to_image(format="pdf")  # kaleido 0.2 bundles its own Chromium.
    except Exception as exc:
        raise ExportError(f"{PDF_HELP}\n\nDetails: {exc}") from exc


def figures_pdf(figs, context: str = DEFAULT_CONTEXT) -> list:
    """PDF bytes for several Plotly figures, rendered with one browser when possible.

    Starting Chrome takes seconds; kaleido >= 1 renders a batch in one session.
    """
    if context not in CONTEXTS:
        raise ValueError(f"Unknown context {context!r}; choose one of {', '.join(CONTEXTS)}.")
    try:
        import kaleido
    except ImportError as exc:
        raise ExportError(PDF_HELP) from exc
    if not hasattr(kaleido, "write_fig_from_object_sync"):
        return [figure_pdf(fig, context) for fig in figs]
    import tempfile
    from pathlib import Path

    scaled = [scaled_figure(fig, context) for fig in figs]
    with tempfile.TemporaryDirectory(prefix="edalens-pdf-") as folder:
        paths = [Path(folder) / f"page-{i}.pdf" for i in range(len(scaled))]
        try:
            kaleido.write_fig_from_object_sync(
                [dict(fig=fig, path=path, opts=dict(format="pdf")) for fig, path in zip(scaled, paths)]
            )
            return [path.read_bytes() for path in paths]
        except Exception as exc:
            raise ExportError(f"{PDF_HELP}\n\nDetails: {exc}") from exc
