"""The first difference between two Plotly figures (as decoded JSON): numbers and labels, never pixels."""
import base64, re
import numpy as np

TOL = 1e-9

def decode(v):
    if isinstance(v, dict) and "bdata" in v:
        a = np.frombuffer(base64.b64decode(v["bdata"]), dtype=np.dtype(v["dtype"]))
        return a.reshape([int(s) for s in str(v["shape"]).split(",")]) if "shape" in v else a
    if isinstance(v, dict):
        return {k: decode(x) for k, x in v.items()}
    return v

def diff(a, b, path=""):
    """The first difference between two decoded values, or None; numbers within TOL (relative)."""
    a, b = decode(a), decode(b)
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k == "uid":
                continue
            if k not in a or k not in b:
                return f"{path}.{k}: only in {'page' if k in a else 'script'}"
            d = diff(a[k], b[k], f"{path}.{k}")
            if d:
                return d
        return None
    if isinstance(a, (list, np.ndarray)) and isinstance(b, (list, np.ndarray)):
        if len(a) != len(b):
            return f"{path}: {len(a)} values in the page, {len(b)} in the script"
        try:
            x, y = np.asarray(a, float), np.asarray(b, float)
            if x.shape == y.shape:
                bad = ~np.isclose(x, y, rtol=TOL, atol=1e-12, equal_nan=True)
                return f"{path}: {bad.sum()} of {x.size} numbers differ, by up to {np.nanmax(np.abs(x - y)):.3g}" if bad.any() else None
        except (TypeError, ValueError):
            pass
        for i, (x, y) in enumerate(zip(a, b)):
            d = diff(x, y, f"{path}[{i}]")
            if d:
                return d
        return None
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return None if np.isclose(a, b, rtol=TOL, atol=1e-12, equal_nan=True) else f"{path}: {a} and {b}"
    if isinstance(a, str) and PLACEHOLDER.fullmatch(a) and "color" in path:
        return None
    return None if a == b else f"{path}: {str(a)[:60]!r} and {str(b)[:60]!r}"

PLACEHOLDER = re.compile(r"#0000[0-9a-f]{2}")  # Streamlit's stand-ins for its theme colours, replaced in the browser.
