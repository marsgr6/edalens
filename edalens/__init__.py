"""Local launcher for the EDALens Streamlit app.

>>> import edalens
>>> app = edalens.show()  # returns once the server is ready; does not block
>>> app.url
>>> app.stop()

``edalens.show(df, mode="browser")`` (or ``edalens --browser``) runs it in the browser tab instead.
In Jupyter, ``edalens.walk(df)`` shows the app inside the notebook with ``df`` loaded;
``edalens.walk(df, mode="browser")`` runs it in the browser with no server (pygwalker style).
In Google Colab, ``edalens.run_colab()`` also opens a public localtunnel link.
Charts saved in the app's Report page come back with ``app.report()`` (an ``edalens.Report``).

The analyses also run as plain functions, with no server: ``edalens.viz`` (plots),
``edalens.stats`` (statistics) and ``edalens.ts`` (time series); each returns an ``edalens.Result``.
``edalens.clean(data, steps)`` repeats the app's cleaning steps.
``edalens.interact(tool, df)`` adds notebook controls (needs ipywidgets).
"""

from importlib.metadata import PackageNotFoundError, version

from edalens.browser import BrowserApp
from edalens.colab import ColabApp, run_colab
from edalens.launcher import EDALensServer, LaunchError, show
from edalens.notebook import NotebookApp, walk
from edalens.utils.report import Report

try:
    __version__ = version("edalens")
except PackageNotFoundError:  # Imported from a checkout without installation.
    __version__ = "0+unknown"

__all__ = [
    "BrowserApp",
    "ColabApp",
    "EDALensServer",
    "LaunchError",
    "NotebookApp",
    "Report",
    "run_colab",
    "show",
    "walk",
    "__version__",
    "EDALensError",
    "Result",
    "clean",
    "interact",
    "stats",
    "tools",
    "ts",
    "viz",
]

_LAZY = {  # Loaded on first use, so `import edalens` stays light.
    "ts": ("edalens.ts", None),
    "stats": ("edalens.stats", None),
    "viz": ("edalens.viz", None),
    "tools": ("edalens.tools", None),
    "widgets": ("edalens.widgets", None),
    "interact": ("edalens.widgets", "interact"),
    "clean": ("edalens.cleaning", "clean"),
    "Result": ("edalens.result", "Result"),
    "EDALensError": ("edalens.result", "EDALensError"),
}


def __getattr__(name):
    if name not in _LAZY:
        raise AttributeError(f"module 'edalens' has no attribute {name!r}")
    from importlib import import_module

    module, attribute = _LAZY[name]
    value = import_module(module)
    return getattr(value, attribute) if attribute else value
