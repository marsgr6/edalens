"""Shared test setup."""

import os

# Loaded before any test fakes the browser's platform (sys.platform = "emscripten"):
# urllib3 would otherwise look for browser-only modules on its first import.
import requests  # noqa: E402, F401

# App tests look for Streamlit's exception element: let errors through as tracebacks
# instead of the app's short summary (edalens.app.main).
os.environ.setdefault("EDALENS_RAISE_ERRORS", "1")
