"""Shared test setup."""

import os

# App tests look for Streamlit's exception element: let errors through as tracebacks
# instead of the app's short summary (edalens.app.main).
os.environ.setdefault("EDALENS_RAISE_ERRORS", "1")
