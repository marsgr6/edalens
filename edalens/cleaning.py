"""The app's cleaning steps as a plain function.

>>> import edalens as eda
>>> df = eda.clean("cars.csv", [
...     {"type": "cast_types", "numeric_cols": [], "categorical_cols": ["cylinders"]},
...     {"type": "filter_rows", "column": "origin", "values": ["usa", "japan"]},
... ])

The code that the app shows under its charts starts with this call.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from typing import Any, Union

import pandas as pd

from edalens.result import EDALensError
from edalens.utils.data_processing import OperationError, apply_operations, read_csv

__all__ = ["clean"]


def clean(
    data: Union[pd.DataFrame, str, os.PathLike],
    steps: Sequence[Mapping[str, Any]] = (),
    *,
    index_first: bool = False,
) -> pd.DataFrame:
    """``data`` after ``steps``, the same steps in the same order as the app's history.

    ``data``: a DataFrame (never changed) or the path or address of a CSV file, read as the
    app reads it: cells such as "missing", "n/a" or "-" are missing values. ``steps``: one
    dictionary per step, as the app writes them. ``index_first``: the file's first column
    is the row index.
    """
    if isinstance(data, (str, os.PathLike)) or hasattr(data, "read"):
        data, _ = read_csv(data, index_first)
    elif not isinstance(data, pd.DataFrame):
        raise EDALensError(
            f"Expected a DataFrame or a CSV file, not {type(data).__name__}."
        )
    try:
        return apply_operations(data, steps)
    except OperationError as exc:
        raise EDALensError(str(exc)) from exc
