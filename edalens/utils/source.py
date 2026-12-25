"""The lines of exported code that load the data as the app has it; Streamlit-free.

- ``load_lines``: from the raw file, repeating the steps of the Load data, Missing Data
  and Statistics pages with ``eda.clean``. For data opened from a notebook, from that
  DataFrame. When where the data came from is not known, from the downloaded table.
- ``processed_lines``: from the downloaded table with pandas alone. A CSV file does not
  keep types, so they are written in the code where pandas would guess something else.
"""

from __future__ import annotations

import io
from collections.abc import Mapping
from typing import Any

import pandas as pd
from pandas.api import types as ptypes

from edalens.utils.apicode import LOAD_PROCESSED, PROCESSED_CSV, WIDTH, literal
from edalens.utils.data_processing import INDEX_SUFFIX, PRESET_DATA_LABEL

PLAIN_READ = f'df = pd.read_csv("{PROCESSED_CSV}")'
_COMMENT = LOAD_PROCESSED[len(PLAIN_READ):]
OPENED_FRAME = "# df: the DataFrame that EDALens was opened with."


def clean_line(first: str, steps=(), index_first: bool = False, then: str = "", comment: str = "") -> str:
    """``df = eda.clean(first, [steps])``, one step per line when it is long."""
    option = ", index_first=True" if index_first else ""
    steps = [literal(dict(step)) for step in steps]
    line = f"df = eda.clean({first}{', [' + ', '.join(steps) + ']' if steps else ''}{option}){then}"
    if steps and len(line) > WIDTH:
        body = "".join(f"    {step},\n" for step in steps)
        line = f"df = eda.clean({first}, [\n{body}]{option}){then}"
    return line + (f"  # {comment}" if comment else "")


def load_lines(state: Mapping[str, Any], by_date: bool = False) -> list:
    """Code that gives ``df`` as the session ``state`` has it. ``by_date``: with a row index
    of dates turned back into a column, as the Time Series page uses the data."""
    origin = str(state.get("last_uploaded_file") or "")
    index_first = origin.endswith(INDEX_SUFFIX)
    origin = origin.removesuffix(INDEX_SUFFIX)
    steps = state.get("operations") or []
    data = state.get("filtered_df")
    then = ""
    if by_date and data is not None and isinstance(data.index, pd.DatetimeIndex):
        then = ".reset_index()" if data.index.name else ".rename_axis('date').reset_index()"
    if origin == PRESET_DATA_LABEL:
        if not steps and not then:
            return [OPENED_FRAME]
        # Another name than df: the line can run again without repeating the steps.
        return [clean_line("raw", steps, then=then, comment="raw: the data that EDALens was opened with.")]
    if origin.lower().endswith(".csv"):
        remote = origin.lower().startswith(("http://", "https://"))
        return [clean_line(literal(origin), steps, index_first, then,
                           "" if remote else "Your file: next to this script, or with its folder.")]
    return processed_lines(data) if data is not None else [LOAD_PROCESSED]


def _read_back(values: pd.Series) -> tuple[bool, bool]:
    """Would pandas read this text column back as other values: (another type, a label as missing)?"""
    labels = pd.Series(pd.unique(values.dropna().astype(str)), dtype=object)
    labels = labels[labels != ""]
    if labels.empty:
        return False, False
    back = pd.read_csv(io.StringIO(labels.to_frame("v").to_csv(index=False)))["v"]
    lost = bool(back.isna().any())
    is_text = ptypes.is_object_dtype(back) or ptypes.is_string_dtype(back)
    return not is_text or (not lost and back.astype(str).tolist() != labels.tolist()), lost


def processed_lines(data: pd.DataFrame) -> list:
    """Code that reads the downloaded table (``data`` as a CSV file) with its types,
    category orders and dates. Plain ``read_csv`` when that is enough."""
    if data.index.name is not None and data.index.name not in data.columns:
        data = data.reset_index()  # Downloaded with its index.
    text, dates, orders, lost_label = [], [], [], False
    for column in data.columns:
        values = data[column]
        if ptypes.is_datetime64_any_dtype(values):
            dates.append(str(column))
            continue
        is_category = isinstance(values.dtype, pd.CategoricalDtype)
        if not is_category and (ptypes.is_numeric_dtype(values) or ptypes.is_bool_dtype(values)):
            continue
        other_type, lost = _read_back(values)
        lost_label |= lost
        if other_type or lost:
            text.append(str(column))
        if is_category:
            name = literal(str(column))
            order = literal([str(c) for c in values.cat.categories])
            orders.append(f"df[{name}] = pd.Categorical(df[{name}], {order}, ordered={bool(values.cat.ordered)})")
    options = []
    if text:
        options.append(f"dtype={{{', '.join(f'{literal(c)}: str' for c in text)}}}")
    if dates:
        options.append(f"parse_dates={literal(dates)}")
    if lost_label:  # A label such as "NA" or "None" is not a missing value.
        options.append('keep_default_na=False, na_values=[""]')
    if not options and not orders:
        return [LOAD_PROCESSED]
    return [PLAIN_READ[:-1] + "".join(f", {o}" for o in options) + ")" + _COMMENT, *orders]
