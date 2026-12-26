# Architecture

EDALens has two layers in one package:

- **The analysis API**: `edalens.viz`, `edalens.stats` and `edalens.ts`. Plain Python
  functions that take data and options and return a `Result`. They do not import
  Streamlit.
- **The front-ends**: the Streamlit app (`edalens/app.py` and `edalens/views/`), run by a
  local server or inside the browser, and the notebook controls (`edalens.interact`).
  They collect the options, call the API and draw the `Result`.

```
 Streamlit app (views/)      notebook controls (widgets.py)      your script or notebook
          │                             │                                  │
          └──────────────┬──────────────┴──────────────────────────────────┘
                         ▼
        edalens.viz   edalens.stats   edalens.ts        (options listed in tools.py)
                         ▼
        Result: figures, tables, values, notes          (result.py)
                         ▼
        charts · Python code · Report (HTML, PDF, JSON, .py)
```

So the app and a script run the same analysis code, and the app can write the call that
recreates a result. There is no backend or database: the app's data lives in the
Streamlit session (`st.session_state`) and is lost when the browser session ends, unless
the user saves it to a session file.

Loading, cleaning and imputing (`utils/data_processing.py`) are steps the app records;
`eda.clean(data, steps)` (`cleaning.py`) repeats them, and the generated code starts with
that call (`utils/source.py` writes it).

## The analysis API

| Module | Functions |
|---|---|
| `viz.py` | `bars`, `boxes`, `catplot`, `histogram`, `density`, `ridges`, `scatter`, `pairplot`, `heatmap`, `lineplot`, `candlestick`, `waterfall`, `missing`; shortcuts `density2d` and `regression` (scatter), `correlation` and `clustermap` (heatmap) |
| `stats.py` | `summary`, `compare`, `paired`, `association`, `correlations`, `cramers_v`, `outliers`, `pca`, `fit_distribution`, `probability` |
| `ts.py` | `prepare` (returns a `TimeSeries`), then `plot`, `decompose`, `anomalies`, `profiles`, `calendar`, `heatmap_profiles`, `forecast`, `changepoints`, `trend` |
| `cleaning.py` | `clean`: a CSV file or DataFrame after the app's recorded steps |
| `result.py` | `Result` (named figures, tables, values and notes; shows itself in a notebook, saves as HTML), `Note`, `EDALensError` |
| `tools.py` | The registry: every function above with its options, choices and ranges. The notebook controls are built from it, and a test checks that it matches the functions' signatures |
| `widgets.py` | `interact`: ipywidgets controls for any registered function |

`import edalens` stays light: these modules load on first use.

## The app's request flow

Streamlit re-runs the whole script on every interaction:

```
streamlit run edalens/app.py      (or the root my_viz_plotly.py wrapper)
        │
        ▼
edalens.app.main()                 unexpected errors become a short message
  ├─ current_module()              the whole app, or one module (EDALENS_MODULE, ?module=)
  ├─ keep.start_run()              controls keep their choices across pages
  ├─ sidebar menu: Load data | Missing Data Imputation | Statistics | Visualization
  │                | Time Series | Report | About
  └─ show_page(): imports the selected view and calls it
```

Views are imported when their page opens, so heavy libraries (Prophet, statsmodels) load
only when needed.

## Local launcher

`edalens/launcher.py` (the `edalens` console script, `python -m edalens`, and
`edalens.show()`) does not import the app. It starts `sys.executable -m streamlit
run <installed edalens/app.py>` as a child process bound to `127.0.0.1`, with
headless mode and a random `server.baseUrlPath` (`edalens-<token>`) passed on the
command line, so config files cannot widen the bind address. The child runs with the app's
install directory as its working directory, so modules in the caller's directory
are not imported, and logs to a temporary file.

- **Port:** an explicit port must be free on `127.0.0.1` and `0.0.0.0`;
  otherwise the first free port from 8501 is used.
- **Readiness:** success is reported only after `<prefix>/_stcore/health`
  answers `ok`. The prefix means another server on the same port cannot satisfy
  the check. If the child exits or times out, `LaunchError` includes the log tail.
- **Shutdown:** `stop()` signals only the `Popen` it created (CTRL_BREAK on
  Windows in a separate process group, SIGTERM on POSIX), kills it after 10 s,
  and removes the log. An `atexit` hook stops servers left running. The CLI
  turns Ctrl+C, SIGTERM, SIGHUP, and SIGBREAK into the same shutdown.

## Ways to run it

| Entry point | How it runs |
|---|---|
| `edalens`, `edalens.show(df)` | `launcher.py`: a local server, in a browser tab |
| `edalens.walk(df)` | `notebook.py`: the same server, in an iframe in the notebook |
| `mode="browser"` | `browser.py`: no Python server; stlite (Streamlit on Pyodide) runs the app's files in the browser. Prophet cannot run there, so `utils/prophet_lite.py` replaces it |
| `edalens.run_colab()` | `colab.py`: a server in Google Colab behind a localtunnel link |

## Modules under the app

| File | Responsibility |
|---|---|
| `app.py` | Entry point and page router |
| `views/home.py` | Load data page: CSV upload or link, cleaning steps, undo, preview, download |
| `views/missing_data.py` | Missing-value table, dropping and imputing |
| `views/statistics.py` | Controls for `edalens.stats` |
| `views/visualization.py` | Controls for `edalens.viz` |
| `views/time_series.py` | Controls for `edalens.ts`, and its own optional data loader |
| `views/report.py`, `views/session.py`, `views/about.py` | Report page, session panel, manual |
| `utils/data_processing.py` | Every cleaning operation, replay, undo and atomic session updates |
| `utils/apicode.py`, `utils/codegen.py` | The generated Python: EDALens calls, and Plotly Express code for some charts |
| `utils/report.py` | `edalens.Report`: saved charts as HTML, PDF, JSON or a Python script |
| `utils/session.py` | Session files (data, operations, plot settings, report) |
| `utils/remember.py` | The last forecast and changepoint result, reused while data and options stay the same |
| `utils/keep.py`, `utils/ui.py`, `utils/modules.py` | Kept controls, shared page helpers, module names |
| `utils/plot_utils.py`, `utils/ts_figures.py`, `utils/stats_figures.py` | Figure builders |
| `utils/stats.py`, `utils/pca.py`, `utils/fitting.py`, `utils/forecasting.py`, `utils/prophet_lite.py` | Computations |
| `utils/categories.py`, `utils/export.py` | Category orders; PDF export |

Except for `ui.py`, `keep.py` and the views, these modules do not import Streamlit.

## Session state

| Key | Meaning |
|---|---|
| `raw_df` | Data exactly as loaded |
| `filtered_df` | Working dataset, used by Statistics and Visualization, and by Time Series unless a file is loaded there |
| `data_version` | Counter raised when the working data changes, so controls and Time Series follow it |
| `current_numeric_cols`, `current_categorical_cols` | Column roles, recomputed after each operation |
| `operations` | Operation history, so `filtered_df == apply_operations(raw_df, operations)` |
| `enable_operation_tracking` | Replay mode; also shows Undo and the history |
| `category_orders` | The user's category orders, shared by every plot |
| `viz_state` | Plot type and role mapping |
| `df` | Time Series only: the data indexed by date |

### Where Time Series gets its data

The page starts from the Load data page's dataset when it has a date column: it detects
the column and the day/month order, and follows later cleaning steps
(`_use_loaded_data`). Its own Load Data section can read another file or link instead;
that file then stays until another one is loaded. In the Time Series module there is no
Load data page, so that section is the way in.

## Operation log and undo

Every Home and Missing Data action calls
`utils.data_processing.run_operation(st.session_state, operation)`:

- **Direct mode (default):** the operation is applied to the current
  `filtered_df` with `apply_operation`.
- **Tracking mode:** the full history plus the new operation is replayed from
  `raw_df` with `apply_operations`, which calls `apply_operation` per step.

Both modes use the same per-operation code and always append to `operations`,
so turning tracking on later replays the same result. “Undo Last Operation”
calls `undo_last_operation`, which replays all but the last step; undoing the
only step restores `raw_df`, and the data stays loaded.

**Atomic failures.** Operations never mutate their input. Invalid requests and
pandas/scikit-learn errors raise `OperationError`; replay names the failing
step. The new frame, history, column-type lists, and `is_imputed` are written
only after success, so a failure leaves the last valid state unchanged and the
view shows `st.error` instead of a success message.

**Read-only consumers.** Visualization and the Missing Data overview work on
`filtered_df.copy()`; only `run_operation`, `undo_last_operation`, and the
loaders write the working frame.

Supported operation types:

| `type` | Payload | Effect |
|---|---|---|
| `select_columns` | `columns` | Keep these columns in their existing order |
| `rename_columns` | `mapping` | Rename; empty or repeated names fail |
| `cast_types` | `numeric_cols`, `categorical_cols` | Numeric keeps existing numeric dtypes and coerces the rest; categorical becomes text with missing values kept |
| `to_datetime` | `column`, `dayfirst` | Parse a date column |
| `date_features` | `date_column`, `dayfirst` | Add Year, Month, Day, DayOfWeek and Hour |
| `filter_rows` | `column`, `values` or a range | Keep matching rows |
| `bin_numeric` | `column`, `bins`, `name` | Numbers into intervals |
| `recode_values` | `column`, `mapping` | Replace or merge labels |
| `category_order` | `column`, the order | Fix the order of a text column's labels |
| `subsample` | `sample_pct` | A random sample (`random_state=42`) in the original row order |
| `melt` | `id_vars` | Wide to long |
| `set_index`, `reset_index` | `column` | Use a column as the row index, or move it back |
| `drop_duplicates` | none | Remove repeated rows |
| `remove_nan` | none | `dropna()`; fails if it would remove every row |
| `drop_columns_missing` | `max_pct` | Drop columns with more missing values than this |
| `impute` | method and columns | See below |
| `remove_outliers` | `columns`, `method`, `threshold` | Drop rows flagged by IQR or z-score |
| `pca_scores` | `columns` and options | Add PC1, PC2… as columns |

**Imputation rules.** Numeric columns other than booleans are KNN features
(`KNNImputer(n_neighbors=5)`); only columns with missing values are replaced.
Integer columns that receive imputed values become float (`Int*` → `Float64`,
NumPy ints → `float64`) so fractional means are kept; float dtypes are kept.
Text, `category`, and nullable boolean columns use their most frequent value
(first after pandas' sort on ties). Datetime-like and all-missing columns are
left unchanged, and the page warns that they still contain missing values.
Column order, index, and the dtypes of unchanged columns are preserved. Empty
frames pass through unchanged.

Add new operation types only to `_HANDLERS` in `edalens/utils/data_processing.py`, with
tests for direct execution, replay and source preservation.

## From a result to code

A `Result` keeps the tool's name and every option (`params`). `apicode.result_code` turns
them into a call, leaving out options equal to the function's defaults, with the lines
that load the data first. `viz` functions carry their call in `values["code"]`. Items
added to a report keep their code, so `Report.to_python()` can write one script that
recomputes them.

`tests/test_apicode.py` and `tests/test_codegen.py` run the generated code and compare it
with what the app shows.

## Deployment

`.github/workflows/validate.yml` runs the validation gates on pull requests and on pushes
to `main`; `tests.yml` runs the test suite on every supported Python version; and
`publish.yml` publishes to PyPI from a version tag. No workflow deploys the app:
`scripts/build_deployment.py` builds an allowlisted `dist/release.zip` for hosting it.
