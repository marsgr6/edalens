"""Start and stop a local EDALens Streamlit server from Python or the terminal.

The server binds to 127.0.0.1 only and runs the package's ``app.py``. Each server gets a random URL prefix, so readiness checks
cannot be answered by another process that already uses the port.
"""

from __future__ import annotations

import argparse
import atexit
import os
from pathlib import Path
import secrets
import signal
import socket
import subprocess
import sys
import tempfile
import time
from typing import Dict, List, Optional
import urllib.request
import weakref
import webbrowser

HOST = "127.0.0.1"
DEFAULT_PORT = 8501
PORT_SEARCH_LIMIT = 50  # Ports tried, starting at DEFAULT_PORT, when none is given.
STARTUP_TIMEOUT = 60.0
STOP_TIMEOUT = 10.0
LOG_TAIL_LINES = 20
# Same name as edalens.utils.report.REPORT_DIR_ENV; not imported to keep the launcher light.
REPORT_DIR_ENV = "EDALENS_REPORT_DIR"

_running: "weakref.WeakSet[EDALensServer]" = weakref.WeakSet()


class LaunchError(RuntimeError):
    """The EDALens server could not be started or did not become ready."""


def app_script() -> Path:
    """Return the routed app script inside the ``edalens`` package."""
    script = Path(__file__).resolve().parent / "app.py"
    if not script.is_file():
        raise LaunchError(f"EDALens app not found at {script}; reinstall edalens.")
    return script


def streamlit_command(script: Path, port: int, base: str) -> List[str]:
    # Command-line options take precedence over Streamlit config files and
    # environment variables, so user configuration cannot widen the bind address.
    return [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(script),
        "--server.address",
        HOST,
        "--server.port",
        str(port),
        "--server.headless",
        "true",
        "--server.baseUrlPath",
        base,
    ]


def port_is_free(port: int) -> bool:
    """Return whether ``port`` is unused on loopback and on all IPv4 addresses.

    Windows lets a loopback bind shadow an existing wildcard listener, so the
    wildcard address is probed too; the probe sockets never listen.
    """
    for address in (HOST, "0.0.0.0"):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            if os.name == "nt":
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            else:
                # Bind like Streamlit (Tornado) does: connections a stopped server left
                # in TIME_WAIT do not block it, while a live listener still does.
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind((address, port))
            except OSError:
                return False
    return True


def choose_port(port: Optional[int]) -> int:
    """Validate an explicit port, or find a free one starting at DEFAULT_PORT."""
    if port is not None:
        if not 1 <= port <= 65535:
            raise LaunchError(f"Port must be between 1 and 65535, not {port}.")
        if not port_is_free(port):
            raise LaunchError(
                f"Port {port} on {HOST} is already in use; "
                "choose another port or omit it to pick a free one."
            )
        return port
    for candidate in range(DEFAULT_PORT, DEFAULT_PORT + PORT_SEARCH_LIMIT):
        if port_is_free(candidate):
            return candidate
    raise LaunchError(
        f"No free port in {DEFAULT_PORT}-{DEFAULT_PORT + PORT_SEARCH_LIMIT - 1} "
        f"on {HOST}; pass an explicit port."
    )


def _is_healthy(url: str) -> bool:
    # Ignore proxy settings: the check must reach the loopback server directly.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url + "_stcore/health", timeout=2) as response:
            return response.status == 200 and response.read().strip() == b"ok"
    except OSError:  # URLError, HTTPError, refused or reset connections.
        return False


class EDALensServer:
    """Handle for one local EDALens server process started by this launcher."""

    def __init__(self, port: int, env: Optional[Dict[str, str]] = None) -> None:
        self.port = port
        self.env = dict(env or {})  # Extra environment variables for the app process.
        self.url = f"http://{HOST}:{port}/edalens-{secrets.token_hex(8)}/"
        self.log_path: Optional[Path] = None
        # Where the app's "Send to Python" button saves reports (see reports()).
        self.report_dir: Optional[Path] = None
        self._process: Optional[subprocess.Popen] = None
        self.data_path: Optional[Path] = (
            None  # A preloaded DataFrame (show(df)), deleted on stop.
        )

    @property
    def running(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def remove_data(self) -> None:
        if self.data_path is not None:
            try:
                self.data_path.unlink()
            except OSError:
                pass
            self.data_path = None

    def start(self, startup_timeout: float = STARTUP_TIMEOUT) -> "EDALensServer":
        """Start the server and return once it answers its health check."""
        if self._process is not None:
            raise LaunchError("This server was already started; call show() again.")
        base = self.url.rstrip("/").rsplit("/", 1)[1]
        script = app_script()
        log_fd, log_name = tempfile.mkstemp(prefix="edalens-", suffix=".log")
        self.log_path = Path(log_name)
        self.report_dir = Path(tempfile.mkdtemp(prefix="edalens-reports-"))
        if os.name == "nt":
            # Own process group: Ctrl+C in the caller's console does not reach it,
            # and stop() can send CTRL_BREAK_EVENT to this process alone.
            options = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
        else:
            options = {"start_new_session": True}
        with os.fdopen(log_fd, "wb") as log:
            # The app's directory as cwd keeps stray modules in the caller's
            # directory off sys.path; the app reads no cwd-relative files.
            self._process = subprocess.Popen(
                streamlit_command(script, self.port, base),
                cwd=script.parent,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                env={
                    **os.environ,
                    "PYTHONUNBUFFERED": "1",
                    # Streamlit puts the script's own folder (edalens/) on sys.path;
                    # its parent is needed to import edalens from a checkout.
                    "PYTHONPATH": os.pathsep.join(
                        filter(
                            None,
                            [str(script.parent.parent), os.environ.get("PYTHONPATH")],
                        )
                    ),
                    REPORT_DIR_ENV: str(self.report_dir),
                    **self.env,
                },
                **options,
            )
        _running.add(self)
        deadline = time.monotonic() + startup_timeout
        while not _is_healthy(self.url):
            code = self._process.poll()
            if code is not None:
                self._fail(f"EDALens exited with code {code} during startup.")
            if time.monotonic() >= deadline:
                self._terminate()
                self._fail(f"EDALens was not ready within {startup_timeout:g} s.")
            time.sleep(0.2)
        return self

    def reports(self) -> list:
        """Reports sent from the app's Report page ("Send to Python"), oldest first.

        They are ``edalens.Report`` objects: ``.save_html()``, ``.save_pdf()``, ``.add()``.
        The files stay in ``report_dir`` (a temporary folder) after the server stops.
        """
        from edalens.utils.report import Report

        if self.report_dir is None:
            return []
        return [Report.load(path) for path in sorted(self.report_dir.glob("*.json"))]

    def report(self):
        """The report most recently sent from the app's Report page."""
        reports = self.reports()
        if not reports:
            raise LookupError(
                "No report yet: in the app, add charts with ➕ Add to report, then open the "
                "Report page and click 💾 Send to Python."
            )
        return reports[-1]

    def wait(self) -> Optional[int]:
        """Block until the server exits; return its exit code."""
        if self._process is None:
            return None
        # Polling keeps Ctrl+C responsive; Windows cannot interrupt Popen.wait().
        while self._process.poll() is None:
            time.sleep(0.5)
        return self._process.returncode

    def stop(self, timeout: float = STOP_TIMEOUT) -> Optional[int]:
        """Stop the process started by this handle; safe to call repeatedly."""
        process = self._process
        self.remove_data()
        if process is None:
            return None
        exited_by_itself = process.poll() is not None
        if not exited_by_itself:
            self._terminate(timeout)
        _running.discard(self)
        if not exited_by_itself and process.returncode is not None:
            self._remove_log()
        return process.returncode

    def _terminate(self, timeout: float = STOP_TIMEOUT) -> None:
        process = self._process
        assert process is not None
        try:
            if os.name == "nt":
                process.send_signal(signal.CTRL_BREAK_EVENT)
            else:
                process.terminate()
        except OSError:  # No console to deliver CTRL_BREAK, or already exited.
            process.kill()
        try:
            process.wait(timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout)

    def _fail(self, message: str) -> None:
        _running.discard(self)
        lines = []
        if self.log_path is not None:
            lines = self.log_path.read_text(errors="replace").splitlines()
        tail = "\n".join(lines[-LOG_TAIL_LINES:])
        raise LaunchError(f"{message}\nLog: {self.log_path}\n{tail}".rstrip())

    def _remove_log(self) -> None:
        if self.log_path is not None:
            try:
                self.log_path.unlink()
            except OSError:
                pass

    def __enter__(self) -> "EDALensServer":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.stop()

    def __repr__(self) -> str:
        state = "running" if self.running else "stopped"
        return f"<EDALens server {self.url} ({state})>"

    def _repr_html_(self) -> str:
        state = "running" if self.running else "stopped"
        return f'EDALens server <a href="{self.url}" target="_blank">{self.url}</a> ({state})'


MODES = ("server", "browser")


def show(
    df=None,
    *,
    module: Optional[str] = None,
    mode: str = "server",
    port: Optional[int] = None,
    open_browser: bool = True,
    startup_timeout: float = STARTUP_TIMEOUT,
):
    """Start EDALens on localhost without blocking, open it in a browser tab and return its handle.

    ``df`` (a pandas DataFrame) is preloaded, as with ``walk(df)``.
    ``module`` opens one part of the app: ``"timeseries"`` (its sections are the
    menu), ``"visualization"`` or ``"statistics"`` (with Load data, missing-data
    imputation and the Report); None or ``"all"`` opens the whole app.
    ``mode="server"`` (default) runs a Streamlit server. ``mode="browser"`` serves
    the in-browser page (stlite: Python runs in the tab, as with
    ``walk(df, mode="browser")``) and needs no Streamlit process.

    ``port=None`` uses the first free port from 8501. Call ``.stop()`` on the
    returned handle, or use it as a context manager, to shut it down.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be 'server' or 'browser', not {mode!r}.")
    from edalens.utils.modules import MODULE_ENV, module_name

    module = module_name(module)
    if df is not None:
        import pandas as pd

        if isinstance(df, pd.Series):
            df = df.to_frame()
        if not isinstance(df, pd.DataFrame):
            raise TypeError(
                f"show() expects a pandas DataFrame or Series, not {type(df).__name__}."
            )
    if mode == "browser":
        from edalens.browser import serve_browser

        server = serve_browser(df, choose_port(port), module=module)
    else:
        env: Dict[str, str] = {MODULE_ENV: module} if module else {}
        data_path = None
        if df is not None:
            from edalens.notebook import PRESET_DATA_ENV, _write_data

            data_path = _write_data(df)
            env[PRESET_DATA_ENV] = str(data_path)
        server = EDALensServer(choose_port(port), env=env)
        server.data_path = data_path
        try:
            server.start(startup_timeout)
        except BaseException:
            server.remove_data()
            raise
    if open_browser:
        webbrowser.open(server.url)
    return server


@atexit.register
def _stop_all() -> None:
    for server in list(_running):
        server.stop()


def _interrupt(signum: int, frame: object) -> None:
    raise KeyboardInterrupt


def main(argv: Optional[List[str]] = None) -> int:
    from edalens import __version__

    parser = argparse.ArgumentParser(
        prog="edalens", description=f"Run EDALens locally on {HOST}."
    )
    parser.add_argument(
        "--port",
        type=int,
        help=f"port to use (default: first free port from {DEFAULT_PORT})",
    )
    parser.add_argument(
        "--no-browser",
        dest="open_browser",
        action="store_false",
        help="do not open a browser tab",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=STARTUP_TIMEOUT,
        help="seconds to wait for startup (default: %(default)s)",
    )
    parser.add_argument(
        "--browser",
        dest="mode",
        action="store_const",
        const="browser",
        default="server",
        help="browser mode: serve the in-browser app (Python runs in the tab with stlite; "
        "no Streamlit server, Prophet sections use a numpy version)",
    )
    parser.add_argument(
        "--data",
        metavar="CSV",
        help="CSV file (path or URL) to preload, as edalens.show(df) does",
    )
    parser.add_argument(
        "--module",
        metavar="NAME",
        help="open one part of the app: timeseries (its sections are the menu), visualization "
        "or statistics (with Load data, missing data and Report); default: the whole app",
    )
    parser.add_argument("--version", action="version", version=__version__)
    args = parser.parse_args(argv)
    from edalens.utils.modules import module_name

    try:
        args.module = module_name(args.module)
    except ValueError as error:
        parser.error(str(error))

    # Closing the terminal or a service manager's stop also shuts the server down.
    signals = [
        getattr(signal, name, None) for name in ("SIGTERM", "SIGHUP", "SIGBREAK")
    ]
    previous = {
        number: signal.signal(number, _interrupt)
        for number in signals
        if isinstance(number, signal.Signals)
    }
    try:
        return _run(args)
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)


def _run(args: argparse.Namespace) -> int:
    df = None
    if args.data:
        import pandas as pd

        try:
            df = pd.read_csv(args.data)
        except Exception as error:  # Missing file, bad URL, not a CSV...
            print(f"edalens: could not read {args.data}: {error}", file=sys.stderr)
            return 1
    browser = args.mode == "browser"
    label = f"EDALens {args.module}" if args.module else "EDALens"
    print(
        f"Starting {label}" + (" (browser mode)..." if browser else "..."), flush=True
    )
    try:
        server = show(
            df,
            module=args.module,
            mode=args.mode,
            port=args.port,
            open_browser=args.open_browser,
            startup_timeout=args.timeout,
        )
    except LaunchError as error:
        print(f"edalens: {error}", file=sys.stderr)
        return 1
    print(f"EDALens is running at {server.url}", flush=True)
    if browser:
        print(
            "Python runs in the browser tab; the first start downloads it (20-60 s).",
            flush=True,
        )
    print("Press Ctrl+C to stop.", flush=True)
    try:
        code = server.wait()
    except KeyboardInterrupt:
        server.stop()
        print("EDALens stopped.")
        return 0
    print(
        f"edalens: server exited with code {code}; log: {server.log_path}",
        file=sys.stderr,
    )
    return 1
