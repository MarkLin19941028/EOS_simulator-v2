"""PyInstaller and standalone launcher entrypoint for EOS Simulator v2."""

from __future__ import annotations

import argparse
from collections.abc import MutableMapping, Sequence
import multiprocessing
import os
from pathlib import Path
import socket
import sys
import threading
import time
import webbrowser

from eos_sim.core.runtime import get_app_cache_dir, get_bundle_dir, get_external_dir


def configure_no_proxy(environ: MutableMapping[str, str] | None = None) -> None:
    """Ensure NO_PROXY and no_proxy include localhost and 127.0.0.1 while keeping existing rules."""
    env = os.environ if environ is None else environ
    required = ("localhost", "127.0.0.1")
    for key in ("NO_PROXY", "no_proxy"):
        raw = env.get(key, "")
        existing = [item.strip() for item in raw.split(",") if item.strip()]
        seen_lower = {item.lower() for item in existing}
        merged = list(existing)
        for host in required:
            if host.lower() not in seen_lower:
                merged.append(host)
                seen_lower.add(host.lower())
        env[key] = ",".join(merged)


def configure_runtime_env(environ: MutableMapping[str, str] | None = None) -> None:
    """Prepare proxy bypass, writable cache directories, and sys.path before importing Streamlit."""
    env = os.environ if environ is None else environ
    configure_no_proxy(env)
    env.setdefault("EOS_SIM_APP_DIR", str(get_external_dir()))

    cache_root = get_app_cache_dir()
    numba_cache = cache_root / "numba_cache"
    mpl_cache = cache_root / "mplconfig"
    for folder in (numba_cache, mpl_cache):
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass

    env.setdefault("NUMBA_CACHE_DIR", str(numba_cache))
    env.setdefault("MPLCONFIGDIR", str(mpl_cache))

    bundle_dir_str = str(get_bundle_dir())
    if bundle_dir_str not in sys.path:
        sys.path.insert(0, bundle_dir_str)


def find_available_port(
    host: str = "127.0.0.1",
    preferred_port: int = 8501,
    max_attempts: int = 20,
) -> int:
    """Return preferred_port if free, else probe subsequent ports before falling back to ephemeral."""
    for offset in range(max(1, max_attempts)):
        candidate = preferred_port + offset
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind((host, candidate))
                return candidate
            except OSError:
                continue

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def build_streamlit_args(
    app_script: Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8501,
) -> list[str]:
    """Build Streamlit CLI argv safe for frozen PyInstaller execution."""
    return [
        "streamlit",
        "run",
        str(app_script),
        "--global.developmentMode=false",
        f"--server.address={host}",
        f"--server.port={port}",
        "--server.headless=true",
        "--server.fileWatcherType=none",
        "--browser.gatherUsageStats=false",
    ]


def _open_browser_when_ready(host: str, port: int, timeout_s: float = 30.0) -> None:
    """Poll local TCP socket until Streamlit accepts connections, then open the browser."""
    deadline = time.monotonic() + timeout_s
    url = f"http://{host}:{port}"
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((host, port), timeout=0.5):
                webbrowser.open(url)
                return
        except OSError:
            time.sleep(0.25)


def _run_save_dialog_helper(argv: Sequence[str]) -> int:
    """Open a native Tkinter Save-As dialog for frozen subprocess calls."""
    if len(argv) < 3:
        return 2
    prompt, default_name, ext = argv[0], argv[1], argv[2]
    try:
        import tkinter as tk
        from tkinter import filedialog
    except Exception:
        return 1

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    selected = filedialog.asksaveasfilename(
        title=prompt,
        initialfile=default_name,
        defaultextension=ext,
    )
    root.destroy()
    print(selected or "")
    return 0


def launch_app(argv: Sequence[str] | None = None) -> int:
    """Configure environment, launch Streamlit UI server, and open the local browser."""
    parser = argparse.ArgumentParser(description="EOS Simulator v2 Desktop Launcher")
    parser.add_argument("--port", type=int, default=8501, help="Preferred local HTTP port")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open web browser")
    args, _unknown = parser.parse_known_args(list(argv) if argv is not None else None)

    configure_runtime_env()

    app_script = get_bundle_dir() / "eos_sim" / "ui" / "app.py"
    if not app_script.is_file():
        print(f"ERROR: Could not locate Streamlit app script at {app_script}", file=sys.stderr)
        return 1

    host = "127.0.0.1"
    port = find_available_port(host=host, preferred_port=int(args.port))
    url = f"http://{host}:{port}"

    print("=" * 60, flush=True)
    print("EOS Simulator v2", flush=True)
    print(f"Starting local server at {url}", flush=True)
    print(f"External config/POR dir : {get_external_dir()}", flush=True)
    print("Close this window (or press Ctrl+C) to stop the server.", flush=True)
    print("=" * 60, flush=True)

    if not args.no_browser:
        threading.Thread(
            target=_open_browser_when_ready,
            args=(host, port),
            daemon=True,
        ).start()

    # Import Streamlit lazily after NO_PROXY / cache env vars are configured.
    from streamlit.web import cli as stcli

    sys.argv = build_streamlit_args(app_script, host=host, port=port)
    stcli.main()
    return 0


if __name__ == "__main__":
    multiprocessing.freeze_support()
    if len(sys.argv) >= 2 and sys.argv[1] == "--_eos-save-dialog":
        raise SystemExit(_run_save_dialog_helper(sys.argv[2:]))
    raise SystemExit(launch_app())
