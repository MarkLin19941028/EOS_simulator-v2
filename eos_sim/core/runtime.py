"""Runtime path resolution and cache helpers for dev and PyInstaller frozen environments."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile


def is_frozen() -> bool:
    """Return True when running inside a PyInstaller frozen bundle."""
    return bool(getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"))


def get_bundle_dir() -> Path:
    """Return the read-only bundle directory (_MEIPASS when frozen, repo root otherwise)."""
    if is_frozen():
        return Path(str(getattr(sys, "_MEIPASS"))).resolve()
    return Path(__file__).resolve().parents[2]


def get_external_dir() -> Path:
    """Return the external directory beside the executable (or repo root in dev)."""
    override = os.environ.get("EOS_SIM_APP_DIR", "").strip()
    if override:
        return Path(override).resolve()
    if is_frozen():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2]


def resolve_por_path() -> Path:
    """Resolve POR.txt, preferring an external file beside the executable over bundled default."""
    external_por = get_external_dir() / "POR.txt"
    if external_por.is_file():
        return external_por
    return get_bundle_dir() / "POR.txt"


def _is_writable_dir(path: Path) -> bool:
    """Return True if path exists (or can be created) and accepts file writes."""
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return True
    except OSError:
        return False


def get_app_cache_dir(app_name: str = "EOS_Simulator") -> Path:
    """Return a writable per-user cache directory for Numba JIT and Matplotlib."""
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache"))

    candidate = base / app_name
    if _is_writable_dir(candidate):
        return candidate

    fallback = Path(tempfile.gettempdir()) / app_name
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback


def numba_cache_enabled(module_file: str) -> bool:
    """Return True only when Numba can safely locate the module source file for disk caching."""
    disable_flag = os.environ.get("EOS_SIM_DISABLE_NUMBA_CACHE", "").strip().lower()
    if disable_flag in {"1", "true", "yes"}:
        return False
    return Path(module_file).is_file()
