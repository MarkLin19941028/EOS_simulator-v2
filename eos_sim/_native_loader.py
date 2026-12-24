from __future__ import annotations

import importlib
import sys
from collections.abc import Callable
from types import ModuleType
from typing import Any

EXPECTED_ABI_VERSION: int = 1
_NATIVE_MODULE_NAME: str = "eos_sim._native"


def _rebuild_hint() -> str:
    if sys.platform == "darwin":
        return (
            "SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk "
            "maturin develop --release --manifest-path rust/eos_sim_native/Cargo.toml"
        )
    if sys.platform == "win32":
        return "maturin develop --release --manifest-path rust\\eos_sim_native\\Cargo.toml"
    return "maturin develop --release --manifest-path rust/eos_sim_native/Cargo.toml"


def load_native_module(
    *,
    importer: Callable[[str], Any] = importlib.import_module,
    expected_abi_version: int = EXPECTED_ABI_VERSION,
) -> ModuleType:
    """Import ``eos_sim._native`` and verify its ``ABI_VERSION``.

    Raises ``RuntimeError`` with a platform-specific ``maturin`` rebuild command
    instead of silently falling back to pure Python.
    """
    hint = _rebuild_hint()
    try:
        module: Any = importer(_NATIVE_MODULE_NAME)
    except ImportError as exc:
        raise RuntimeError(
            f"Native extension '{_NATIVE_MODULE_NAME}' is missing or failed to import. "
            f"Rebuild it with: {hint}"
        ) from exc

    actual_abi = getattr(module, "ABI_VERSION", None)
    if actual_abi != expected_abi_version:
        raise RuntimeError(
            f"Native extension '{_NATIVE_MODULE_NAME}' ABI_VERSION mismatch: "
            f"expected {expected_abi_version}, got {actual_abi!r}. "
            f"Rebuild it with: {hint}"
        )

    return module  # type: ignore[no-any-return]


def get_native_module() -> ModuleType:
    """Return the validated ``eos_sim._native`` extension module."""
    return load_native_module()
