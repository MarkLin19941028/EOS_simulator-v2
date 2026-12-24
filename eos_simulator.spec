# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for EOS Simulator v2 (defaults to --onedir; supports EOS_BUILD_MODE=onefile)."""

from __future__ import annotations

import os
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_submodules, copy_metadata

_ROOT = Path(SPECPATH).resolve()
_BUILD_MODE = os.environ.get("EOS_BUILD_MODE", "onedir").strip().lower()
if _BUILD_MODE not in {"onedir", "onefile"}:
    raise ValueError(f"Unsupported EOS_BUILD_MODE={_BUILD_MODE!r}; expected 'onedir' or 'onefile'")


def _collect_package_sources(pkg_dir: Path, dest_root: str) -> list[tuple[str, str]]:
    """Collect .py source files for Streamlit app loading without __pycache__."""
    collected: list[tuple[str, str]] = []
    for path in pkg_dir.rglob("*"):
        if not path.is_file():
            continue
        if "__pycache__" in path.parts or path.suffix in {".pyc", ".pyo", ".so", ".pyd", ".dll", ".dylib"}:
            continue
        rel_parent = path.relative_to(pkg_dir).parent
        dest_dir = dest_root if str(rel_parent) == "." else f"{dest_root}/{rel_parent.as_posix()}"
        collected.append((str(path), dest_dir))
    return collected


def _collect_native_binaries(pkg_dir: Path, dest_root: str) -> list[tuple[str, str]]:
    """Collect compiled eos_sim._native extension binary (.so / .pyd)."""
    collected = [
        (str(path), dest_root)
        for path in sorted(pkg_dir.iterdir())
        if path.is_file() and path.name.startswith("_native") and path.suffix in {".so", ".pyd"}
    ]
    if not collected:
        raise FileNotFoundError(
            f"Could not find compiled eos_sim._native binary in {pkg_dir}. "
            "Run 'maturin develop --release --manifest-path rust/eos_sim_native/Cargo.toml' first."
        )
    return collected


datas: list[tuple[str, str]] = []
binaries: list[tuple[str, str]] = []
hiddenimports: list[str] = [
    "tkinter",
    "tkinter.filedialog",
]

for pkg_name in (
    "streamlit",
    "matplotlib",
    "plotly",
    "optuna",
    "cv2",
):
    pkg_datas, pkg_bins, pkg_hidden = collect_all(pkg_name)
    datas.extend(pkg_datas)
    binaries.extend(pkg_bins)
    hiddenimports.extend(pkg_hidden)

for meta_pkg in ("streamlit", "optuna"):
    datas.extend(copy_metadata(meta_pkg))

hiddenimports.extend(collect_submodules("eos_sim"))
datas.extend(_collect_package_sources(_ROOT / "eos_sim", "eos_sim"))
binaries.extend(_collect_native_binaries(_ROOT / "eos_sim", "eos_sim"))

for por_name in ("POR.json", "POR.txt"):
    por_file = _ROOT / por_name
    if por_file.is_file():
        datas.append((str(por_file), "."))


a = Analysis(
    [str(_ROOT / "main.py")],
    pathex=[str(_ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=sorted(set(hiddenimports)),
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    # pydeck is unused; pyarrow is required at runtime by Streamlit st.dataframe() in eos_sim/ui/app.py.
    excludes=["pytest", "_pytest", "mypy", "pydeck"],
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

if _BUILD_MODE == "onefile":
    exe = EXE(
        pyz,
        a.scripts,
        a.binaries,
        a.datas,
        [],
        name="EOS_Simulator",
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        upx_exclude=[],
        runtime_tmpdir=None,
        console=True,
        disable_windowed_traceback=False,
        argv_emulation=False,
        target_arch=None,
        codesign_identity=None,
        entitlements_file=None,
    )
else:
    exe = EXE(
        pyz,
        a.scripts,
        [],
        exclude_binaries=True,
        name="EOS_Simulator",
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        console=True,
        disable_windowed_traceback=False,
        argv_emulation=False,
        target_arch=None,
        codesign_identity=None,
        entitlements_file=None,
    )
    coll = COLLECT(
        exe,
        a.binaries,
        a.datas,
        strip=False,
        upx=False,
        upx_exclude=[],
        name="EOS_Simulator",
    )
