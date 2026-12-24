"""Unit tests for PyInstaller runtime path resolution, launcher configuration, and frozen hooks."""

from __future__ import annotations

from pathlib import Path
import socket
import subprocess
import sys

import pytest

import eos_sim.core.runtime as runtime

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import main as launcher


def test_resolve_por_path_dev_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EOS_SIM_APP_DIR", raising=False)
    monkeypatch.setattr(runtime, "is_frozen", lambda: False)
    resolved = runtime.resolve_por_path()
    assert resolved == Path(__file__).resolve().parents[1] / "POR.json"


def test_resolve_por_path_prefers_json_over_txt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle_dir = tmp_path / "bundle"
    ext_dir = tmp_path / "ext"
    bundle_dir.mkdir()
    ext_dir.mkdir()
    (bundle_dir / "POR.txt").write_text("[GLOBAL]\n", encoding="utf-8")
    bundle_json = bundle_dir / "POR.json"
    bundle_json.write_text("{}", encoding="utf-8")

    monkeypatch.setenv("EOS_SIM_APP_DIR", str(ext_dir))
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(bundle_dir), raising=False)

    assert runtime.resolve_por_path() == bundle_json.resolve()

    ext_json = ext_dir / "POR.json"
    ext_json.write_text("{}", encoding="utf-8")
    assert runtime.resolve_por_path() == ext_json.resolve()


def test_resolve_por_path_frozen_bundled_and_external_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle_dir = tmp_path / "_MEI_bundle"
    ext_dir = tmp_path / "app_dir"
    bundle_dir.mkdir()
    ext_dir.mkdir()
    bundled_por = bundle_dir / "POR.txt"
    bundled_por.write_text("[GLOBAL]\n", encoding="utf-8")

    monkeypatch.setenv("EOS_SIM_APP_DIR", str(ext_dir))
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(bundle_dir), raising=False)

    # Falls back to bundled POR.txt when external POR.txt does not exist.
    assert runtime.resolve_por_path() == bundled_por.resolve()

    # External POR.txt beside the executable overrides the bundled default.
    external_por = ext_dir / "POR.txt"
    external_por.write_text("[GLOBAL]\n", encoding="utf-8")
    assert runtime.resolve_por_path() == external_por.resolve()


def test_configure_runtime_env_sets_mplconfigdir_without_numba_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_root = tmp_path / "cache"
    ext_dir = tmp_path / "ext"
    ext_dir.mkdir()

    monkeypatch.setenv("EOS_SIM_APP_DIR", str(ext_dir))
    monkeypatch.setattr(launcher, "get_app_cache_dir", lambda: cache_root)

    env: dict[str, str] = {}
    launcher.configure_runtime_env(env)

    assert not hasattr(runtime, "numba_cache_enabled")
    assert "NUMBA_CACHE_DIR" not in env
    assert not (cache_root / "numba_cache").exists()
    assert env["MPLCONFIGDIR"] == str(cache_root / "mplconfig")
    assert (cache_root / "mplconfig").is_dir()


def test_frozen_native_module_loads_abi_version(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import shutil

    import eos_sim
    from eos_sim._native_loader import EXPECTED_ABI_VERSION, load_native_module

    pkg_dir = Path(eos_sim.__file__).resolve().parent
    native_bins = [
        p for p in pkg_dir.iterdir()
        if p.is_file() and p.name.startswith("_native") and p.suffix in {".so", ".pyd"}
    ]
    assert native_bins, f"Expected compiled _native binary in {pkg_dir}"

    bundle_root = tmp_path / "meipass"
    bundle_pkg = bundle_root / "eos_sim"
    bundle_pkg.mkdir(parents=True)
    copied_bin = bundle_pkg / native_bins[0].name
    shutil.copy2(native_bins[0], copied_bin)

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(bundle_root), raising=False)
    monkeypatch.setattr(eos_sim, "__path__", [str(bundle_pkg)])
    monkeypatch.delitem(sys.modules, "eos_sim._native", raising=False)

    assert runtime.is_frozen() is True
    native_mod = load_native_module()
    assert native_mod.__file__ is not None
    assert Path(native_mod.__file__).resolve() == copied_bin.resolve()
    assert getattr(native_mod, "ABI_VERSION", None) == EXPECTED_ABI_VERSION


def test_configure_no_proxy_preserves_existing_corporate_entries() -> None:
    env: dict[str, str] = {
        "NO_PROXY": ".corp.internal, 10.0.0.0/8, localhost",
        "no_proxy": "",
    }
    launcher.configure_no_proxy(env)
    assert env["NO_PROXY"] == ".corp.internal,10.0.0.0/8,localhost,127.0.0.1"
    assert env["no_proxy"] == "localhost,127.0.0.1"


def test_find_available_port_skips_occupied_port() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as occupied:
        occupied.bind(("127.0.0.1", 0))
        busy_port = int(occupied.getsockname()[1])
        chosen = launcher.find_available_port("127.0.0.1", preferred_port=busy_port, max_attempts=10)
        assert chosen != busy_port
        assert busy_port < chosen <= busy_port + 10


def test_build_streamlit_args_contains_frozen_required_flags(tmp_path: Path) -> None:
    app_script = tmp_path / "eos_sim" / "ui" / "app.py"
    argv = launcher.build_streamlit_args(app_script, host="127.0.0.1", port=8507)
    assert argv[0:3] == ["streamlit", "run", str(app_script)]
    assert "--global.developmentMode=false" in argv
    assert "--server.address=127.0.0.1" in argv
    assert "--server.port=8507" in argv
    assert "--server.headless=true" in argv
    assert "--server.fileWatcherType=none" in argv
    assert "--browser.gatherUsageStats=false" in argv


def test_prompt_save_file_path_uses_internal_flag_when_frozen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import eos_sim.ui.app as ui_app

    captured_cmds: list[list[str]] = []

    def _fake_run(
        cmd: list[str],
        *,
        capture_output: bool = False,
        text: bool = False,
        check: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        captured_cmds.append(list(cmd))
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="/tmp/demo.csv\n", stderr="")

    monkeypatch.setattr(ui_app.sys, "platform", "win32")
    monkeypatch.setattr(ui_app, "is_frozen", lambda: True)
    monkeypatch.setattr(ui_app.subprocess, "run", _fake_run)

    status, chosen = ui_app._prompt_save_file_path("demo", prompt="Save CSV", default_ext=".csv")
    assert status == "selected"
    assert chosen == Path("/tmp/demo.csv")
    assert len(captured_cmds) == 1
    assert captured_cmds[0][0] == sys.executable
    assert captured_cmds[0][1] == "--_eos-save-dialog"
    assert "-c" not in captured_cmds[0]


def test_eos_simulator_spec_rejects_invalid_build_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    import types

    spec_path = Path(_REPO_ROOT) / "eos_simulator.spec"
    spec_source = spec_path.read_text(encoding="utf-8")
    # Evaluate up to the build-mode validation guard with a stubbed PyInstaller hooks module.
    header_end = spec_source.index("def _collect_package_sources")
    header_source = spec_source[:header_end]

    stub_pyinstaller = types.ModuleType("PyInstaller")
    stub_utils = types.ModuleType("PyInstaller.utils")
    stub_hooks = types.ModuleType("PyInstaller.utils.hooks")
    stub_hooks.collect_all = lambda *_args, **_kwargs: ([], [], [])  # type: ignore[attr-defined]
    stub_hooks.collect_submodules = lambda *_args, **_kwargs: []  # type: ignore[attr-defined]
    stub_hooks.copy_metadata = lambda *_args, **_kwargs: []  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "PyInstaller", stub_pyinstaller)
    monkeypatch.setitem(sys.modules, "PyInstaller.utils", stub_utils)
    monkeypatch.setitem(sys.modules, "PyInstaller.utils.hooks", stub_hooks)

    monkeypatch.setenv("EOS_BUILD_MODE", "portable-zip")
    namespace = {"SPECPATH": _REPO_ROOT}
    with pytest.raises(ValueError, match="Unsupported EOS_BUILD_MODE"):
        exec(compile(header_source, str(spec_path), "exec"), namespace)


def test_build_windows_ps1_validates_rust_and_maturin_before_pyinstaller() -> None:
    ps1_path = Path(_REPO_ROOT) / "build_windows.ps1"
    content = ps1_path.read_text(encoding="utf-8")

    cargo_idx = content.index("Get-Command cargo")
    maturin_check_idx = content.index("maturin --version")
    maturin_build_idx = content.index("maturin develop --release")
    pyinstaller_idx = content.index("PyInstaller --clean --noconfirm eos_simulator.spec")

    assert cargo_idx < maturin_check_idx < maturin_build_idx < pyinstaller_idx
    assert "target-cpu=native" not in content


def test_github_workflow_covers_macos_and_windows_without_target_cpu_native() -> None:
    wf_path = Path(_REPO_ROOT) / ".github" / "workflows" / "build-native-and-bundle.yml"
    content = wf_path.read_text(encoding="utf-8")

    assert "macos-latest" in content
    assert "windows-latest" in content
    assert "cargo test --manifest-path rust/eos_sim_native/Cargo.toml" in content
    assert "maturin build --release --manifest-path rust/eos_sim_native/Cargo.toml" in content
    assert "pytest tests/" in content
    assert "PyInstaller --clean --noconfirm eos_simulator.spec" in content
    assert "target-cpu=native" not in content
