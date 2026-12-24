from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from eos_sim._native_loader import EXPECTED_ABI_VERSION, load_native_module


def test_load_native_module_raises_with_rebuild_hint_when_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _missing(_name: str) -> object:
        raise ImportError("No module named 'eos_sim._native'")

    with pytest.raises(RuntimeError, match="maturin"):
        load_native_module(importer=_missing)


def test_load_native_module_raises_with_rebuild_hint_on_abi_mismatch() -> None:
    bad_mod = SimpleNamespace(ABI_VERSION=EXPECTED_ABI_VERSION + 99, __version__="0.0.0")
    with pytest.raises(RuntimeError, match=r"ABI_VERSION.*maturin|maturin.*ABI_VERSION"):
        load_native_module(importer=lambda _name: bad_mod)


def test_load_native_module_returns_module_when_abi_matches() -> None:
    good_mod = SimpleNamespace(ABI_VERSION=EXPECTED_ABI_VERSION, __version__="0.2.0")
    loaded = load_native_module(importer=lambda _name: good_mod)
    assert loaded is good_mod


def test_cargo_toml_release_profile_and_no_target_cpu_native() -> None:
    cargo_toml = Path(__file__).resolve().parents[1] / "rust" / "eos_sim_native" / "Cargo.toml"
    text = cargo_toml.read_text(encoding="utf-8")
    assert "opt-level = 3" in text
    assert 'lto = "thin"' in text
    assert "codegen-units = 1" in text
    assert 'strip = "symbols"' in text
    assert "target-cpu=native" not in text
