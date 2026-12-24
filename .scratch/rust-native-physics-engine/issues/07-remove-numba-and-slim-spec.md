# 07 (T-07): 移除 `numba`/`llvmlite` 依賴、`NUMBA_CACHE_DIR`、`rust_poc/` 並瘦身 `eos_simulator.spec`

**Status:** ready-for-agent
**Blocked by:** 02 (T-02), 03 (T-03), 04 (T-04), 05 (T-05)

## 目標與範圍
在所有 4 個物理模組完成 Rust 遷移後，全面清除 `numba` 與 `llvmlite` 依賴與快取設定、刪除暫存的 `rust_poc/` 目錄，並更新 `eos_simulator.spec` 收錄 `eos_sim._native` 且排除 `pydeck`（同步進行 `pyarrow` 5 分鐘可排除性實測）。

- **Non-goals**：
  - 不強行排除 `pyarrow`（若實測 Streamlit UI 強制依賴則保留並在 spec 中註記）。
  - 本工單不撰寫 GitHub Actions YAML（由 `T-08` 負責）。

## 涉及檔案／模組
- 修改：`pyproject.toml`（移除 `numba>=0.60`，設定原生擴充建置／依賴）
- 修改：`eos_sim/core/runtime.py`、`main.py`（移除 `NUMBA_CACHE_DIR`、`numba_cache_enabled`）
- 修改：`eos_simulator.spec`（移除 `numba` / `llvmlite` 的 `collect_all`，加入 `pydeck` 至 `excludes`，收錄 `eos_sim._native` 二進位檔，並視實測決定 `pyarrow`）
- 刪除：`rust_poc/`
- 測試：全套 `pytest tests/`

## 驗收標準（AC）
- [ ] 全專案程式碼庫（`eos_sim/`、`main.py`、`pyproject.toml`、`eos_simulator.spec`）零 `numba` / `llvmlite` / `NUMBA_CACHE_DIR` 殘留。
- [ ] `rust_poc/` 已移除，且 `pytest tests/` 全數通過。
- [ ] macOS PyInstaller `--onedir` 打包成功並可正常啟動 Streamlit UI、跑完 `POR.json` 模擬；打包體積較舊版減少 **`>= 140 MB`**（移除 `numba` + `llvmlite` + `pydeck` 預期省下 `~176 MB`）。
- [ ] 記錄 `pyarrow` 可排除性實測結論於工單留言或 commit message。

## TDD 必測極端輸入（Edge Cases）
1. **在未安裝 `numba` 與 `llvmlite` 的乾淨虛擬環境執行 `eos_sim`** → 所有模擬、報表、AutoTuner 與 CLI 皆正常運作，無 `ModuleNotFoundError`。
2. **`EOS_SIM_APP_DIR` 或唯讀快取目錄環境下啟動 `main.py`** → 不再嘗試建立 `numba_cache`，僅安全處理 `MPLCONFIGDIR`。
3. **PyInstaller 打包環境中驗證 `eos_sim._native` 載入與 `ABI_VERSION`** → 凍結環境（`sys.frozen == True`）下可正確定位並載入 `.so` / `.pyd`。
