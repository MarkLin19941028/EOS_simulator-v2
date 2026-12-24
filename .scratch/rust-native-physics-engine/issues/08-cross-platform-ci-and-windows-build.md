# 08 (T-08): 整合 `build_windows.ps1` 與 GitHub Actions 雙平台編譯及打包驗收

**Status:** ready-for-agent
**Blocked by:** 07 (T-07)

## 目標與範圍
建立「本機 `build_windows.ps1` + GitHub Actions（`windows-latest` / `macos-latest`）」雙軌建置管線，自動編譯 `eos_sim._native`（嚴禁 `-C target-cpu=native`）並產出可獨立執行的 PyInstaller 打包產物，完成乾淨環境端對端驗收。

- **Non-goals**：
  - 不設定程式碼簽章憑證（Code Signing）或自動上架發布。
  - 不修改任何物理公式或 UI 功能。

## 涉及檔案／模組
- 修改：`build_windows.ps1`（新增 Rust / `maturin` 工具檢查與 release 編譯前置步驟）
- 新增：`.github/workflows/build-native-and-bundle.yml`（`macos-latest` + `windows-latest` 矩陣：執行 `cargo test`、`maturin build --release`、`pytest tests/`、PyInstaller 打包與 artifact 上傳）
- 更新：`docs/resolution-and-parallel-benchmark.md`（補記 Rust 原生核心最終實測效能與打包體積對比）

## 驗收標準（AC）
- [ ] `build_windows.ps1` 在未安裝 Rust / `maturin` 時會輸出清楚的錯誤提示與安裝指令並以非零結束碼中止；工具齊備時可一鍵編譯原生模組並產出 `EOS_Simulator.exe`。
- [ ] GitHub Actions workflow 可同時於 `macos-latest` 與 `windows-latest` 通過 `cargo test`、Python 測試與 PyInstaller 打包，且未設定任何 `-C target-cpu=native`。
- [ ] 在無 Rust、無 Python 的乾淨 Windows / macOS 環境雙擊執行檔，可零冷啟動延遲開啟 UI、執行 `POR.json` 模擬並成功匯出報表與影片。

## TDD 必測極端輸入（Edge Cases）
1. **Windows 機器缺少 `cargo` 或 `maturin`** → `build_windows.ps1` 立即中止並印出明確指引（而非繼續執行 PyInstaller 打包出缺少 `.pyd` 的壞掉執行檔）。
2. **`EOS_BUILD_MODE` 設為非法值（非 `onedir` / `onefile`）** → `eos_simulator.spec` 拋出明確 `ValueError` 中止建置。
3. **無外部網路／受限代理環境的乾淨機台啟動打包檔** → `main.py` 正確維持 `NO_PROXY=localhost,127.0.0.1` 並順利開啟 Streamlit UI，無任何 JIT 快取寫入錯誤。
