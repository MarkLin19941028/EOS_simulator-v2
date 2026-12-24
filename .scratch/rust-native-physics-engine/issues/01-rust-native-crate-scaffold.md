# 01 (T-01): 建立 Rust 原生擴充 crate 骨架、`ABI_VERSION` 與 `GridTopology`

**Status:** ready-for-agent
**Blocked by:** None (can start immediately)

## 目標與範圍
建立正式的 `rust/eos_sim_native/` crate（`eos_sim._native`，`abi3-py311`）與 Python 啟動期版本檢查機制，並完成經 `cargo test` 驗證的 `GridTopology`（`row_spans`、`core_spans`、`rim_cells`）供所有後續物理模組共用。

- **Non-goals**：
  - 本工單不移植任何物理計算 kernel（由 `T-02`～`T-05` 負責）。
  - 本工單不移除 `numba` / `llvmlite` 依賴，也不修改 `eos_simulator.spec`（由 `T-07` 負責）。
  - 禁止啟用 `-C target-cpu=native`。

## 涉及檔案／模組
- 新增：`rust/eos_sim_native/Cargo.toml`
- 新增：`rust/eos_sim_native/pyproject.toml`（`maturin` backend）
- 新增：`rust/eos_sim_native/src/lib.rs`（匯出 `__version__`、`ABI_VERSION`、執行緒池初始化輔助）
- 新增：`rust/eos_sim_native/src/topology.rs`（`GridTopology` + 單元測試）
- 新增：`eos_sim/_native_loader.py`（統一 import 與 `ABI_VERSION` 檢查，失敗拋出明確 `RuntimeError`）

## 驗收標準（AC）
- [ ] 可透過 `maturin develop --release` 成功編譯並安裝 `eos_sim._native`（macOS 指定 `MacOSX26.5.sdk` 無警告，編譯產物 `< 3 MB`）。
- [ ] `eos_sim._native.__version__` 與 `ABI_VERSION` 可正確匯出，且 `_native_loader` 在版本不符或模組遺失時拋出含重編提示的 `RuntimeError`。
- [ ] `Cargo.toml` 明確使用 `opt-level = 3`、`lto = "thin"`、`codegen-units = 1`、`strip = "symbols"`，且無任何 `target-cpu=native` 設定。
- [ ] `cargo test` 全數通過。

## TDD 必測極端輸入（Edge Cases）
1. **全 `false` 空遮罩 `wafer_mask`** → `row_spans`、`core_spans` 皆為 `(0, 0)`，`rim_cells` 為空陣列，不 panic。
2. **極小網格 `n < 5`（如 `n = 1`、`n = 4`）** → `core_spans` 全為 `(0, 0)`，所有 `true` 格點皆安全歸入 `rim_cells`，無整數下溢（`usize` underflow）。
3. **非凸（凹陷）遮罩** → `core_spans` 驗證整段連續區間内所有 `5×5` 鄰域皆在晶圓內，否則正確降級進 `rim_cells`；`core_spans ∪ rim_cells == wafer_mask` 且彼此互斥。
4. **`wafer_mask` 長度與 `n * n` 不符／`ABI_VERSION` 不一致** → 邊界拋出 `ValueError` / `RuntimeError`（並含明確平台 `maturin` 重編指令），不靜默降級回純 Python。
