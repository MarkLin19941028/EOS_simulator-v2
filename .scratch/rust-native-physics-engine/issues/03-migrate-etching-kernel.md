# 03 (T-03): 移植 `EtchingModule` 原生核心並串接 `etching.py`

**Status:** ready-for-agent
**Blocked by:** 01 (T-01)

## 目標與範圍
將 `eos_sim/physics/etching.py` 中的 `_accumulate_etching_kernel` 移植至 `rust/eos_sim_native/src/etching.rs`（支援 `py.allow_threads` 釋放 GIL 與 `rayon` 平行化），並完成 `EtchingModule` 串接驗證。

- **Non-goals**：
  - 不變更蝕刻動力學方程式、Arrhenius 溫度因子或剪應力增強公式。
  - 不修改 `film_solver.py`、`pre.py` 或 `charging.py`。

## 涉及檔案／模組
- 新增：`rust/eos_sim_native/src/etching.rs`
- 修改：`rust/eos_sim_native/src/lib.rs`（匯出 `accumulate_etching`）
- 修改：`eos_sim/physics/etching.py`
- 測試：`tests/test_etching.py`

## 驗收標準（AC）
- [ ] `eos_sim/physics/etching.py` 零 `numba` 匯入與 `@njit` 裝飾器。
- [ ] `pytest tests/test_etching.py` 全數通過。
- [ ] 與遷移前 Numba 基準場（含雙噴嘴衝擊加成與 `has_t_film=True/False`）相對 RMSE `< 1e-12`。
- [ ] 函式在 Rust 內透過 `py.allow_threads` 釋放 GIL。

## TDD 必測極端輸入（Edge Cases）
1. **全乾晶圓（`h_m == 0`）或全零化學活性（`c == 0`）** → 不累積任何蝕刻量，回傳平均蝕刻量 `0.0`，無除以零或 `NaN`。
2. **`sat_h_m <= 0.0`、`sigma_m <= 0.0` 或 `t_film_k <= 0.0`（啟用溫度項時）** → 分別退回 `sat_factor = 1.0`、`imp_factor = 1.0`、`temp_factor = 1.0`，不產生 `NaN`/`Inf`。
3. **非連續陣列或輸入形狀不一致** → PyO3 邊界立即拋出 `ValueError`。
