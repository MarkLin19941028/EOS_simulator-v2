# 05 (T-05): 移植 `ChargingModule` 原生核心並串接 `charging.py`

**Status:** ready-for-agent
**Blocked by:** 01 (T-01)

## 目標與範圍
將 `eos_sim/physics/charging.py` 中的 4 個核心 kernel（`_evolve_charging_kernel`、`_advect_liquid_charge_kernel`、`_diffuse_surface_charge_kernel`、`_compute_potential_kernel`，含 `_phi1_neg` 輔助函式）移植至 `rust/eos_sim_native/src/charging.rs`，並完成 `ChargingModule` 串接驗證。

- **Non-goals**：
  - 不變更 Helmholtz–Smoluchowski 帶電模型、體相／界面鬆弛方程式或電位積分公式。
  - 不修改 `film_solver.py`、`etching.py` 或 `pre.py`。

## 涉及檔案／模組
- 新增：`rust/eos_sim_native/src/charging.rs`
- 修改：`rust/eos_sim_native/src/lib.rs`（匯出 4 個 charging 原生函式）
- 修改：`eos_sim/physics/charging.py`
- 測試：`tests/test_charging.py`

## 驗收標準（AC）
- [ ] `eos_sim/physics/charging.py` 零 `numba` 匯入與 `@njit` 裝飾器。
- [ ] `pytest tests/test_charging.py` 全數通過。
- [ ] 與遷移前 Numba 基準場（`sigma_s`、`sigma_l`、表面電位 `V`）相對 RMSE `< 1e-12`。
- [ ] 全部 4 支原生函式皆在 Rust 內透過 `py.allow_threads` 釋放 GIL。

## TDD 必測極端輸入（Edge Cases）
1. **`_phi1_neg(x)` 極小值（如 `x = 0.0`、`x = 1e-12`）與極大值（如 `x = 1000.0`）** → 以泰勒展開避免 `0/0` 相消誤差，極大值安全收斂為 `1/x` 不溢位。
2. **極低電導率或相對介電常數（`conductivity_s_m <= 0.0`、`rel_permittivity < 1.0`）** → 依既有規範夾制下限 `1e-16 S/m` 與 `1.0`，避免除以零。
3. **乾片或零時間步（`dt_s == 0.0`、`h_m <= _DRY_EPS_M`）** → 不發生電荷發散或負厚度異常。
4. **輸入陣列非連續或形狀不一致** → PyO3 邊界立即拋出 `ValueError`。
