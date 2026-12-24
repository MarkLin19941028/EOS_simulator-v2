# 04 (T-04): 移植 `PREModule` 原生核心並串接 `pre.py`

**Status:** ready-for-agent
**Blocked by:** 01 (T-01)

## 目標與範圍
將 `eos_sim/physics/pre.py` 中的 `_accumulate_cleaning_dose_kernel` 與 `_update_defects_kernel` 移植至 `rust/eos_sim_native/src/pre.rs`（支援 `py.allow_threads` 與 `rayon` 平行化），並完成 `PREModule` 串接驗證。

- **Non-goals**：
  - 不變更 DLVO 靜電排斥、微粒剝離門檻或再沉積（re-deposition）物理模型。
  - 不修改粒子初始化亂數產生器邏輯（維持 Python 端既有 seed 行為以確保可重現性）。

## 涉及檔案／模組
- 新增：`rust/eos_sim_native/src/pre.rs`
- 修改：`rust/eos_sim_native/src/lib.rs`（匯出 `accumulate_cleaning_dose`、`update_defects`）
- 修改：`eos_sim/physics/pre.py`
- 測試：`tests/test_pre.py`

## 驗收標準（AC）
- [ ] `eos_sim/physics/pre.py` 零 `numba` 匯入與 `@njit` 裝飾器。
- [ ] `pytest tests/test_pre.py` 全數通過。
- [ ] 相同輸入與相同亂數序列 `u_rand` 下，清潔劑量場與剩餘缺陷粒子數／座標與 Numba 基準完全一致（浮點場相對 RMSE `< 1e-12`）。
- [ ] 兩支原生函式皆在 Rust 內透過 `py.allow_threads` 釋放 GIL。

## TDD 必測極端輸入（Edge Cases）
1. **空粒子陣列（`n_particles == 0`）** → `update_defects` 安全回傳 `0`，不 panic 或越界。
2. **粒子座標恰好位於晶圓外或網格邊界（`r >= wafer_radius_m`）** → 索引換算安全夾制不發生越界（out-of-bounds），正確判定為已移除或忽略。
3. **`h_m <= _DRY_EPS_M` 或 `r_total < 0.0`（負速率防護）** → `instant_rate` 設為 `0.0`，不出現負劑量累積。
4. **粒子陣列長度不一致或 `state` 型別非 `int8`** → PyO3 邊界立即拋出 `ValueError`。
