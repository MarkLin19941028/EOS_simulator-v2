# 02 (T-02): 移植 `ContinuumFilmSolver` 原生核心並串接 `film_solver.py`

**Status:** ready-for-agent
**Blocked by:** 01 (T-01)

## 目標與範圍
將 `film_solver.py` 中的 4 份重複 CFL kernel（H+C / H-only × Serial / Parallel）、`compute_derived_fields` 與 `update_thermal_and_viscosity` 移植為單一泛型（`const TRACK_CHEM: bool`）Rust 原生實作（含 `parallel_soa` 無分支 SIMD 與 `serial` 兩種執行模式），並將 `ContinuumFilmSolver` 切換至原生核心。

- **Non-goals**：
  - 不實作 RKL2 超時間步進或 LTS 局部時間步進。
  - 不實作晶圓背面分區加溫或 DIW/IPA 混合模型（僅維持 `precompute_forcing` 與 `precompute_mobility_and_cfl` 解耦設計）。
  - 不修改 `EtchingModule`、`PREModule`、`ChargingModule`。

## 涉及檔案／模組
- 新增：`rust/eos_sim_native/src/film/flux.rs`
- 新增：`rust/eos_sim_native/src/film/precompute.rs`
- 新增：`rust/eos_sim_native/src/film/integrator.rs`
- 新增：`rust/eos_sim_native/src/film/derived.rs`
- 新增：`rust/eos_sim_native/src/film/thermal.rs`
- 修改：`rust/eos_sim_native/src/lib.rs`（匯出 `FilmKernel`、`compute_derived_fields`、`update_thermal_and_viscosity`）
- 修改：`eos_sim/physics/film_solver.py`（保留公開介面與常數，核心改呼叫 `eos_sim._native`）
- 測試：`tests/test_film_solver.py`

## 驗收標準（AC）
- [ ] `ContinuumFilmSolver` 完全改由 `eos_sim._native.FilmKernel` 推進，移除 4 份重複 `@njit` CFL kernel 與 `_SERIAL_KERNEL_MAX_RESOLUTION` 硬編碼門檻。
- [ ] `pytest tests/test_film_solver.py` 全數通過；與遷移前 Numba 基準場（含 `r > 140 mm` 邊緣環帶、雙噴嘴、旋乾、乾片啟動）之 `h` / `c` 相對 RMSE `< 1e-5`（預期達 `~1e-15`），質量守恆誤差 `< 1e-6`。
- [ ] macOS 實測 Scenario A/B（`N = 80～200`）單次模擬較舊最佳 Numba 加速 **`>= 1.8×`**（`H-only N=200` 達 **`>= 2.5×`**）。
- [ ] `cargo test` 覆蓋 `van_leer_branchless`、`dual_injection_factors`、`rim_outflow_rate` 與奇數子步同步。

## TDD 必測極端輸入（Edge Cases）
1. **`dt_total_s <= 1e-12` 或 `0.0`** → 直接回傳 `(0.0, 0.0, 0.0, 0)`，不進入 CFL 迴圈且不改變 `h` / `c`。
2. **`van_leer_branchless` 遇零梯度（`a = 0, b = 0`）或異號梯度** → 回傳 `0.0`，數學保證永不產生 `0.0 / 0.0 = NaN` 或 `Inf`。
3. **噴嘴落在晶圓外（`total_w <= 1e-30`）** → 不做除以零計算，將注液量全數計入 `spun_off_m3` 維持嚴格質量守恆。
4. **非連續記憶體陣列、`float32` 或形狀不符（`h.shape != wafer_mask.shape`）** → PyO3 邊界立即拋出 `ValueError`，不靜默複製或 panic。
