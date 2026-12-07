# 02: 2D Continuum Thin-Film and Spin-Dry Solver

**What to build:** 實作主模擬入口（`run_simulation`）與高效能 2D 連續薄液膜求解器，在 Wafer Frame 網格上以 `@njit(parallel=True)` Numba 核心平行求解質量守恆的薄膜潤滑方程（Emslie–Bonner–Peck 離心通量、毛細／靜水壓整平、與實際流量相符的高斯噴嘴注入、轉速相依蒸發與自適應 CFL 子步保護），原生輸出 Liquid Film Thickness（$\mu\text{m}$）、基於 Critical Dewetting Thickness 的 Wet/Dry 狀態、Wet Coverage Ratio（%）、Dry-out Front、Dry-out Time、輕量 Keyframe 快照，以及供下游耦合模組共用的 Wall Shear Stress $\tau_w$、深度平均流速 $\mathbf{u}$ 與 Chemical Freshness $c$ 場。

**Blocked by:** 01: Recipe, Machine Kinematics, and Legacy POR Import

**Status:** done

- [x] 質量守恆驗證通過：總注入液體體積減去甩離與蒸發體積，與晶圓殘留 Liquid Film Thickness 積分體積在數值容差內一致
- [x] 零流量旋乾測試（`flow_rate = 0`）顯示 Wet Coverage Ratio 隨時間單調遞減，Dry-out Front 隨轉速與蒸發率提升而加快收斂，且 `dt` 或網格加密時結果收斂一致
- [x] 多核心 Numba 運算無競態條件，並於單次模擬內產出一致的 $\tau_w$、$\mathbf{u}$、$c$ 場與統一半徑分箱之徑向剖面統計
- [x] 建議先以 `/tdd` 建立守恆、收斂與旋乾不變量測試，完成後執行 `/code-review` 檢查 SI 單位、CFL 穩定性與並行安全性
