# 05: Coupled Etching Amount Slice

**What to build:** 直接耦合連續液膜求解器提供的 $(h, \tau_w, c)$ 場實作 Etching Amount 預測模組，取代 v1 離散粒子疊加與過多經驗參數，精簡為 3～5 個具明確物理意義的主控參數（化學老化常數、膜厚飽和、剪切應力傳質增強等），確保嚴格 `dt` 無關性並接通 Streamlit 專屬頁面、POR 相對比較（NU%、Diff Map）及 CSV/PNG/串流 MP4 匯出。

**Blocked by:** 02: 2D Continuum Thin-Film and Spin-Dry Solver, 03: Streamlit Recipe Editor and Interactive Film / Spin-Dry Explorer

**Status:** done

- [x] 透過 `run_simulation` 驗證 Etching Amount 具有嚴格 `dt` 收斂／無關性，且高轉速／高流量標度趨勢合理（建議以 `/tdd` 先鎖定測試契約）
- [x] 僅使用連續液膜提供的物理場演化，不重跑離散流體粒子迴圈，且核心計算完全於多核心 Numba 中執行
- [x] Streamlit 介面可呈現 2D 蝕刻量熱圖、1D 徑向剖面、串流演化影片與 POR 基準相對比較結果
