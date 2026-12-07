# 07: Coupled Charging (KPFM) Slice

**What to build:** 以統一的 SI 電學單位實作耦合流場的靜電累積（Charging / KPFM Surface Potential）模組：利用連續液膜提供的 $\tau_w$、$h$ 與 $\mathbf{u}$ 驅動電荷分離、具備數值穩定保護的 2D 表面擴散、濕膜介電鬆弛中和及液體甩乾電荷流失，並整合至 Streamlit 頁面呈現 2D 電位熱圖、1D 徑向分佈、串流演化影片與 POR 基準比較。

**Blocked by:** 02: 2D Continuum Thin-Film and Spin-Dry Solver, 03: Streamlit Recipe Editor and Interactive Film / Spin-Dry Explorer

**Status:** done

- [x] 徹底統一 SI 單位與液膜沉積時間比例，改變模擬 `dt` 或網格解析度時 Surface Potential 收斂一致且無數值震盪（建議以 `/tdd` 先鎖定不變量測試）
- [x] 支援依 Process 切換流體導電率與相對介電常數（例如化學液 → DIW → IPA），反映不同步驟對電荷中和與累積的差異
- [x] Streamlit 介面可呈現 Surface Potential（V）2D 熱圖、1D 徑向剖面、串流演化影片與 POR 相對比較結果
