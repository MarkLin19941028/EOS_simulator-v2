# 04: POR Relative Comparison and 2D Diff Dashboard

**What to build:** 落實「Recipe 相對比較」核心定位：在無頭分析與 Streamlit 介面中建立統一比較指標層，讓使用者指定任一 POR Recipe 作為基準，同時載入或執行多組候選 Recipe，即時計算 Non-Uniformity（NU% 與 $3\sigma\%$）、Normalized to POR 相對比值（如 Center／Middle／Edge 變化百分比）與套用 Edge Exclusion 遮罩後的統計，並在介面呈現多配方 1D 徑向曲線疊圖與 2D 空間差異熱圖（Candidate − POR Diff Map）。

**Blocked by:** 03: Streamlit Recipe Editor and Interactive Film / Spin-Dry Explorer

**Status:** done

- [x] 相對比較指標（NU%、$3\sigma\%$、Normalized to POR 比值、2D Diff Map）在 Edge Exclusion 遮罩下計算正確，並透過 `/tdd` 單元測試驗證
- [x] 統一半徑分箱與座標中心對齊一致（消除 v1 各模組偏移落差），多組 Recipe 在同一網格與分箱基準下可直接相減比較
- [x] Streamlit 比較儀表板支援指定 POR 基準、多配方 1D Plotly 曲線疊圖切換與 2D Diff Map 互動檢視
- [x] 完成此 MVP 里程碑後建議執行 `/code-review`，確認表現層與無頭核心邊界清晰無耦合洩漏
