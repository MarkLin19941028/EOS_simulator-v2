# 03: Streamlit Recipe Editor and Interactive Film / Spin-Dry Explorer

**What to build:** 建置現代化多頁面 Streamlit 操作介面與串流影片／報表匯出能力：使用者可在瀏覽器編輯 Recipe、切換 MachineConfig 預設與各 Process 獨立 FluidProperties、匯入既有 POR 配方並於背景非阻塞執行連續液膜與旋乾模擬；完成後透過互動式 Time Scrubber 時間軸滑桿檢視任意時刻的 2D Liquid Film Thickness（$\mu\text{m}$）與 Dry-out Front 輪廓、在 Plotly 圖表縮放與懸停查詢精確數值、檢視 Wet Coverage Ratio 與 Dry-out Time 曲線，並一鍵匯出 CSV 與採用串流寫入（常數記憶體佔用）的 MP4 模擬影片。

**Blocked by:** 02: 2D Continuum Thin-Film and Spin-Dry Solver

**Status:** done

- [x] Streamlit 可正常啟動並完成「匯入或編輯配方 → 背景非阻塞執行模擬 → Time Scrubber 拖曳檢視任意時刻膜厚與乾濕邊界 → 匯出 CSV/MP4」完整流程
- [x] 互動式 Plotly 2D 熱圖與 1D 徑向膜厚曲線支援縮放與懸停查數值，且顯示 Wet Coverage Ratio 隨時間變化與 Dry-out Time
- [x] MP4 匯出採逐幀串流寫入而不在記憶體緩存完整高精確度影格矩陣，且報表／繪圖完全使用離屏 OO Canvas，不污染全域 Matplotlib 後端
- [x] 背景運算與進度／狀態管理不受 Streamlit rerun 干擾或誤觸重複計算
