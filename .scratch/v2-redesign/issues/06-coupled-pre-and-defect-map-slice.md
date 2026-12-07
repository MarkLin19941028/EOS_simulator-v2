# 06: Coupled PRE and Reproducible Defect Map Slice

**What to build:** 基於連續液膜提供的 $(h, \mathbf{u}, \tau_w)$ 與噴嘴衝擊光斑，實作時間步長無關的顆粒清洗效率（PRE）與缺陷遷移／再附著模擬模組，以指數機率（$1 - e^{-k \Delta t}$）消除 v1 與 `dt` 耦合及零流量除零崩潰問題，支援固定隨機種子以確保 Recipe A vs. B 相對比較可重現，並完整接通 Defect Map 互動檢視、串流演化影片與 POR 基準比較。

**Blocked by:** 02: 2D Continuum Thin-Film and Spin-Dry Solver, 03: Streamlit Recipe Editor and Interactive Film / Spin-Dry Explorer

**Status:** done

- [x] 零流量步驟（如 Spin Dry）在任意組合配方下皆安全執行無 `ZeroDivisionError`，且改變模擬 `dt` 時 PRE% 結果收斂一致（建議以 `/tdd` 先建立驗證測試）
- [x] 指定固定隨機種子時多次執行產生完全一致的 PRE% 與 Defect Map，確保配方間相對比較不受隨機雜訊幹擾
- [x] 修復 v1 影片輸出死碼問題，支援在 Streamlit 檢視互動式 Defect Map、Cleaning Dose 分佈與串流 MP4 匯出
