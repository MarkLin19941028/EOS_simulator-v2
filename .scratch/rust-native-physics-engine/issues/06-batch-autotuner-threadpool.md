# 06 (T-06): Batch 與 AutoTuner v2 物理模擬階段改用 `ThreadPoolExecutor` + `serial`

**Status:** ready-for-agent
**Blocked by:** 02 (T-02)

## 目標與範圍
利用 Rust 釋放 GIL 的特性，將 `AutoTuner v2`（`eos_sim/calibration/engine.py`）與 Batch 報表的「純物理模擬階段」從 `ProcessPoolExecutor` 切換為 `ThreadPoolExecutor`（每個 worker 內的 `FilmKernel` 強制採 `execution_mode="serial"` 避免過度訂閱），同時將 Matplotlib 繪圖與影片輸出保留於主執行緒循序處理，並加入 `EOS_SIM_THREADS` 環境變數控制。

- **Non-goals**：
  - 不將 Matplotlib 繪圖或 OpenCV 影片編碼移入背景執行緒（維持 100% 執行緒安全）。
  - 不變更 Optuna 搜尋演算法或目標函數數學定義。

## 涉及檔案／模組
- 修改：`eos_sim/physics/film_solver.py`（支援透傳 `execution_mode` 與讀取 `EOS_SIM_THREADS`）
- 修改：`eos_sim/calibration/engine.py`（純模擬階段改 `ThreadPoolExecutor` + `execution_mode="serial"`）
- 修改：`eos_sim/reporting/` 相關批次模擬排程處（僅模擬階段平行、繪圖循序）
- 測試：`tests/test_calibration.py`、`tests/test_runner.py`

## 驗收標準（AC）
- [ ] `ThreadPoolExecutor` 多執行緒下每個 worker 使用獨立的 `FilmKernel` 實例且 `execution_mode="serial"`，無任何巢狀 Rayon 執行緒競爭或資料損毀。
- [ ] 8 任務 `N=160` 實測吞吐量較舊序列 Numba Parallel 加速 **`>= 2.5×`**。
- [ ] `pytest tests/test_calibration.py tests/test_runner.py` 全數通過，且 `POR.json` 批次報表繪圖與 MP4 匯出在主執行緒穩定執行。

## TDD 必測極端輸入（Edge Cases）
1. **非法 `EOS_SIM_THREADS`（如 `""`、`"abc"`、`"0"`、`"-4"`）** → 記錄 `warning` log 並安全退回預設值（4–6 效能核區間），不中斷模擬。
2. **任務數量小於 `max_workers` 或空任務清單 `[]`** → 正常回傳空結果或對應筆數，不掛起或拋出執行緒池錯誤。
3. **其中一組配方模擬拋出例外** → 錯誤能正確回傳／記錄而不影響執行緒池關閉，無背景執行緒洩漏。
