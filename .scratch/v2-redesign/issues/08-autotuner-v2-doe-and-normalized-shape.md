# 08: AutoTuner v2 (DOE and Normalized Shape Calibration)

**What to build:** 實作務實的參數校準引擎（`run_calibration`）與 Streamlit AutoTuner v2 頁面：聚焦於精簡的物理主控參數、支援少量實驗數據即可執行的 **Normalized Shape Calibration**（將實驗與模擬曲線先歸一化後擬合徑向形狀趨勢）、支援多組「Recipe + 實驗數據」聯合校準並切分 Train / Validation、跨數量級參數自動套用 `log=True` 取樣、可設定 Edge Exclusion 遮罩、參數敏感度排序（OAT）、多進程並行 Optuna 最佳化、殘差診斷圖，以及一鍵將最佳參數套用回主設定。

**Blocked by:** 05: Coupled Etching Amount Slice, 06: Coupled PRE and Reproducible Defect Map Slice, 07: Coupled Charging (KPFM) Slice

**Status:** done

- [x] 合成數據還原測試（Synthetic Recovery Test，建議先以 `/tdd` 撰寫）在單配方 Normalized Shape 模式與多配方 Train/Validation 模式下皆能穩定降低 Normalized RMSE 並驗證 Edge Exclusion 遮罩正確性
- [x] Bounds 跨度達兩個數量級以上的參數自動啟用 Log-scale 取樣，且 PRE 校準全程固定隨機種子消除目標函數雜訊
- [x] 支援參數敏感度分析、多進程（`ProcessPoolExecutor` / 多 Worker）並行搜尋，且能在 Streamlit 查看 Train/Validation 殘差診斷並一鍵套用參數
