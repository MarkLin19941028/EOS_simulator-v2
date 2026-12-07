# 09: Multi-Core Batch Export Console and Headless CLI

**What to build:** 建立由 `ProcessPoolExecutor` 驅動的多核心平行批次匯出引擎（`run_batch_export`）、Streamlit Batch Export 主控台以及無頭命令列介面（CLI，支援 `run`、`batch`、`calibrate`），讓工程師可一次對大量 Recipe 平行產出全套分析結果（Film/Spin-Dry、Etching、PRE、Charging、Moving Pattern、POR 相對比較摘要與串流 MP4 影片），具備單一配方錯誤隔離與中途取消能力，並支援自動化 DOE 腳本串接。

**Blocked by:** 04: POR Relative Comparison and 2D Diff Dashboard, 05: Coupled Etching Amount Slice, 06: Coupled PRE and Reproducible Defect Map Slice, 07: Coupled Charging (KPFM) Slice, 08: AutoTuner v2 (DOE and Normalized Shape Calibration)

**Status:** done

- [x] 多核心批次匯出整合測試通過：在暫存目錄同時處理多份配方（含一份刻意損壞的配方），驗證其餘配方仍正常完成 CSV/PNG/串流 MP4 輸出，且全程無任何 GUI 元件依賴
- [x] Streamlit Batch Export 頁面支援即時進度回報、多模組勾選、POR 基準比較彙整表與取消控制
- [x] Headless CLI 可直接針對 POR 配方與批次目錄端到端執行模擬、批次匯出與校準流程
- [x] 全功能完成後執行最終 `/code-review`，審查跨進程序列化、資源釋放、錯誤隔離與 `spec.md` 整體一致性
