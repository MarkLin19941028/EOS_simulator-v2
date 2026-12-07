# EOS_simulator v2 Redesign Specification

Status: ready-for-agent

## Problem Statement

現有的濕式蝕刻與清洗模擬軟體（v1）在物理基礎、進階預測可信度、參數校準實用性、操作介面與運算效能上存在多項結構性瓶頸，限制了工程端在實際晶圓製程（Wet Clean / Wet Etch）開發中的應用價值：

1. **無法呈現真實液膜厚度與旋乾乾濕行為**：v1 採用上限 8,000 顆的離散粒子模型模擬流體，缺乏質量與體積守恆，只能統計近似的粒子停留時間，無法呈現晶圓上真實的 Liquid Film Thickness、無法觀察旋乾過程的 Dry-out Front 推進與剩餘濕區比例，也難以支持膜厚與均勻度分析。
2. **數值正確性與模型一致性的隱患**：v1 存在多項影響比較可信度的缺陷（包含噴嘴子步插值順序錯誤、`MAX_NOZZLE_SPEED_MMS` 未傳入多數輸出模組、時間步長 `dt` 耦合導致結果隨轉速/FPS 飄移、零流量製程除零崩潰、以及兩份設定來源數值衝突），使得不同 Recipe 的模擬趨勢容易失真。
3. **進階模擬與 AutoTuner 脫離實際工程需求**：受限於實驗量測數據不足，實務上難以強求 Etching Amount、PRE、Surface Potential 的「絕對物理值」；而 v1 AutoTuner 將過多高度相關參數做線性搜尋（跨數量級參數無法收斂）、缺乏固定隨機種子與多配方驗證機制，無法有效支援「以有限數據校準形狀趨勢、進行 Recipe A vs. B 相對比較」的工程核心需求。
4. **桌面介面卡頓且單核運作**：Tkinter 主介面（超過千行耦合程式碼）將 UI 狀態、物理模擬與繪圖緊密綁死，互動匯出時會凍結視窗；Python 層逐顆粒子呼叫 Numba 與受限於 GIL 的多執行緒設計，使繁重運算（AutoTuner、Batch Export）只能吃到單核效能，且記憶體隨完整影片影格緩衝快速膨脹。

## Solution

以平行開發的無頭（Headless）核心套件與現代化 Web 操作介面全面重構 `EOS_simulator` v2（保留 v1 可隨時對照）：

1. **建立 2D 連續液膜求解器作為唯一流體地基**：在 Wafer Frame 網格上求解質量守恆的薄膜潤滑方程，原生輸出真實 Liquid Film Thickness（$\mu\text{m}$）、Wall Shear Stress、深度平均流速場、Chemical Freshness 與基於 Critical Dewetting Thickness 的乾濕狀態（Wet Coverage Ratio、Dry-out Front、Dry-out Time）。
2. **將進階物理模組重新定位為「相對比較引擎」**：Etching Amount、PRE（與 Defect Map）及 Surface Potential 直接耦合連續液膜提供的流體場，確保時間步長無關性與正確標度率；以 POR Recipe 為基準，提供 Non-Uniformity（NU%）、Normalized to POR 比值與 2D 空間差異圖（Diff Map），協助工程師在打片前可靠比較不同 Recipe 的優劣與趨勢。
3. **實作務實的 AutoTuner v2（DOE Calibration）**：精簡為具明確物理意義的核心形狀主控參數，針對跨數量級參數啟用 Log-scale Search Space，支援 Edge Exclusion 遮罩與少量實驗數據可用的 **Normalized Shape Calibration** 模式，並具備多 Recipe Train/Validation 聯合校準與參數敏感度分析。
4. **改用 Streamlit + Plotly 互動介面與雙層多核心架構**：計算核心徹底脫離 UI，透過 Numba 並行網格運算加速單次模擬，並以多進程（`ProcessPoolExecutor`）平行化 AutoTuner 與 Batch Export；影片採用串流寫入避免記憶體暴漲；使用者在瀏覽器中透過時間軸滑桿（Time Scrubber）、Plotly 互動 2D/1D 圖表與多配方疊圖完成分析，亦可透過 CLI 進行自動化 DOE 掃參。

## User Stories

1. As a wet-process engineer, I want to simulate mass-conserving Liquid Film Thickness ($\mu\text{m}$) across a 300 mm Wafer, so that I can analyze radial film uniformity under different RPM and flow-rate recipes.
2. As a wet-process engineer, I want to observe the Dry-out Front, Wet Coverage Ratio (%), and Dry-out Time during zero-flow spin-dry steps, so that I can optimize spin-dry duration and avoid watermarks or incomplete drying.
3. As a wet-process engineer, I want each Process in a Recipe to specify its own FluidProperties (viscosity, surface tension, evaporation rate, conductivity, chemical freshness), so that I can simulate multi-step sequences such as chemical etch → DIW rinse → IPA dry.
4. As a wet-process engineer, I want to select or customize MachineConfig presets (such as EOS at 250 mm/s and DNS at 366 mm/s), so that nozzle arc kinematics and speed limits accurately reflect the target production tool.
5. As a wet-process engineer, I want to import my existing v1 recipes (such as `POR.txt` and legacy CSV recipes) into v2, so that I can migrate and benchmark existing production recipes without manual re-entry.
6. As a wet-process engineer, I want to designate a POR Recipe as a baseline and compare candidate Recipes against it using relative ratios, Non-Uniformity (NU%), and 2D Diff Maps, so that I can reliably rank Recipe A vs. Recipe B before running wafers on the tool.
7. As a wet-process engineer, I want Etching Amount, PRE, and Surface Potential predictions to share the same underlying continuum film fields with strict `dt`-invariance, so that relative comparisons between recipes never invert due to numerical step-size artifacts.
8. As a wet-process engineer, I want zero-flow spin-dry segments to run safely in PRE and all other coupled modules without division-by-zero errors, so that full multi-process recipes complete reliably.
9. As a wet-process engineer, I want to inspect predicted Defect Maps and PRE% with reproducible stochastic seeds, so that differences between two cleaning recipes reflect recipe changes rather than random noise.
10. As a process integration engineer, I want AutoTuner v2 to offer a Normalized Shape Calibration mode that normalizes both experimental and simulated radial curves before fitting, so that I can still calibrate radial profile trends even when absolute metrology scale differs or experimental data is scarce.
11. As a process integration engineer, I want AutoTuner v2 to support multi-recipe DOE Calibration with explicit Train and Validation splits, so that I can verify calibrated parameters generalize to unseen RPM or scan recipes instead of overfitting a single curve.
12. As a process integration engineer, I want AutoTuner v2 to automatically apply Log-scale Search Space sampling to parameters spanning multiple orders of magnitude and let me mask out Edge Exclusion zones (e.g., $r > 147\text{ mm}$), so that optimization converges efficiently on valid wafer regions.
13. As a process integration engineer, I want a parameter sensitivity screening report before running full optimization, so that I only tune the few dominant parameters that materially affect the radial profile.
14. As a process integration engineer, I want to view residual diagnostics (Predicted vs. Experimental and radial error plots) and apply calibrated parameters to my active config with one click, so that tuning workflows feed directly back into recipe evaluation.
15. As a user of the Streamlit interface, I want to edit recipes, machine presets, and physics parameters in a clean multi-page browser UI that never freezes during computation, so that I can work smoothly across Windows, macOS, and Linux.
16. As a user of the Streamlit interface, I want an interactive Time Scrubber slider over simulated keyframes showing 2D film thickness, wet/dry boundary contours, and nozzle trajectory, so that I can inspect transient wetting and drying at any timestamp.
17. As a user of the Streamlit interface, I want interactive Plotly 2D wafer heatmaps and 1D radial comparison plots with hover inspection, zoom, and multi-recipe overlay, so that I can examine center-to-edge behavior quantitatively.
18. As a user of the Streamlit interface, I want to export simulation MP4 videos generated via streaming writes alongside CSV raw data and PNG charts, so that long or slow-motion recipes do not exhaust system memory.
19. As an engineer running DOE evaluations, I want Batch Export to execute multiple recipes in parallel across CPU cores and support all output types (Film/Spin-Dry, Etching, PRE, Charging, Moving Pattern, Video) with per-recipe error isolation and cancellation, so that large batches finish rapidly.
20. As an automation or DOE scripting user, I want a headless CLI supporting single simulation, multi-core batch export, and multi-recipe calibration, so that I can integrate `eos_sim` into automated parameter sweeps without launching a UI.

## Implementation Decisions

### 1. 整體套件邊界與平行演進策略
- 建立獨立的無頭（Headless）模擬核心與分析套件，涵蓋核心資料模型與運動學（Core）、連續液膜與耦合場物理求解器（Physics）、多配方校準（Calibration）、統一報表與多核批次輸出（Reporting）、命令列介面（CLI），以及獨立的 Streamlit 表現層（UI）。
- 嚴格禁止核心與計算套件匯入任何 GUI 框架或全域切換 Matplotlib 後端（繪圖一律使用物件導向的離屏 Canvas 介面）。
- 保留既有 v1 程式不變，直到 v2 功能與驗證完備。

### 2. 核心資料模型、單位契約與單一設定來源
- **單一設定 Schema**：所有模擬與物理參數由單一 `SimConfig` 資料結構與參數中繼資料定義，消除 v1 常數與設定定義雙重來源互打的問題。
- **明確單位邊界**：UI、Recipe 與 CSV 匯出入使用工程單位（$\text{mm}$、$\mu\text{m}$、$\text{mL/min}$、$\text{RPM}$、$\text{mPa}\cdot\text{s}$、$\text{mN/m}$、$\text{s}$）；所有物理求解器內部一律採用標準 SI 單位（$\text{m}$、$\text{s}$、$\text{kg}$、$\text{Pa}\cdot\text{s}$、$\text{N/m}$、$\text{m}^3/\text{s}$、$\text{rad/s}$），僅在介面層進行顯式換算。
- **機台與製程模型**：抽象化 `WaferGeometry`、`MachineConfig`（內建 EOS 250 mm/s、DNS 366 mm/s 預設與自訂匯入）、`DispenseArm`、`FluidProperties`、`Step`、`Process` 與 `Recipe`。支援單一 Recipe 內每個 `Process` 獨立設定 `FluidProperties`（支援跨製程藥液切換）。
- **向後相容與運動學修正**：支援匯入 v1 `.txt` / `.csv` 配方（包含現有 POR 配方）。運動學模組在子步迴圈之前計算該子步目標噴嘴位置與角度插值，並確保 `MAX_NOZZLE_SPEED_MMS` 與全部三支手臂（含 Arm 3）在所有模擬與報表輸出中一致生效。

### 3. 2D 連續液膜求解器（核心流體地基）
- **座標與邊界**：在 Wafer Frame 均勻笛卡爾網格上求解（支援快速校準用較粗網格如 $150\times 150$ 與高解析匯出用 $300\times 300$）；有效區域為 $r \le R$，晶圓邊緣採開放流出邊界（$r > R$ 液膜歸零，代表離心甩離）。
- **控制方程與物理項**：
  - 離心驅動通量依 Emslie–Bonner–Peck 潤滑理論（$q_{\text{cent}} \propto \frac{\rho \omega^2 h^3}{3\mu}\mathbf{r}$）。
  - 加入毛細/靜水壓整平項（Leveling Flux），消除低轉速或噴嘴正下方數值尖峰，確保無旋轉時仍能物理鋪展。
  - **質量守恆噴嘴注入**：依旋轉轉換後的 Wafer Frame 噴嘴座標與衝擊半徑分配高斯權重，嚴格保證單位時間注入總體積等於實際流量 $Q$（$\text{m}^3/\text{s}$）。
  - **轉速相依蒸發與乾濕判定**：依 $|\omega|$ 加速蒸發並鉗位 $h \ge 0$；以 Critical Dewetting Thickness $h_{\text{crit}}$ 判定每格 Wet/Dry 狀態，即時統計 Wet Coverage Ratio（%）、追蹤 Dry-out Front 與 Dry-out Time。
  - **化學新鮮度場 $c(x,y,t)$**：追蹤與新注入藥液混摻及指數時間衰減（化學老化）。
  - **導出流場**：直接計算並提供 Wall Shear Stress $\tau_w$ 與深度平均流速 $\mathbf{u}$ 供下游模組共用。
- **數值穩定性**：在核心迴圈內依據局部最大波速與擴散係數執行自適應 CFL 子步控制（Courant 數上限保護），確保高 RPM 與大流量下不發散。

### 4. 耦合進階模組與相對比較體系
- **共用流場，不重跑離散粒子**：Etching Amount、PRE（含 Defect Map）與 Surface Potential 直接讀取連續液膜場的 $(h, \mathbf{u}, \tau_w, c)$ 進行演化。
- **嚴格時間步長無關性與防呆**：所有衰減、反應、脫附與再附著機率皆以指數速率形式（$1 - e^{-k \Delta t}$ 或 $e^{-\Delta t / \tau}$）表示，確保改變模擬 FPS / `dt` 結果收斂一致；PRE 在 `flow_rate = 0` 時以流場局部應力與膜厚判斷而不對流量取倒數，完全避免除以零；Charging 統一採用 SI 電學單位並保護顯式擴散數值穩定上限。
- **相對比較一等公民**：Reporting 層統一提供統一半徑分箱（消除原 `+0.5` 偏移不一致問題）、Edge Exclusion 遮罩、Non-Uniformity（NU% / $3\sigma\%$）、指定 POR 基準比值（Normalized to POR）與 2D Diff Map（Candidate − POR），支撐「Recipe A vs. B 相對比較」的決策工作流。

### 5. AutoTuner v2（DOE Calibration）
- **參數精簡與敏感度篩選**：每個耦合模組聚焦於 3～5 個具明確物理意義的主控參數；提供快速敏感度分析（如 OAT 擾動排序），引導使用者僅針對顯著影響目標曲線的參數進行最佳化。
- **多配方聯合校準與 Normalized Shape 模式**：支援同時載入多組「Recipe + 實驗曲線」並標記為 Train 或 Validation；提供 **Normalized Shape Calibration**（將實驗與模擬曲線先依有效半徑均值或區間歸一化後再計算 Normalized RMSE / $R^2$），解決實驗數據有限或絕對量綱難以對齊時的趨勢擬合問題。
- **搜尋穩定性與除錯**：Bounds 跨度達兩個數量級以上的參數自動以 `log=True` 取樣；預先套用可設定的 Edge Exclusion 半徑；PRE 校準使用固定隨機種子消除目標函數雜訊；提供雙向殘差診斷圖與一鍵套用最佳參數功能。

### 6. 雙層多核心架構與串流輸出
- **單次模擬極速化（層級一）**：將時間步內的網格通量、演進與耦合場更新完整置於 `@njit(parallel=True)` Numba 核心，透過 `prange` 利用多核 CPU，消除 Python 層逐格/逐粒子迴圈與重複記憶體配置。
- **多工任務多核心化（層級二）**：Batch Export（多 Recipe 併發）與 AutoTuner v2（多組 Optuna Trial 併發）採用 `ProcessPoolExecutor` 分派至多個工作行程執行，完全繞過 Python GIL。
- **串流影片與輕量快照**：MP4 匯出在模擬迴圈中逐幀即時寫入 OpenCV `VideoWriter`（記憶體佔用維持常數）；互動預覽僅保留固定取樣率（如 10～30 Hz）的輕量 Keyframe 快照供時間軸滑桿使用。

### 7. Streamlit 現代化互動介面
- 採用多頁面結構整合 **Recipe Editor**、**Film & Spin-Dry Explorer**、**Coupled Physics（Etching / PRE / Charging）**、**AutoTuner v2** 與 **Batch Export**。
- 長時間模擬與批次作業在背景工作行程執行，透過進度與狀態持久化回報給介面，避免 Streamlit rerun 造成中斷或重複觸發計算。
- 全面使用 Plotly 呈現可縮放、可懸停查數值、可疊加多組 Recipe 的 2D 熱圖與 1D 徑向分佈曲線，搭配 Time Scrubber 與 MP4 播放。

## Testing Decisions

好的測試應針對無頭核心的**外部行為與物理不變量（Invariants）**進行驗證，避免綁定內部 Numba 核心實作細節或脆弱的 Streamlit 畫面 DOM 結構。由於 v1 專案完全沒有既有自動化測試（No Prior Art），v2 將從零建立完整的 `pytest` 測試套件，圍繞以下三個高層切入點（Seams）設計：

1. **主切入點 — 核心模擬入口 `run_simulation(recipe, machine_config, sim_config, modules) -> SimulationResult`**（涵蓋 Core、Kinematics 與 Physics 模組）：
   - *運動學與相容性*：驗證 v1 舊格式配方（含 `POR.txt`）匯入正確性、EOS/DNS 機台速度上限切換生效、子步噴嘴插值連續性、以及 Arm 1/2/3（含 `start_from_center` 與 `None` 乾旋步驟）狀態轉移。
   - *連續液膜守恆與收斂性*：驗證全製程「注入總體積 − 甩離體積 − 蒸發體積 ≈ 晶圓殘留液膜體積」的質量守恆；驗證網格加密與 `dt` 減半時的徑向膜厚收斂性。
   - *旋乾物理行為*：驗證零流量旋乾下 Wet Coverage Ratio 隨時間單調遞減、Dry-out Time 隨轉速與蒸發率提升而縮短。
   - *耦合模組與相對比較契約*：驗證 Etching / PRE / Charging 在不同 `dt` 下結果一致、零流量不崩潰、固定 seed 下 PRE 具可重現性，以及 POR 相對比較指標（NU%、Normalized 比值、Diff Map）計算正確。
2. **輔助切入點 A — 校準引擎 `run_calibration(dataset, base_config, ...) -> CalibrationResult`**（涵蓋 Calibration 模組）：
   - 使用固定參數產生的多組合成目標曲線（Synthetic Recovery Test，含單配方與多配方 Train/Validation 分割及 Normalized Shape 模式），驗證 AutoTuner v2 能在限定試驗數內穩定降低 Normalized RMSE 並檢驗 Edge Exclusion 遮罩邏輯。
3. **輔助切入點 B — 多核批次匯出 `run_batch_export(recipes, output_dir, ...)`**（涵蓋 Reporting 與 Batch 模組）：
   - 在暫存目錄針對多份配方執行多核心平行匯出，驗證 CSV、PNG 與串流 MP4 檔案均完整產出、單一壞配方不影響其他配方完成、且全程無任何 GUI 元件依賴。

## Out of Scope

- **不修改或重構現有 v1 檔案**：原有 Tkinter 主程式、粒子引擎與既有生成器在 v2 尚未驗證切換前維持原狀作為參考基準。
- **不實作完整 3D Navier–Stokes CFD 求解**：維持適合互動式工程分析與最佳化調參的 2D 高度平均薄液膜潤滑模型。
- **不宣稱無實驗校準下的絕對量測值（Å / 顆粒數 / V）精準預測**：進階模組定位為提供物理一致的 Recipe 間相對比較與趨勢評估。
- **不在 Streamlit 中實作 30 FPS 即時畫布串流動畫**：改以高速背景求解搭配 Time Scrubber 快照預覽與串流 MP4 播放取代。
- **不撰寫依賴瀏覽器 DOM 的前端自動化 UI 測試**：UI 僅做人工互動驗證，自動化測試聚焦於上述無頭核心 seams。

## Further Notes

- 術語與單位規範請嚴格對照 [GLOSSARY.md](file:///Users/mark/Documents/python/EOS_simulator/EOS_simulator/GLOSSARY.md)。
- 核心架構設計依據 [ADR-0001](file:///Users/mark/Documents/python/EOS_simulator/EOS_simulator/docs/adr/0001-continuum-thin-film-fluid-model.md) 與 [ADR-0002](file:///Users/mark/Documents/python/EOS_simulator/EOS_simulator/docs/adr/0002-streamlit-decoupled-multicore-architecture.md)。
- 既有的 v2 實作工單已建立於 `.scratch/v2-redesign/issues/`（`01` 至 `06`），後續進入實作工單 `03` 與 `05` 時應確保將本規格新增的 **POR 基準比較（NU%、Diff Map）** 與 **Normalized Shape Calibration** 一併納入驗收標準。
