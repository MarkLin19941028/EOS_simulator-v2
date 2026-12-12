# AutoTuner v2 新手完整指南與 `sample_doe` 實戰演練

本指南專為第一次接觸 **EOS Simulator v2 — AutoTuner v2** 的工程師撰寫，內容涵蓋：
1. **核心原理**：白話理解 DOE、跨配方共享倍率 $K^*$、面積加權與貝氏最佳化。
2. **認識測試資料集**：如何利用專案內建的 [`sample_doe/`](../sample_doe) 進行無痛練習。
3. **實戰演練 A（Streamlit 網頁介面）**：從啟動到一鍵套用參數的逐步驟教學。
4. **實戰演練 B（CLI 命令列）**：批次測試 `etching`、`pre`、`charging` 與進階分層校正。
5. **結果判讀與常見問題排錯**：看懂診斷指標、警訊與驗收重點。

---

## 一、AutoTuner v2 是什麼？（原理與設計邏輯）

### 1. 為什麼需要 DOE（多配方實驗設計）？
物理模擬器內部有多個參數共同影響結果（例如蝕刻時間常數 $\tau$、飽和厚度、剪切係數、噴嘴衝擊加成）。如果只拿**單一配方**的實驗曲線來調參數，演算法很容易「湊答案」（調大 A、調小 B 卻得到一樣的曲線），換個轉速就不準。

透過 **DOE 多配方校正**：
- 同時餵入多組不同轉速（RPM）、流量或製程時間的實驗曲線。
- 將資料切分為 **`train`（訓練組，用來調參數）** 與 **`validation`（驗證組，留作驗收，不參與調參）**。
- 要求同一組物理參數**同時解釋所有條件**，藉此排除假解，逼近真實物理特性。

### 2. 為什麼預設使用 Global Scale-Invariant ($K^*$)？
實務量測常因整體膜厚或儀器增益差異而存在一個固定倍率。AutoTuner v2 提供四種曲線正規化模式（`NormalizationMode`）：
- **`Global Scale-Invariant (K*)`（預設，推薦）**：跨所有 `train` 配方共享**單一最佳解析倍率 $K^* = \frac{\sum w \hat{y} \cdot y}{\sum w \hat{y}^2}$**。既能免疫整體倍率漂移，又能完整保留「高轉速 vs. 低轉速」之間的物理縮放關係（例如 `charging_rpm_factor`），並在校正結束後將 $K^*$ 自動折算回寫到 `etching_global_scale` 或 `kpfm_capacitance`。
- **`Normalized Shape (Mean)` / `Min-Max`**：每條曲線各自除以自己的平均值或縮放到 `[0, 1]`，只比對單純的空間分佈形狀。
- **`Absolute Values (None)`**：直接以原始數值尺度計算誤差。

### 3. 空間面積加權與邊緣排除
- **Edge Exclusion（邊緣排除）**：自動剔除超出 `wafer_radius_mm - edge_exclusion_mm` 的晶圓最外圈數據，避免邊緣量測異常干擾擬合。
- **Spatial Weighting（空間權重）**：
  - **`Area-Weighted (r dr)`（預設）**：依環形面積權重計算誤差，符合真實晶圓面積分佈。
  - **`Uniform (Point-by-Point)`**：每個量測點權重相等。

### 4. 兩階段演算法與加速機制
1. **OAT 單因子敏感度篩選（可選）**：先對每個參數做 $\pm 25\%$ 單獨擾動，排出敏感度高低，幫助你先關掉幾乎不影響曲線的參數。
2. **Optuna 多變量貝氏最佳化（`TPESampler(multivariate=True)`）**：考慮參數間交互作用，在有限試驗次數內高效收斂；跨 $\ge 100$ 倍數量級的參數會自動切換為對數尺度（`log=True`）抽樣。
3. **`LiquidTrajectoryCache` 下游快取重播**：只要上游液膜參數固定（且 `etching` 未更動 `etching_tau_s`），Optuna 試驗直接重播磁碟快取的流場軌跡，大幅縮短等待時間。
4. **Multi-Fidelity 粗→細網格驗證**：允許在較粗網格（如 `grid=80`）快速搜尋後，自動挑選 Top-K 候選組回到目標高解析度（如 `128`）重評，並檢查粗細網格漂移是否過大。

---

## 二、事前準備：實驗數據與 Manifest 格式

### 1. 實驗徑向資料 CSV 格式
使用兩欄逗號分隔 CSV（可含標題列，第一欄為半徑 `mm`，第二欄為量測值，至少需 2 筆數值）：
```csv
radius_mm,value
0.0,12.4
10.0,12.1
20.0,11.8
145.0,10.2
```

### 2. CLI Manifest JSON 格式
若使用命令列批次載入多配方，請建立 JSON 清單（注意：`split` 必須填 `"train"` 或 `"validation"`）：
```json
[
  {
    "name": "DOE_LowRPM",
    "recipe": "recipes/low_rpm.json",
    "exp_csv": "exp_data/low_rpm_etch.csv",
    "split": "train",
    "weight": 1.0
  },
  {
    "name": "DOE_ValRPM",
    "recipe": "recipes/val_rpm.json",
    "exp_csv": "exp_data/val_rpm_etch.csv",
    "split": "validation",
    "weight": 1.0
  }
]
```

---

## 三、認識練習資料集：`sample_doe/`

專案根目錄已附帶一套完整的合成 DOE 測試資料 [`sample_doe/`](../sample_doe)。它的「實驗 CSV」是由一組刻意偏移過的隱藏物理參數（外加少許高斯雜訊）在 `grid=128` 模擬生成的，而配方 JSON 保留基準 `SimConfig`，用來測試 AutoTuner 能否成功壓低誤差並還原物理參數。

- **4 個配方（`sample_doe/recipes/`）**：
  - `doe_200rpm_1200ml.json`（`train`：200 RPM、1200 mL/min）
  - `doe_300rpm_1500ml_por.json`（`train`：300 RPM、1500 mL/min，POR 基準）
  - `doe_800rpm_2000ml.json`（`train`：800 RPM、2000 mL/min）
  - `doe_500rpm_1600ml_val.json`（`validation`：500 RPM、1600 mL/min）
- **12 份實驗曲線（`sample_doe/exp_data/`）**：每個配方各有 `*_etching.csv`、`*_pre.csv` 與 `*_charging.csv`。
- **3 份 CLI 清單**：`manifest_etching.json`、`manifest_pre.json`、`manifest_charging.json`。
- **隱藏標準答案**：[`sample_doe/ground_truth_params.json`](../sample_doe/ground_truth_params.json)。

---

## 四、實戰演練 A：Streamlit 網頁介面（推薦新手入門）

### Step 1：啟動 App 並切換頁面
在專案根目錄執行：
```bash
.venv/bin/streamlit run eos_sim/ui/app.py
```
瀏覽器開啟後，在左側導覽列選擇 **`AutoTuner v2 (DOE Calibration)`**（或對應的 AutoTuner v2 頁面）。

### Step 2：設定上方 3 排控制列
以測試 **Etching（蝕刻）** 為例：
1. **第 1 排（模組與指標設定）**：
   - **Target Physics Module**：選 `Etching Amount`。
   - **Curve Normalization**：維持預設 **`Global Scale-Invariant (K*)`**。
   - **Spatial Weighting**：維持預設 **`Area-Weighted (r dr)`**。
   - **Edge Exclusion (mm)**：`3.0`。
   - **Calibration Grid Resolution**：設為 **`80`**（可加快搜尋並實際體驗最後從 `80` → `128` 的 Multi-Fidelity 驗證）。
2. **第 2 排（搜尋與隨機種子）**：
   - **Optuna Trials**：`25`（正式調校可用 `40`～`60`）。
   - **Parallel Workers (ProcessPool)**：設為實體 CPU 核心數的一半（例如 `2` 或 `4`）。
   - **Optuna Sampler Seed**：`42`。
   - *(若目標選 `Particle Removal (PRE%)`，右側 **Fixed PRE Seed (Noise-Free)** 維持 `42`。)*
3. **第 3 排（進階分層與 Multi-Fidelity）**：
   - **Include Upstream Thin Film Parameters**：新手首次練習保持**不勾選**（走高速下游快取重播）。
   - **Two-Stage Hierarchical Mode**：保持關閉。
   - **Multi-Fidelity Top-K Verification**：維持 **`3`**。
   - **Mesh Drift Warning Threshold (%)**：維持 **`15.0`**。
   - **Local Refinement Trials**：先設 **`0`**。

### Step 3：逐筆匯入 `sample_doe` 資料集
在 **1. Multi-Recipe DOE Dataset (Train / Validation)** 展開 `Add Experimental Radial Curve Entry`，依序加入以下 4 筆（每填完一筆就按 **Add Dataset Entry**）：

| 筆數 | Entry Name | Experimental Radial CSV (`sample_doe/exp_data/`) | Optional Recipe Override (`sample_doe/recipes/`) | Split | Weight |
| :---: | :--- | :--- | :--- | :---: | :---: |
| 1 | `DOE_200rpm` | `doe_200rpm_1200ml_etching.csv` | `doe_200rpm_1200ml.json` | **`train`** | `1.0` |
| 2 | `DOE_300rpm_POR` | `doe_300rpm_1500ml_por_etching.csv` | `doe_300rpm_1500ml_por.json` | **`train`** | `1.0` |
| 3 | `DOE_800rpm` | `doe_800rpm_2000ml_etching.csv` | `doe_800rpm_2000ml.json` | **`train`** | `1.0` |
| 4 | `DOE_500rpm_VAL` | `doe_500rpm_1600ml_val_etching.csv` | `doe_500rpm_1600ml_val.json` | **`validation`** | `1.0` |

完成後，下方資料表應顯示共 4 筆（3 筆 `train`、1 筆 `validation`）。

### Step 4：檢視搜尋空間
在 **2. Core Shape Parameters & Search Space**：
- 系統已自動勾選核心形狀參數（如 `etching_tau_s`、`etching_saturation_thickness_um`、`etching_impingement_bonus`、`etching_shear_coeff`）。
- 純倍率參數（`etching_global_scale`）預設不勾選，會由 $K^*$ 解析反推。
- 跨數量級參數右側會自動標示 **`Scale: log`**。

### Step 5：執行 OAT 敏感度與 Optuna 校正
1. 先點擊 **Run OAT Sensitivity Screening**，觀察長條圖與敏感度排序表。
2. 接著點擊 **Run DOE Calibration (Optuna)**，等待進度條跑完（含最後的高解析度 Top-3 重評）。

### Step 6：判讀結果與診斷
在 **3. Calibration Diagnostics & Best Parameters** 依序檢查：
1. **KPI 指標卡**：確認 `Calibrated Train NRMSE` 與 `Validation NRMSE` 均大幅低於 Baseline，且 `Train Mean R²` 接近 `1.0`。
2. **Warnings 警訊區**：檢查是否出現自由度不足、參數貼界（`boundary_warnings`）、鬆散約束（`loosely_determined`）或網格漂移（`drift_warning`）警告。
3. **參數表與 Identifiability**：
   - 將 `Calibrated` 數值與 [`ground_truth_params.json`](../sample_doe/ground_truth_params.json) 比對。
   - 觀察 `Top-10% Range`、`Top-10% IQR` 與 `Identifiability` 欄位，確認關鍵參數已收斂為 `Tightly Constrained` 或 `Moderately Constrained`。
4. **WIWNU% 與 Zone Breakdown**：
   - 查看每組配方的 `Exp WIWNU%` vs `Pred WIWNU%`（`ΔWIWNU (pp)` 越小越好）。
   - 查看 `Center / Mid / Edge Zone Error Breakdown`，確認三個區域皆無異常偏差。
5. **Multi-Fidelity 驗證表**：
   - 確認 `Grid 80 → 128` 的 `Rel Drift (%)` 在門檻內，且最終選中的是高解析度下誤差最低的候選組。
6. **圖表分頁**：切換 `Radial Fit (Exp vs Pred)`（可切 `Normalized Shape` / `Raw Scale`）、`Residual Diagnostics` 與 `Optimization History`。

### Step 7：一鍵套用並回主模擬驗證
點擊 **Apply Best Parameters to Active Config**，再切回主模擬頁面（或 `Physics Explorer`）以 `grid=128` 實際跑一次配方，確認 2D 物理場圖正常。

---

## 五、實戰演練 B：CLI 命令列（一鍵批次實測）

若不想手動上傳檔案，直接透過 `sample_doe/manifest_*.json` 執行最有效率：

### 1. 測試 Etching（標準 Multi-Fidelity 校正）
```bash
.venv/bin/python -m eos_sim.cli calibrate \
  --manifest sample_doe/manifest_etching.json \
  --target etching \
  --normalization global_scale \
  --spatial-weighting area \
  --edge-exclusion-mm 3.0 \
  --grid 80 \
  --verify-top-k 3 \
  --drift-warning-threshold 0.15 \
  --sensitivity \
  --trials 25 \
  --workers 4 \
  --output-config ./outputs/sample_test/etching_best_config.json \
  --output-report ./outputs/sample_test/etching_report.json
```

### 2. 測試 PRE% 與 Charging
```bash
# PRE%（固定 pre_seed=42 + 下游快取加速）
.venv/bin/python -m eos_sim.cli calibrate \
  --manifest sample_doe/manifest_pre.json \
  --target pre \
  --pre-seed 42 \
  --grid 80 \
  --verify-top-k 3 \
  --trials 25 \
  --workers 4 \
  --output-config ./outputs/sample_test/pre_best_config.json \
  --output-report ./outputs/sample_test/pre_report.json

# Charging (KPFM)（跨 RPM 辨識 charging_rpm_factor + K* 回寫 kpfm_capacitance）
.venv/bin/python -m eos_sim.cli calibrate \
  --manifest sample_doe/manifest_charging.json \
  --target charging \
  --grid 80 \
  --verify-top-k 3 \
  --trials 25 \
  --workers 4 \
  --output-config ./outputs/sample_test/charging_best_config.json \
  --output-report ./outputs/sample_test/charging_report.json
```

### 3. 進階測試：兩階段分層上游校正 + 高解析度局部微調
當懷疑連上游液膜或噴嘴衝擊半徑都需要調整時，可加上 `--include-upstream --hierarchical`：
```bash
.venv/bin/python -m eos_sim.cli calibrate \
  --manifest sample_doe/manifest_etching.json \
  --target etching \
  --include-upstream \
  --hierarchical \
  --upstream-trials 10 \
  --trials 20 \
  --grid 80 \
  --verify-top-k 3 \
  --verify-local-refinement-trials 5 \
  --workers 4 \
  --output-config ./outputs/sample_test/etching_hier_config.json \
  --output-report ./outputs/sample_test/etching_hier_report.json
```

### 4. 用校正後的 Config 執行高解析度驗證
檢查 `./outputs/sample_test/etching_best_config.json` 確認 `grid_resolution` 保留為 `128` 後，直接跑驗證配方：
```bash
.venv/bin/python -m eos_sim.cli run \
  sample_doe/recipes/doe_500rpm_1600ml_val.json \
  --config ./outputs/sample_test/etching_best_config.json \
  --output-dir ./outputs/sample_test/val_verify \
  --etching
```

---

## 六、驗收檢查表與常見問題（FAQ）

### 快速驗收檢查表
- [ ] `best_train_nrmse` 與 `best_val_nrmse` 均明顯低於 `baseline_*`。
- [ ] `etching_best_config.json` 的 `grid_resolution` 維持目標高解析度（`128`），未被 `grid=80` 覆蓋。
- [ ] `global_scale_factor` ($K^*$) 已折算回寫至 `etching_global_scale` 或 `kpfm_capacitance`。
- [ ] `Exp WIWNU%` 與 `Pred WIWNU%` 接近，且 Center / Mid / Edge 無嚴重單區偏斜。
- [ ] 自動化測試通過：`.venv/bin/pytest tests/test_calibration.py tests/test_calibration_jobs.py`

### 常見問題排錯
1. **為什麼某個參數顯示 `Loosely Determined`？**  
   代表在表現最好的前 10% trials 裡，該參數數值仍然可以大幅變動而不影響誤差——這通常表示**現有 DOE 配方的條件差異不夠大**（例如缺乏不同轉速或不同時間的對照組），建議補充新的 DOE 條件或先固定該參數。
2. **跳出 `hit its low/high search bound` 貼界警告怎麼辦？**  
   代表最佳值被搜尋邊界卡住了。請檢查該參數的物理單位與上下限是否設得太窄，或確認是否漏掉了上游流場參數（可嘗試展開 `Include Upstream Thin Film Parameters`）。
3. **跳出 `Mesh convergence drift` 網格漂移警告怎麼辦？**  
   代表 `Calibration Grid Resolution`（如 `80`）與目標解析度（`128`）差異過大。可把校正網格調高（如 `100` 或 `128`；純下游模組因有快取重播，調高網格的額外耗時很小），或增加 `Local Refinement Trials`（如 `5`～`10`）在高解析度下做局部微調。
4. **跳出 `Underdetermined` 警告怎麼辦？**  
   代表 `train` 配方數量少於可調參數數量。請先跑 OAT 篩選關掉低敏感度參數，或增加不同製程條件的訓練配方。
