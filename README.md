# EOS Simulator v2

**EOS Simulator v2** 是針對 **300 mm 單片濕式製程（Single-Wafer Wet Processing）** 設計的新一代連續體薄膜流體與耦合多物理場模擬平台。相較於傳統離散粒子（Lagrangian）近似法，v2 核心改採 **2D Eulerian 連續體潤滑方程式（Continuum Thin-Film Lubrication Solver）** 與 **Numba 多核心平行運算**，可精確追蹤液膜厚度 $h(x, y, t)$、壁面剪應力 $\tau_w$、化學藥液新鮮度 $c$ 與旋乾乾涸前緣（Dry-out Front），並直接耦合計算 **蝕刻量（Etching Amount）**、**微粒去除率（PRE & Defect Map）** 與 **靜電表面電位（Charging / KPFM）**。

系統提供三種使用介面：**互動式 Streamlit 網頁介面**、**無頭命令列工具（`eos-sim` CLI）** 與 **可程式化 Python 核心套件**，適合製程工程師進行配方設計、POR 比較、實驗數據擬合（AutoTuner v2）與大量批次分析。

---

## 目錄

- [一、系統運作原理簡述](#一系統運作原理簡述)
- [二、系統需求與相依套件](#二系統需求與相依套件)
- [三、完整指令速查表 (macOS 與 Windows)](#三完整指令速查表-macos-與-windows)
  - [1. 環境建立與套件安裝](#1-環境建立與套件安裝)
  - [2. 啟動網頁應用程式 (Streamlit App)](#2-啟動網頁應用程式-streamlit-app)
  - [3. 命令列無頭模式 (Headless CLI)](#3-命令列無頭模式-headless-cli)
  - [4. 自動化測試與型別驗證](#4-自動化測試與型別驗證)
- [四、新手快速上手操作指南](#四新手快速上手操作指南)
  - [步驟 1：啟動應用程式](#步驟-1啟動應用程式)
  - [步驟 2：設定機台與製程配方](#步驟-2設定機台與製程配方)
  - [步驟 3：檢視各物理分析與工具頁面](#步驟-3檢視各物理分析與工具頁面)
    - [補充說明：常用物理名詞與工程單位對照](#補充說明常用物理名詞與工程單位對照)
  - [步驟 4：匯入與匯出配方或實驗資料](#步驟-4匯入與匯出配方或實驗資料)
- [五、進階應用：CLI 批次運算與 AutoTuner v2 參數校正](#五進階應用cli-批次運算與-autotuner-v2-參數校正)
  - [1. 單一模擬與多核心批次匯出](#1-單一模擬與多核心批次匯出)
  - [2. AutoTuner v2 自動參數校正](#2-autotuner-v2-自動參數校正)
- [六、常見問題與排錯指南](#六常見問題與排錯指南)
- [七、專案目錄結構與進階文件](#七專案目錄結構與進階文件)
- [八、Windows 打包與公司電腦部署指南 (PyInstaller)](#八windows-打包與公司電腦部署指南-pyinstaller)

---

## 一、系統運作原理簡述

EOS Simulator v2 採用 **核心與介面解耦（Headless Core + UI）** 與 **雙層平行運算** 架構：

1. **幾何與運動學（`eos_sim/core/kinematics.py`）**
   - 支援 **EOS**（最大噴嘴移動速度 $250\text{ mm/s}$）與 **DNS**（最大噴嘴移動速度 $366\text{ mm/s}$）機台預設幾何，亦可自訂手臂樞軸、臂長、起始/結束角度與停駐時間。
   - 每個製程步驟（`Process`）可在單一配方（`Recipe`）中獨立指定手臂（`Arm 1/2/3` 或 `None` 乾甩）、流量 $Q$、轉速模式（`Simple` 定速或 `Speed Ramp` 線性升降速）、掃描路徑點（`Arc Percent [-100, 100]`）與液體物性（如藥液、DIW 純水、IPA 異丙醇）。

2. **2D 連續體薄膜流體求解器（`eos_sim/physics/film_solver.py`）**
   - 在隨晶圓旋轉的座標系（Wafer Frame）下求解質量守恆薄膜潤滑偏微分方程式：
     - **離心力驅動流（Emslie–Bonner–Peck）**：與 $\omega^2 r h^3 / (3\mu)$ 成正比。
     - **表面張力 / 毛細整平** 與 **質量守恆噴嘴注液**（依實際流量 $Q$ 注入）。
     - **轉速相依蒸發項**：可模擬 Spin-Dry 旋乾過程與乾涸前緣（Dry-out Front）推進。
   - 透過 `@njit(parallel=True)` 與自適應 CFL 子步長控制確保高轉速數值穩定性，並輸出統一物理場 $(h, \mathbf{u}, \tau_w, c)$。

3. **三大耦合多物理場模組**
   - **Etching Amount（`eos_sim/physics/etching.py`）**：結合化學新鮮度 $c$、液膜飽和度與剪應力 $\tau_w$ 質傳增強計算累積蝕刻量。
   - **PRE & Defect Map（`eos_sim/physics/pre.py`）**：依據流體拖曳力/剪應力 $\tau_w$、噴嘴衝擊與粒子傳輸/再沉積效應，計算微粒去除率（PRE%）與殘留微粒空間分佈。
   - **Charging / KPFM（`eos_sim/physics/charging.py`）**：計算流動感應電荷分離、表面擴散、介電弛豫與甩離損耗所產生的殘留表面電位（V）。

4. **雙層平行加速**
   - **單次模擬內部平行**：Numba `prange` 平行化網格運算。
   - **多配方 / 多試驗平行**：批次匯出（`Batch Export`）與 AutoTuner v2（`Optuna`）透過 `ProcessPoolExecutor` 在多顆 CPU 核心間平行執行。

---

## 二、系統需求與相依套件

- **作業系統**：macOS、Windows 10/11、Linux
- **Python 版本**：`>= 3.11`（建議 3.11 或 3.12）
- **硬體建議**：4 核心以上 CPU（開啟多核心 Batch / AutoTuner 時效益顯著）、8 GB 以上記憶體

主要相依套件如下（完整清單見 [`requirements.txt`](requirements.txt) 與 [`pyproject.toml`](pyproject.toml)）：

| 類別 | 套件與最低版本 | 用途說明 |
| :--- | :--- | :--- |
| **核心數值計算** | `numpy>=1.26.0`, `numba>=0.60.0`, `pandas>=2.0.0` | 矩陣運算、JIT 平行物理核心、表格與 CSV 處理 |
| **視覺化與影音匯出** | `matplotlib>=3.8.0`, `plotly>=5.20.0`, `opencv-python-headless>=4.9.0`, `pillow>=10.0.0` | 2D 熱圖 / 1D 徑向曲線、串流 MP4 影片與 PNG 圖表匯出 |
| **互動式網頁介面** | `streamlit>=1.51.0` | 多分頁 Web UI、背景工作管理與即時預覽元件 |
| **自動參數校正** | `optuna>=3.6.0` | AutoTuner v2 貝氏最佳化搜尋引擎 |
| **測試與靜態檢查** | `pytest>=8.0.0`, `mypy>=1.10.0` | 單元測試、物理守恆驗證與型別檢查 |

---

## 三、完整指令速查表 (macOS 與 Windows)

請先開啟終端機並切換至專案根目錄（`EOS_simulator v2`）。

### 1. 環境建立與套件安裝

#### macOS / Linux (zsh / bash)

```bash
# 1. 建立虛擬環境
python3 -m venv .venv

# 2. 啟用虛擬環境
source .venv/bin/activate

# 3. 更新 pip 並安裝所有相依套件
python -m pip install --upgrade pip
pip install -r requirements.txt

# 4. 以可編輯模式安裝 eos-sim（註冊 eos-sim CLI 指令）
pip install -e ".[reporting,calibration,ui,dev]"
```

#### Windows (PowerShell)

```powershell
# 1. 建立虛擬環境（確認已安裝 Python 3.11+）
py -3.11 -m venv .venv

# 2. 啟用虛擬環境
.\.venv\Scripts\Activate.ps1

# 3. 更新 pip 並安裝所有相依套件
python -m pip install --upgrade pip
pip install -r requirements.txt

# 4. 以可編輯模式安裝 eos-sim（註冊 eos-sim CLI 指令）
pip install -e ".[reporting,calibration,ui,dev]"
```

> **提示**：若僅需透過 `requirements.txt` 安裝並註冊 CLI，可執行 `pip install -r requirements.txt` 後再執行 `pip install -e . --no-deps`。

---

### 2. 啟動網頁應用程式 (Streamlit App)

啟用虛擬環境後，執行以下指令即可在瀏覽器開啟互動介面（預設網址 `http://localhost:8501`）：

```bash
# macOS / Linux / Windows 皆適用
streamlit run eos_sim/ui/app.py
```

若需要指定其他連接埠（例如 8502）：

```bash
streamlit run eos_sim/ui/app.py --server.port 8502
```

---

### 3. 命令列無頭模式 (Headless CLI)

安裝專案後可直接使用 `eos-sim` 指令（或以 `python -m eos_sim.cli` 執行），適合自動化腳本與伺服器運算：

```bash
# 查看所有子指令與參數說明
eos-sim --help

# 執行單一配方模擬並輸出所有物理場、移動軌跡與 MP4 影片
eos-sim run POR.txt --output-dir ./outputs/por_run --etching --pre --charging --moving-pattern --video

# 使用 4 核心平行執行整個資料夾內的配方，並以 POR 為基準產生比較報表
eos-sim batch --input-dir ./recipes --output-dir ./outputs/batch --workers 4 --por POR --etching --pre --charging

# 執行 AutoTuner v2 單配方或 Manifest 參數校正（搭配 OAT 敏感度分析）
eos-sim calibrate --manifest ./calibration_manifest.json --target etching --sensitivity --trials 30 --workers 4 --output-config ./outputs/best_config.json
```

---

### 4. 自動化測試與型別驗證

```bash
# 執行完整 pytest 測試套件
pytest

# 執行靜態型別檢查
mypy eos_sim
```

---

## 四、新手快速上手操作指南

### 步驟 1：啟動應用程式

1. 確認終端機已啟用 `.venv`（命令列前方應出現 `(.venv)`）。
2. 執行 `streamlit run eos_sim/ui/app.py`。
3. 瀏覽器自動開啟 **EOS Simulator v2**。系統啟動時會自動載入專案根目錄的預設配方 [`POR.txt`](POR.txt)，您可以直接開始模擬或修改參數。

---

### 步驟 2：設定機台與製程配方

在左側邊欄 **Workspace** 選擇第一個頁面 **`Recipe & Machine Editor`**（預設頁面）：

1. **選擇機台與旋轉方向**：
   - 可選擇 **EOS** 或 **DNS** 機台預設組態（包含手臂幾何與最大移動速度），並設定晶圓旋轉方向（`ccw` 逆時針或 `cw` 順時針）。
2. **管理製程步驟（Process Strip）**：
   - 一個配方可包含多個依序執行的 `Process`（例如：步驟 1 藥液蝕刻 → 步驟 2 DIW 水洗 → 步驟 3 IPA 乾燥或高轉速乾甩）。
   - 點擊上方流程條可新增、複製、刪除或切換編輯各個 Process。
3. **調整單一 Process 參數**：
   - **Arm & Flow**：選擇噴嘴手臂（`Arm 1` / `Arm 2` / `Arm 3`，或選 `None` 代表不噴液的純乾甩）、流量 `flow_rate (mL/min)` 與時間 `total_duration (s)`。
   - **Spin Mode**：選擇定速 `Simple (RPM)` 或線性變速 `Speed Ramp`。
   - **Fluid Properties**：設定或套用液體物性（黏度 $\mu$、表面張力 $\sigma$、密度 $\rho$、蒸發率、導電度與介電常數）。
   - **Sweep Steps Editor**：編輯噴嘴掃描路徑點，包含位置 `Arc Percent (-100% ~ +100%)` 與速度百分比 `Speed (0% ~ 100%)`。
4. **即時流體模擬與軌跡預覽（Live Recipe Simulation & Moving Pattern）**：
   - 在下方預覽區啟動模擬，可透過時間軸（Time Scrubber）觀察液膜厚度 $h(x, y, t)$ 隨時間的變化、噴嘴相對晶圓的移動軌跡（Moving Pattern）、濕潤覆蓋率（Wet Coverage %）與乾涸時間（Dry-out Time）。
   - 模擬完成後，結果會自動存入 session 的 **Simulation Library**，供後續比較頁面使用。

---

### 步驟 3：檢視各物理分析與工具頁面

透過左側邊欄 **Workspace** 單選選單，可切換至以下六個專業頁面：

| Workspace 頁面 | 功能說明 | 主要輸出與視覺化 |
| :--- | :--- | :--- |
| **Etching Amount Explorer** | 調整蝕刻耦合參數（反應時間常數 $\tau$、飽和膜厚、剪應力係數等）並執行模擬 | 2D 蝕刻量熱圖、1D 徑向分佈曲線、隨時間演化圖、CSV / PNG / MP4 |
| **PRE & Defect Map Explorer** | 模擬微粒去除率與殘留缺陷分佈（設定 $\alpha, \beta$、參考流量、初始微粒數等） | 殘留微粒 2D Defect Map、徑向 PRE% 曲線、演化曲線與 CSV / PNG / MP4 |
| **Charging (KPFM) Explorer** | 模擬流動帶電與表面電位分布（設定帶電效率、表面擴散、KPFM 電容等） | 2D 表面電位圖（V）、1D 徑向電位曲線、演化圖與 CSV / PNG / MP4 |
| **POR Comparison & 2D Diff** | 同時比對多個配方與基準配方（POR）的差異（支援直接在頁面內批次補跑尚未模擬的配方） | Uniformity 統計表、POR 正規化比值、多配方 1D 徑向疊圖、2D 差值圖（Candidate − POR） |
| **AutoTuner v2 (DOE Calibration)** | 匯入實驗徑向數據與多個 DOE 配方，利用 Optuna 自動搜尋最佳物理參數 | Train/Validation NRMSE、$R^2$、OAT 參數敏感度排序、擬合與殘差圖、最佳化 `SimConfig` JSON |
| **Batch Export Console** | 上傳或選取多個配方檔，以多核心平行計算並一次匯出完整報告 | 各配方執行狀態、POR 比較總表與一鍵下載完整 `eos_sim_batch_outputs.zip` |

#### 補充說明：常用物理名詞與工程單位對照

為了確保與機台端對接一致，介面展示皆採用工程單位（內部求解器會自動轉換為 SI 單位）：

| 名詞 | 顯示單位 | 意義說明 |
| :--- | :--- | :--- |
| **Wafer Radius / Coordinates** | $\text{mm}$ | 標準 300 mm 晶圓半徑 $R = 150\text{ mm}$，中心為 $(0, 0)$ |
| **Film Thickness ($h$)** | $\mu\text{m}$ | 晶圓表面局部液膜厚度 |
| **Flow Rate ($Q$)** | $\text{mL/min}$ | 噴嘴液體體積流率 |
| **Spin Speed** | $\text{RPM}$ | 晶圓轉速 |
| **Arc Percent** | `%` (`[-100, 100]`) | 噴嘴沿手臂掃描圓弧的正規化角度位置（`-100%` 為起點，`+100%` 為終點） |
| **Edge Exclusion** | $\text{mm}$ | 計算均勻度與實驗擬合誤差時，從晶圓最外緣扣除不計的邊緣寬度（例如 `3 mm`，即僅計 $r \le 147\text{ mm}$） |
| **Wet Coverage Ratio** | `%` | 晶圓有效面積內液膜厚度 $h \ge h_{\text{crit}}$（臨界潤濕厚度）的面積比例 |
| **Dry-out Time** | $\text{s}$ | 從旋乾開始到 Wet Coverage Ratio 降至目標門檻以下所需的時間 |

更多完整術語定義請參閱 [`GLOSSARY.md`](GLOSSARY.md)。

---

### 步驟 4：匯入與匯出配方或實驗資料

1. **支援的配方格式**：
   - **v2 JSON 格式（`.json`）**：完整保留 v2 所有 `Recipe`、`MachineConfig` 與 `SimConfig` 設定，建議作為日常儲存與交換格式。
   - **v1 Legacy 文字 / CSV 格式（`.txt` / `.csv`）**：相容舊版設定檔格式（可參考 [`POR.txt`](POR.txt) 結構），匯入時會自動對應至 v2 參數結構。
2. **實驗徑向資料 CSV 格式（供 AutoTuner v2 使用）**：
   - 使用標準兩欄逗號分隔 CSV（可含標題列，第一欄為半徑 $\text{mm}$，第二欄為實驗量測值）：
     ```csv
     radius_mm,value
     0.0,12.4
     10.0,12.1
     20.0,11.8
     ...
     145.0,10.2
     ```

---

## 五、進階應用：CLI 批次運算與 AutoTuner v2 參數校正

### 1. 單一模擬與多核心批次匯出

**`eos-sim run`（單一配方）**：
```bash
eos-sim run POR.txt \
  --output-dir ./outputs/por \
  --machine eos \
  --grid 150 \
  --etching --pre --charging --moving-pattern --video \
  --json-summary ./outputs/por/summary.json
```

**`eos-sim batch`（多核心批次運算）**：
```bash
eos-sim batch \
  --input-dir ./my_recipes \
  --output-dir ./outputs/doe_batch \
  --workers 4 \
  --por POR \
  --etching --pre --charging
```
常用參數說明：
- `--machine {eos,dns}`：覆寫機台組態。
- `--config <path.json>`：載入自訂或已校正的 `SimConfig` JSON 檔。
- `--grid <int>`：覆寫網格解析度（例如測試用 `100` 或高精度 `200`）。
- `--workers <int>`：設定 `ProcessPoolExecutor` 平行程序數量。
- `--no-film`：若僅需耦合指標可略過液膜 CSV/PNG 輸出以節省空間。

---

### 2. AutoTuner v2 自動參數校正

當需要同時針對多組 DOE 實驗曲線進行參數擬合時，可建立一個 JSON Manifest（例如 `manifest.json`）：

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
    "name": "DOE_HighRPM",
    "recipe": "recipes/high_rpm.json",
    "exp_csv": "exp_data/high_rpm_etch.csv",
    "split": "validation",
    "weight": 1.0
  }
]
```

接著執行 `eos-sim calibrate`：

```bash
eos-sim calibrate \
  --manifest manifest.json \
  --target etching \
  --normalization global_scale \
  --edge-exclusion-mm 3.0 \
  --sensitivity \
  --trials 40 \
  --workers 4 \
  --output-config ./calibrated_sim_config.json \
  --output-report ./calibration_report.json
```
- `--target`：可選 `etching`、`pre` 或 `charging`。
- `--normalization`：可選 `global_scale`（預設，跨配方共享全域最佳比例係數 $K^*$，保留轉速/流量/時間跨配方尺度關係並自動回寫實體比例參數）、`mean`（單一配方平均值正規化）、`minmax` 或 `none`。
- `--sensitivity`：在 Optuna 最佳化前先執行 OAT（One-at-a-Time）單因子敏感度篩選。

---

## 六、常見問題與排錯指南

1. **執行 `streamlit` 或 `eos-sim` 時出現 `command not found`（找不到指令）**
   - **原因**：未啟用虛擬環境，或尚未安裝專案套件。
   - **解法**：確認執行 `source .venv/bin/activate`（macOS/Linux）或 `.\.venv\Scripts\Activate.ps1`（Windows），並確認已執行 `pip install -e ".[reporting,calibration,ui,dev]"`。亦可暫時使用 `.venv/bin/python -m streamlit run eos_sim/ui/app.py` 啟動。

2. **Windows PowerShell 執行 `Activate.ps1` 被系統阻擋（Execution Policy 錯誤）**
   - **原因**：Windows 預設禁止執行未簽署的 PowerShell 腳本。
   - **解法**：在 PowerShell 執行一次以下指令放寬當前使用者權限後再重新啟用虛擬環境：
     ```powershell
     Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
     ```

3. **第一次執行模擬等待時間明顯較久，第二次之後很快？**
   - **原因**：物理核心使用 **Numba JIT (`@njit`)** 即時編譯為原生機器碼。首次呼叫該物理模組時會進行編譯快取（約數秒），後續在同一個程序或快取命中時即會恢復高速運算。

4. **匯入舊版 `.txt` 配方時出現編碼錯誤或欄位讀不到？**
   - **原因**：Windows 記事本存檔可能帶有 UTF-8 BOM 或 Big5/CP1252 編碼，或區段標籤拼寫與標準格式不符。
   - **解法**：系統內建 `utf-8-sig`、`utf-8`、`cp1252`、`big5` 自動回退讀取。請對照專案根目錄的 [`POR.txt`](POR.txt) 檢查 `[GLOBAL]`、`[PHYSICS_SYSTEM]` 與 `[PROCESS_1]` 等段落標題是否完整。

5. **OpenCV (`cv2`) 安裝或匯入衝突**
   - **原因**：同一環境同時安裝了 `opencv-python` 與 `opencv-python-headless` 可能會發生相依性衝突。
   - **解法**：本專案標準依賴為 `opencv-python-headless`。請執行 `pip uninstall -y opencv-python opencv-python-headless && pip install opencv-python-headless>=4.9.0`。

6. **Batch 批次匯出或 AutoTuner 運算時電腦卡頓、記憶體飆高**
   - **原因**：`workers` 數量設定過高（每個 worker 皆會配置網格陣列與 Numba 執行緒），或單次模擬網格 `--grid` 過大。
   - **解法**：將 `--workers` 調降為實體 CPU 核心數的一半（例如 2 或 4），並在 AutoTuner 校正初期先使用較小的校正網格（如 `--grid 80` 或 `100`），找出參數後再以高解析度驗證。

7. **Streamlit 無法開啟或預設 Port `8501` 已被佔用**
   - **解法**：關閉舊的終端機分頁，或改用其他連接埠啟動：`streamlit run eos_sim/ui/app.py --server.port 8502`。

8. **如何確認環境安裝是否完全正常？**
   - 在虛擬環境中執行 `pytest`，若所有測試通過即代表物理引擎、CLI 與報告匯出模組皆可正常運作。

---

## 七、專案目錄結構與進階文件

```text
EOS_simulator v2/
├── eos_sim/                  # v2 核心程式套件
│   ├── core/                 # 設定綱要 (SimConfig)、資料模型、單位轉換、運動學與配方 I/O
│   ├── physics/              # 連續體薄膜求解器、PRE、Etching、Charging 與背景預覽管理
│   ├── calibration/          # AutoTuner v2 (Optuna DOE 校正、OAT 敏感度分析與指標)
│   ├── reporting/            # 單次/多核心批次匯出、POR 比較統計與串流 MP4 輸出
│   ├── ui/                   # Streamlit 網頁介面與 Plotly/Component 互動視覺化
│   └── cli.py                # eos-sim 無頭命令列入口
├── tests/                    # pytest 單元測試、物理不變量與迴歸測試
├── docs/
│   └── adr/                  # 架構決策紀錄 (ADR-0001, ADR-0002)
├── GLOSSARY.md               # 領域術語、物理定義與單位規範
├── POR.txt                   # 預設基準測試配方 (v1 legacy 相容範例)
├── pyproject.toml            # 套件組態、可選依賴與 pytest/mypy 設定
└── requirements.txt          # 完整 Python 相依套件清單
```

進階設計與規範文件：
- [領域詞彙表與單位規範 (`GLOSSARY.md`)](GLOSSARY.md)
- [ADR-0001：連續體薄膜流體模型設計 (`0001-continuum-thin-film-fluid-model.md`)](docs/adr/0001-continuum-thin-film-fluid-model.md)
- [ADR-0002：去耦合核心、Streamlit UI 與多核心架構 (`0002-streamlit-decoupled-multicore-architecture.md`)](docs/adr/0002-streamlit-decoupled-multicore-architecture.md)

---

## 八、Windows 打包與公司電腦部署指南 (PyInstaller)

若需將 **EOS Simulator v2** 分發至未安裝 Python 的公司 Windows 電腦執行，專案提供專用的打包入口 [`main.py`](main.py)、[`eos_simulator.spec`](eos_simulator.spec) 與 Windows 一鍵打包腳本 [`build_windows.ps1`](build_windows.ps1)（或雙擊 [`build_windows.bat`](build_windows.bat)）。

### 1. 在 Windows 環境打包

PyInstaller 不支援跨作業系統編譯，請於 Windows 電腦啟用 `.venv` 後執行：

```powershell
# 安裝 PyInstaller（僅打包電腦需要）
pip install pyinstaller

# 預設以資料夾模式 (--onedir) 打包（推薦：啟動快、企業防毒相容性高）
.\build_windows.ps1
```

- 預設輸出位置：`dist\EOS_Simulator\EOS_Simulator.exe`（將整個 `dist\EOS_Simulator\` 資料夾壓縮後即可分發給其他 Windows 電腦使用，無須安裝 Python）。
- 若確實需要單一 `.exe` 檔案（`--onefile`），可執行：
  ```powershell
  .\build_windows.ps1 -OneFile
  ```
  （註：`--onefile` 每次啟動需先解壓科學運算套件至 `%TEMP%`，啟動較慢且較易受企業防毒深度掃描影響，日常建議使用預設 `--onedir`。）

### 2. 外部 `POR.txt` 即時覆蓋（免重新打包）

- 程式已內建預設 [`POR.txt`](POR.txt)，開箱即可執行。
- 若使用者需替換預設基準配方，只需將自訂的 `POR.txt` 放在 **`EOS_Simulator.exe` 同層目錄**並重啟應用程式，系統會優先讀取外部 `POR.txt`。

### 3. 公司 Windows 電腦常見防護與環境設定

[`main.py`](main.py) 啟動時已自動處理以下企業環境常見問題：
- **公司 Proxy 攔截本機連線**：自動於 `NO_PROXY` / `no_proxy` 補入 `localhost,127.0.0.1`，並綁定 `127.0.0.1` 與可用連接埠（預設 `8501`，被佔用時自動順延）。
- **多核心運算 (`ProcessPoolExecutor`)**：入口最頂層呼叫 `multiprocessing.freeze_support()`，避免 Windows `spawn` 子程序重複啟動視窗。
- **Numba JIT 與 Matplotlib 快取**：自動將 `NUMBA_CACHE_DIR` 與 `MPLCONFIGDIR` 導向可寫入的 `%LOCALAPPDATA%\EOS_Simulator\`，避免權限不足或唯讀錯誤。
- **關閉程式**：直接關閉黑色主控台視窗（或按 `Ctrl+C`）即可乾淨停止背景 Streamlit 伺服器。
