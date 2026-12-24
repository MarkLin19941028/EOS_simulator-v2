# Technical Spec: Rust (PyO3) Native Physics Engine & De-Numba Migration

- **Status**: `ready-for-agent`
- **Feature Slug**: `rust-native-physics-engine`
- **Date**: 2026-12-25
- **Based on**: Phase 0 PoC (`rust_poc/`) verified results & benchmarks (`eos_film_poc.abi3.so`, 0.58 MB)

---

## 1. 背景、目標與範圍（Scope）

### 問題陳述
現行 `eos_sim` 的 4 個物理模組高度依賴 `numba` + `llvmlite` 進行 JIT 編譯，造成 PyInstaller 打包體積膨脹（`153.25 MB`）、企業 Windows 筆電首次冷啟動與快取權限風險、高解析度（`160×160`–`200×200`）模擬耗時過長，且缺乏編譯期泛型導致核心 CFL 求解器被迫維護 4 份重複 kernel，不利於未來擴展晶圓背面分區加溫與 DIW/IPA 混合（Marangoni 效應）。

### 目標（Goals）
1. **完全移除 `numba` 與 `llvmlite` 依賴**：以單一 Rust（PyO3 + `rust-numpy` + `rayon`）原生擴充模組 `eos_sim._native`（`abi3-py311`，編譯產物目標 `< 3 MB`，Phase 0 PoC 實測 **`0.58 MB`**）取代 4 個物理模組共 13 個 `@njit` 計算核心。
2. **顯著提升運算效率**：
   - 單次 2D 液膜模擬（`N = 80～200`）較現行最佳 Numba 加速 **`1.8×～3.0×`**（PoC 實測 `H-only N=200` 達 **`3.03×`**、`H+C N=160` 達 **`2.15×～2.30×`**）。
   - Batch / AutoTuner v2 透過 Rust 釋放 GIL（`py.allow_threads`）改以 `ThreadPoolExecutor` 搭配單執行緒 Rust 核心，總吞吐量較現行序列 Parallel 加速 **`>= 2.5×`**（PoC 實測 8 任務 `N=160` 達 **`2.59×`**），並消除 Windows `ProcessPoolExecutor` 行程啟動與記憶體複製開銷。
3. **跨平台最高相容性**：純 CPU 雙精度（`f64`）運算，支援 macOS（`aarch64-apple-darwin`）與 Windows（`x86_64-pc-windows-msvc`），嚴格禁止 `-C target-cpu=native`，確保零驅動依賴、零 `Illegal Instruction` 閃退、零 JIT 冷啟動與 `%LOCALAPPDATA%` 寫入權限問題。
4. **大幅縮減 PyInstaller 打包體積**：移除 `numba` + `llvmlite` 立即省下 **`153.25 MB`**（執行期 `site-packages` 約 **20.9%**），並提供可選的 `pydeck` / `pyarrow` 瘦身排查基準。
5. **保持未來多物理擴展友善性**：以 Rust 編譯期泛型（`const TRACK_CHEM: bool`）消除 4 份重複 CFL kernel，將「幾何／外力預計算」與「流體物性場 `mobility`（未來 `T`、`phi_IPA`、`sigma`）」解耦，使後續加入**晶圓背面分區加溫**與**DIW/IPA 混合（Marangoni 梯度）**時可直接擴充。

### 明確不處理（Non-goals）
- 不實作 GPU（CUDA / Metal / `wgpu`）後端（違反企業 Windows 筆電零驅動相容原則，且 `64×64`–`200×200` 網格規模不適合高頻 kernel dispatch）。
- 不實作 RKL2 超時間步進（Phase 0 實測確認現行製程對流項 `wave_max / dx` 佔 **68%–99.9%**，擴散剛性非主瓶頸）。
- 不實作局部時間步進（LTS）（避免在「背面分區加溫」與「DIW/IPA 混合」定案前引入 Flux Register 高維護複雜度）。
- 不變更既有物理方程式，也不實作背面分區加溫或 DIW/IPA 混合模型本身（僅保留結構擴展性）。
- 不重寫 Streamlit / Plotly UI、Matplotlib / OpenCV 報表繪圖邏輯、配方解析或 Optuna 最佳化演算法。

---

## 2. 架構與資料／介面契約（Architecture & Contracts）

### 受影響模組／檔案

| 類型 | 路徑／模組 | 職責 |
| :--- | :--- | :--- |
| **新增** | `rust/eos_sim_native/` | 正式 Rust crate（取代 `rust_poc/`）；包含 `Cargo.toml`、`pyproject.toml`、`src/lib.rs`、`src/topology.rs`、`src/film/`（`flux.rs`、`precompute.rs`、`integrator.rs`、`derived.rs`、`thermal.rs`）、`src/etching.rs`、`src/pre.rs`、`src/charging.rs` |
| **修改** | `eos_sim/physics/film_solver.py` | 移除 `@njit` 與 4 份重複 CFL kernel，改封裝呼叫 `eos_sim._native.FilmKernel`、`compute_derived_fields`、`update_thermal_and_viscosity` |
| **修改** | `eos_sim/physics/etching.py` | 移除 `@njit`，改呼叫 `eos_sim._native.accumulate_etching` |
| **修改** | `eos_sim/physics/pre.py` | 移除 `@njit`，改呼叫 `eos_sim._native.accumulate_cleaning_dose`、`update_defects` |
| **修改** | `eos_sim/physics/charging.py` | 移除 `@njit`，改呼叫 `eos_sim._native.evolve_charging`、`advect_liquid_charge`、`diffuse_surface_charge`、`compute_potential` |
| **修改** | `eos_sim/calibration/engine.py` | 支援以 `ThreadPoolExecutor` + `execution_mode="serial"` 執行多配方 AutoTuner v2 模擬（避免過度訂閱） |
| **修改** | `eos_sim/core/runtime.py`、`main.py` | 移除 `NUMBA_CACHE_DIR` 與 `numba_cache_enabled` 相關設定，保留 `MPLCONFIGDIR`、proxy 設定與 frozen bundle 路徑邏輯 |
| **修改** | `pyproject.toml` | 移除 `numba` 依賴，設定 `maturin` 建置後端或原生擴充安裝方式 |
| **修改** | `eos_simulator.spec` | 移除 `numba` 與 `llvmlite` 的 `collect_all`，改收錄 `eos_sim._native` 原生二進位檔，並視拍板結果排查 `pydeck` / `pyarrow` |
| **修改** | `build_windows.ps1` | 新增 `maturin` release 編譯步驟，整合進現有 Windows 打包流程 |
| **清理** | `rust_poc/` | 正式遷移與驗證完成後移除暫存原型目錄 |

### 資料結構與介面定義

> **單位規範**：所有進出 `eos_sim._native` 的數值與陣列一律嚴格採用 `GLOSSARY.md` 定義的 **SI 單位**（`m`, `s`, `kg`, `Pa·s`, `N/m`, `m³/s`, `rad/s`, `K`, `V`, `S/m`）。所有 2D/1D NumPy 陣列皆要求 **C-contiguous**，浮點型別為 `np.float64`，遮罩為 `np.bool_`，粒子狀態為 `np.int8`。

#### 模組常數
```python
__version__: str      # 與 Cargo.toml 套件版本一致
ABI_VERSION: int      # 整數介面版本號，Python import 時核對防範舊二進位檔殘留
```

#### 核心求解器類別：`FilmKernel`
```python
class FilmKernel:
    def __init__(
        self,
        x_m: NDArray[np.float64],          # (N, N) Wafer Frame X 座標 [m]
        y_m: NDArray[np.float64],          # (N, N) Wafer Frame Y 座標 [m]
        wafer_mask: NDArray[np.bool_],     # (N, N) 晶圓有效區域遮罩
        dx_m: float,                       # 格點間距 [m]
        num_threads: int | None = None,    # Rayon 預設執行緒上限（None 時採效能核友善預設 4–6）
    ) -> None: ...

    def advance_cfl(
        self,
        h: NDArray[np.float64],            # (N, N) in/out 液膜厚度 [m]
        c: NDArray[np.float64],            # (N, N) in/out 化學活性/新鮮度 [>= 0]
        mobility: NDArray[np.float64],     # (N, N) 流動性 rho/(3*mu(T)) [m·s/kg]
        dt_total_s: float,                 # 巨步總推進時間 [s]
        cfl_max: float,                    # CFL 安全係數（預設 0.25）
        omega_rad_s: float,                # 晶圓角速度 [rad/s]
        g_eff_m_s2: float,                 # 等效整平重力（含毛細擴散項）[m/s²]
        leveling_coeff: float,             # 整平係數
        eff_evap_m_s: float,               # 有效蒸發速率 [m/s]
        tau_chem_s: float,                 # 化學老化時間常數 [s]
        active_flow_m3_s: float,           # 主噴嘴流量 [m³/s]
        nozzle_x_m: float,                 # 主噴嘴 Wafer Frame X [m]
        nozzle_y_m: float,                 # 主噴嘴 Wafer Frame Y [m]
        sigma_m: float,                    # 噴嘴高斯衝擊半徑 [m]
        jet_accel_scale: float,            # 主噴嘴壁面射流加速度係數 [1/s²]
        inlet_activity: float = 1.0,       # 入口液體化學活性
        active_side_flow_m3_s: float = 0.0,# 副噴嘴流量 [m³/s]
        side_nozzle_x_m: float = 0.0,      # 副噴嘴 Wafer Frame X [m]
        side_nozzle_y_m: float = 0.0,      # 副噴嘴 Wafer Frame Y [m]
        side_jet_accel_scale: float = 0.0, # 副噴嘴壁面射流加速度係數 [1/s²]
        track_chemistry: bool = True,      # 對應 Rust const TRACK_CHEM: bool
        execution_mode: str = "parallel_soa",  # "parallel_soa" | "serial"
    ) -> tuple[float, float, float, int]:
        """回傳 (injected_m3, spun_off_m3, evap_m3, substeps_taken)。"""
```

#### 其餘無狀態原生函式（內部均以 `py.allow_threads` 釋放 GIL）
```python
def compute_derived_fields(
    h, mobility, x_m, y_m, wafer_mask, dx_m, omega_rad_s, rho_kg_m3,
    g_eff_m_s2, leveling_coeff, jet_accel_scale, nozzle_x_m, nozzle_y_m,
    weights, side_jet_accel_scale, side_nozzle_x_m, side_nozzle_y_m,
    side_weights, ux_out, uy_out, tau_w_out,
) -> None: ...

def update_thermal_and_viscosity(
    h, t_film_k, mobility, x_m, y_m, wafer_mask, wafer_radius_m, dt_s,
    rho, mu_base, b_mu, auto_temp_scaling, t_f, t_amb, cp, v_air, omega,
    active_flow, nozzle_x_m, nozzle_y_m, initialized,
    active_side_flow=0.0, side_nozzle_x_m=0.0, side_nozzle_y_m=0.0,
) -> None: ...

def accumulate_etching(...) -> float: ...          # 回傳晶圓平均蝕刻量
def accumulate_cleaning_dose(...) -> None: ...
def update_defects(...) -> int: ...               # 回傳剩餘有效粒子數
def evolve_charging(...) -> None: ...
def advect_liquid_charge(...) -> None: ...
def diffuse_surface_charge(...) -> None: ...
def compute_potential(...) -> None: ...
```

#### Rust 內部可擴展結構（承襲自 Phase 0 PoC）
- `GridTopology`：預計算每列晶圓有效範圍 `row_spans`、5×5 鄰域全數位於晶圓內的無分支區 `core_spans`（`N=200` 佔 **95.0%**），以及 2 格邊緣環帶 `rim_cells`。
- `MacroFaceCoeffs`：將 `precompute_forcing`（轉速／雙噴嘴外力 `a_e, a_n, a_ne, a_nw`）與 `precompute_mobility_and_cfl`（流動性 `mob_*`、`wave_coeff`、`diff_coeff`）解耦，利於未來多速率更新 `T(x, y)` 與 `phi_IPA(x, y)`。
- `ScratchBuffers`：SoA 連續面通量陣列（`fe, fn_, fne, fnw` 與 `fce, fcn, fcne, fcnw`）＋ 雙緩衝 `h_cur / h_nxt`、`c_cur / c_nxt` Pointer Swap。

### 核心流程示意

```mermaid
flowchart TD
    A["Python Orchestrator<br/>(Runner / Batch / AutoTuner v2)"] -->|"Single Sim (parallel_soa)"| B["FilmKernel.advance_cfl<br/>(py.allow_threads 釋放 GIL)"]
    A -->|"Batch ThreadPool (serial)"| B
    B --> C["MacroStep Precompute<br/>1. Gaussian Weights<br/>2. Forcing a_face<br/>3. Mobility & wave/diff coeffs"]
    C --> D{"execution_mode"}
    D -->|"parallel_soa"| E["Rayon 2-Pass SoA<br/>Pass 1: Branchless SIMD Face Flux<br/>Pass 2: Gather + Evap/Aging + Wave/Diff<br/>Pointer Swap"]
    D -->|"serial"| F["In-Place Face Scatter<br/>Core (no branch) + Rim (2-cell fallback)<br/>Fused Update + Pointer Swap"]
    E --> G["Etching / PRE / Charging<br/>(eos_sim._native 無狀態核心)"]
    F --> G
    G --> H["回傳 SI 陣列與守恆統計<br/>(injected, spun_off, evap, substeps)"]
```

---

## 3. 關鍵邊界條件與錯誤處理策略（Edge Cases & Error Handling）

| # | 邊界／異常情境 | 預期行為 |
| :---: | :--- | :--- |
| 1 | **非連續記憶體、錯誤形狀或型別陣列**（如 non-contiguous slice、`float32`、`h.shape != wafer_mask.shape`） | Rust PyO3 邊界驗證 `as_slice()` 與 `shape()` 失敗時立即拋出 `ValueError`（禁止靜默複製或 panic）；Python 端各模組初始化時保證以 `np.ascontiguousarray(..., dtype=np.float64)` 配置。 |
| 2 | **原生模組遺失或 ABI 版本不符** | `eos_sim` 匯入 `eos_sim._native` 失敗或 `ABI_VERSION` 不一致時，立即拋出明確 `RuntimeError`（含該平台 `maturin` 重編提示），不靜默退回慢速純 Python。 |
| 3 | **乾片啟動、零流量或極小步長**（`h == 0`、`active_flow == 0`、`dt_total_s <= 1e-12`） | `dt_total_s <= 1e-12` 直接回傳 `(0.0, 0.0, 0.0, 0)`；乾片注液期間 `dt_sub` 上限鎖定為 `INITIAL_WETTING_MAX_DT_S = 0.01 s`，CFL 步長下限為 `MIN_CFL_DT_S = 1e-9 s`。 |
| 4 | **數值負值與 `NaN`/`Inf` 防護** | `h_post` 與 `c_aged` 下限截斷為 `0.0`；`van_leer_branchless` 在 `a * b <= 0.0` 時分母固定設為 `1.0`，數學上保證絕不出現 `0.0 / 0.0 = NaN`；若噴嘴落在晶圓外導致 `total_w <= 1e-30`，將注液量全數計入 `spun_off_total` 維持質量守恆。 |
| 5 | **晶圓邊緣 2 格環帶（Rim Band）** | 凡 `5×5` 鄰域未完整落入 `wafer_mask` 之格點一律歸入 `rim_cells`，執行完整邊界 MUSCL 退化與 8 向 `rim_outflow_rate`，確保 Edge Exclusion（`r > 140 mm`）區與甩出量精準守恆。 |
| 6 | **Pointer Swap 奇數子步與雙緩衝同步** | Rust 內部每子步交換 `h_cur` / `h_nxt`（及 `c_cur` / `c_nxt`），巨步結束一律由 `self.bufs.h_cur`（永遠為最新緩衝區）寫回 Python NumPy 陣列，杜絕奇數子步資料錯位。 |
| 7 | **跨機 CPU 指令集相容性（SIMD Portability）** | 嚴格禁止在 `Cargo.toml`、`build_windows.ps1` 或 CI 加入 `-C target-cpu=native`，避免打包至較舊的企業 Windows 筆電發生 `Illegal Instruction` 閃退。 |
| 8 | **多執行緒過度訂閱與非法 `EOS_SIM_THREADS`** | 外層 Batch / AutoTuner 使用 `ThreadPoolExecutor` 時，強制 worker 內 `FilmKernel` 採 `execution_mode="serial"`；單次模擬預設執行緒數限制在效能核友善區間（`4–6` 核，避免 P-core/E-core barrier 拖慢）。若環境變數 `EOS_SIM_THREADS` 設為非正整數或非數字，記錄 `warning` log 並退回預設值。 |

---

## 4. 驗收標準與驗證策略（Acceptance Criteria & Testing Strategy）

### 高階驗收標準
1. **零 Numba 殘留**：`pyproject.toml`、`eos_simulator.spec`、`eos_sim/`、`main.py` 完全移除 `numba` 與 `llvmlite` 依賴、匯入及 `NUMBA_CACHE_DIR` 設定。
2. **既有測試全數通過**：`pytest tests/` 全綠（涵蓋 `test_film_solver.py`、`test_etching.py`、`test_pre.py`、`test_charging.py`、`test_runner.py`、`test_calibration.py`）。
3. **物理精度與守恆**：所有驗收工況質量守恆相對誤差 `< 1e-6`；與遷移前 Numba 基準場（含 `r > 140 mm` 邊緣環帶與雙噴嘴工況）之 `h`、`c` 相對 RMSE `< 1e-5`（預期達 `~1e-15` 等級）。
4. **效能達標**：於 macOS Apple Silicon 實測對齊 `docs/resolution-and-parallel-benchmark.md` 基準：
   - 單次模擬（`N = 80～200`）較舊最佳 Numba 加速 **`>= 1.8×`**（`H-only N=200` 達 **`>= 2.5×`**）。
   - 8 任務 Batch（`N=160`、`ThreadPoolExecutor` + `serial`）較舊序列 Parallel 加速 **`>= 2.5×`**。
5. **打包與跨平台驗收**：macOS 與 Windows 皆可成功編譯並以 PyInstaller 產出可執行檔，移除 `numba` + `llvmlite` 後打包體積較舊版減少 **`>= 140 MB`**；於無 Rust／無 Python 的乾淨環境啟動 Streamlit UI、執行 `POR.json` 完整模擬並匯出報表／影片正常，零 JIT 冷啟動延遲。

### 測試層級建議（Testing Seams）
- **Rust 單元測試（`cargo test`，建議搭配 `/tdd`）**：
  - `GridTopology`：凸／凹 mask、確認 `core_spans` 與 `rim_cells` 互斥且聯集等於 `wafer_mask`。
  - `van_leer_branchless`：同號、異號、零梯度、極端 `0/0` 無 `NaN`。
  - `dual_injection_factors`、`rim_outflow_rate`、奇數子步 `h_cur` 正確寫回、非合法形狀回傳錯誤。
- **Python 物理契約測試（以既有公開模組介面為最高測試縫隙）**：
  - 直接透過 `ContinuumFilmSolver`、`EtchingModule`、`PREModule`、`ChargingModule` 驗證物理不變量、解析解（Emslie–Bonner–Peck）、質量守恆、化學老化時間步不變性、以及與遷移前 Numba 黃金快照的一致性。
- **整合與效能回歸測試**：
  - 端對端 `run_simulation(POR.json)`、`LiquidTrajectoryCache`、AutoTuner v2 多執行緒收斂測試，以及對齊 `docs/resolution-and-parallel-benchmark.md` 的基準腳本。
- **手動／打包驗證**：
  - Windows 實體機或 CI `windows-latest` 執行 `build_windows.ps1`，驗證乾淨環境啟動、模擬、匯出影片與正常關閉。

---

## 5. 待確認假設與技術取捨（Assumptions & Open Questions）

### 關鍵假設
1. macOS 開發機與 Windows 打包環境（本機或 GitHub Actions）皆可安裝 Rust（`rustup`）與對應 C/C++ linker（macOS CommandLineTools `MacOSX26.5.sdk`；Windows MSVC Build Tools）。
2. 現有 UI 與報表並未強制依賴 `pydeck`；`pyarrow` 是否為 `streamlit` 執行期強制依賴將於打包測試階段確認。
3. 現行物理模型以對流為主（68%–99.9%），本階段維持顯式全球 CFL 積分器即可達成效能目標。

### 替代方案／取捨
- **Rust（PyO3）+ SoA SIMD** vs. *維持 Numba 僅重構*：維持 Numba 無法消除 `153 MB` 體積、JIT 冷啟動與 Windows 快取權限問題，且受限於缺乏編譯期泛型而必須重複維護 4 份 kernel。
- **純顯式 SoA** vs. *GPU / RKL2 / LTS*：GPU 破壞企業 Windows 零驅動相容且 `f64` 表現不佳；RKL2 實測對流主導工況幾乎無加速空間；LTS 會顯著提高未來「晶圓背面分區加溫」與「DIW/IPA 混合」的開發維護成本。
- **Rust** vs. *C++ / Cython*：Rust 的 `rayon` 提供編譯期零資料競爭保證，`cargo` + `maturin` 在 macOS/Windows 的建置體驗與 ABI 一致性（`abi3-py311`）優於 CMake/MSVC。

### 已拍板決策（Resolved Decisions）
1. **Windows 編譯建置策略**：採「`build_windows.ps1` 本機編譯 + GitHub Actions（`windows-latest` / `macos-latest`）雙軌並行」。
2. **Batch / AutoTuner 平行化範圍**：僅將「純物理模擬階段（AutoTuner v2 與 Batch 的 `run_simulation`）」切為 `ThreadPoolExecutor` + Rust `serial`；Matplotlib 繪圖與影片輸出保留於主執行緒循序處理，確保報表執行緒安全。
3. **額外打包瘦身範圍**：Phase 1 必移除 `numba` + `llvmlite`（`153.25 MB`）並順手於 `eos_simulator.spec` 排除 `pydeck`（`22.72 MB`）；`pyarrow`（`128.54 MB`）列為獨立驗證項（實測若 Streamlit 強制依賴則不硬拆）。

### 待釐清問題（Open Questions）
無（所有阻斷性問題已拍板，可進入 `/to-tickets` 拆解）。
