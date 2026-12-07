# 01: Recipe, Machine Kinematics, and Legacy POR Import

**What to build:** 建立無頭核心（Headless Core）的單一設定結構（`SimConfig`）與領域資料模型（`WaferGeometry`、`MachineConfig`、`DispenseArm`、`FluidProperties`、`Step`、`Process`、`Recipe`），支援 UI 工程單位與求解器 SI 單位之間的顯式換算、EOS（250 mm/s）與 DNS（366 mm/s）機台預設及自訂設定、全三支手臂（含 Arm 3、`start_from_center` 與乾旋步驟）的精確子步弧線運動學插值，以及向後相容匯入既有 v1 `.txt` / `.csv` 配方（包含 POR 配方）。

**Blocked by:** None (can start immediately)

**Status:** done

- [x] 單一 `SimConfig` Schema 與單位換算邊界涵蓋所有模擬與物理參數，無雙重預設值衝突
- [x] 支援匯入既有 v1 `.txt` / `.csv` 配方（包含現有 POR 配方）並無損轉換為每個 `Process` 可獨立設定 `FluidProperties` 的 v2 `Recipe`
- [x] 機台速度上限切換（EOS 250 mm/s vs. DNS 366 mm/s）與三支 `DispenseArm` 的子步噴嘴弧線位置、速度及 `start_from_center` 行為正確無誤
- [x] 核心模組完全無任何 GUI 框架匯入，並透過 `pytest`（建議以 `/tdd` 先行撰寫幾何、速度與配方相容性測試）全數通過
