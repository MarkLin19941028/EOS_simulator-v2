param(
    [switch]$OneFile
)

$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

$pythonExe = Get-Command python -ErrorAction SilentlyContinue
if (-not $pythonExe) {
    throw "Python executable not found on PATH. Activate your .venv first (e.g. .\.venv\Scripts\Activate.ps1)."
}

$cargoExe = Get-Command cargo -ErrorAction SilentlyContinue
if (-not $cargoExe) {
    Write-Host "Rust toolchain (cargo) is not installed or not on PATH." -ForegroundColor Red
    Write-Host "Install Rust via rustup: https://rustup.rs/ (or run: winget install Rustlang.Rustup)" -ForegroundColor Yellow
    exit 1
}

function Test-PythonModule {
    param([scriptblock]$CheckCommand)
    $prevPref = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & $CheckCommand *> $null
        return ($LASTEXITCODE -eq 0)
    } finally {
        $ErrorActionPreference = $prevPref
    }
}

if (-not (Test-PythonModule { python -m maturin --version })) {
    Write-Host "maturin is not installed in the current Python environment." -ForegroundColor Red
    Write-Host 'Run: pip install "maturin>=1.7,<2.0"' -ForegroundColor Yellow
    exit 1
}

if (-not (Test-PythonModule { python -m PyInstaller --version })) {
    Write-Host "PyInstaller is not installed in the current Python environment." -ForegroundColor Red
    Write-Host "Run: pip install pyinstaller" -ForegroundColor Yellow
    exit 1
}

Write-Host "Building native Rust extension (eos_sim._native) in release mode..." -ForegroundColor Cyan
& python -m maturin develop --release --manifest-path rust/eos_sim_native/Cargo.toml
if ($LASTEXITCODE -ne 0) {
    Write-Host "Failed to build eos_sim._native with maturin." -ForegroundColor Red
    exit $LASTEXITCODE
}

if ($OneFile) {
    $env:EOS_BUILD_MODE = "onefile"
    Write-Host "Building EOS Simulator v2 in ONEFILE (--onefile) mode..." -ForegroundColor Cyan
} else {
    $env:EOS_BUILD_MODE = "onedir"
    Write-Host "Building EOS Simulator v2 in ONEDIR (--onedir) mode..." -ForegroundColor Cyan
}

& python -m PyInstaller --clean --noconfirm eos_simulator.spec
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

Write-Host ""
Write-Host "Build completed successfully!" -ForegroundColor Green
if ($OneFile) {
    Write-Host "Output executable: $PSScriptRoot\dist\EOS_Simulator.exe"
} else {
    Write-Host "Output folder    : $PSScriptRoot\dist\EOS_Simulator\"
    Write-Host "Output executable: $PSScriptRoot\dist\EOS_Simulator\EOS_Simulator.exe"
}
Write-Host "Tip: Place a custom POR.json (or POR.txt) next to EOS_Simulator.exe to override the bundled default recipe without rebuilding."
