param(
    [switch]$OneFile
)

$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

$pythonExe = Get-Command python -ErrorAction SilentlyContinue
if (-not $pythonExe) {
    throw "Python executable not found on PATH. Activate your .venv first (e.g. .\.venv\Scripts\Activate.ps1)."
}

& python -m PyInstaller --version *> $null
if ($LASTEXITCODE -ne 0) {
    Write-Host "PyInstaller is not installed in the current Python environment." -ForegroundColor Red
    Write-Host "Run: pip install pyinstaller" -ForegroundColor Yellow
    exit 1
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
Write-Host "Tip: Place a custom POR.txt next to EOS_Simulator.exe to override the bundled default recipe without rebuilding."
