@echo off
setlocal
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0build_windows.ps1" %*
set EXIT_CODE=%errorlevel%
echo.
if %EXIT_CODE% neq 0 (
    echo Build failed with exit code %EXIT_CODE%.
)
pause
exit /b %EXIT_CODE%
