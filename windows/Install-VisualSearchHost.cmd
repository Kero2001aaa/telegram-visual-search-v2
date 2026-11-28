@echo off
setlocal EnableExtensions

set "ROOT=G:\Visual Search"
set "SCRIPT=%ROOT%\Start-VisualSearchHost.ps1"
set "SCRIPT_URL=https://raw.githubusercontent.com/Kero2001aaa/telegram-visual-search-v2/feature/moda-onnx-encoder/windows/Start-VisualSearchHost.ps1"

if not exist "G:\" (
    echo ERROR: Drive G: is not available.
    pause
    exit /b 1
)

if not exist "%ROOT%" mkdir "%ROOT%"
if errorlevel 1 (
    echo ERROR: Could not create "%ROOT%".
    pause
    exit /b 1
)

echo Downloading the Windows host launcher into "%ROOT%"...
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Stop'; $ProgressPreference='SilentlyContinue'; Invoke-WebRequest -Uri '%SCRIPT_URL%' -OutFile '%SCRIPT%'"
if errorlevel 1 (
    echo ERROR: Could not download the launcher.
    pause
    exit /b 1
)

echo Starting Telegram Visual Search laptop host...
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%SCRIPT%" -RootPath "%ROOT%"
if errorlevel 1 (
    echo ERROR: The host launcher failed.
    pause
    exit /b 1
)

endlocal
