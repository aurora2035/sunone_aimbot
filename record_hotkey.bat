@echo off
setlocal EnableExtensions
chcp 65001 >nul 2>&1
cd /d "%~dp0"

title Sunone Aimbot - Hotkey / Mouse Side Button Recorder

set "VENV_PYTHON=.venv\Scripts\python.exe"
if not exist "%VENV_PYTHON%" (
    echo [ERROR] .venv not found. Please run run_logitech.bat or run_makcu.bat first.
    pause
    exit /b 1
)

set "PYTHONIOENCODING=utf-8"
"%VENV_PYTHON%" -m logic.hotkey_recorder %*
set "EXIT_CODE=%errorlevel%"
echo.
pause
endlocal & exit /b %EXIT_CODE%
