@echo off
setlocal EnableExtensions
chcp 65001 >nul 2>&1
cd /d "%~dp0"

title Sunone Aimbot - Logitech Driver One-Click Launcher

set "VENV_DIR=.venv"
set "VENV_PYTHON=%VENV_DIR%\Scripts\python.exe"
set "DRY_CHECK=0"
if /i "%~1"=="--check" set "DRY_CHECK=1"

echo ============================================================================
echo  Sunone Aimbot - Logitech G HUB One-Click Launcher
echo ============================================================================

if not exist "%VENV_PYTHON%" (
    echo [INFO] Virtual environment not found, delegating setup to run_ai.bat logic...
    call :find_base_python
    if errorlevel 1 (
        echo [ERROR] No usable Python 3.12+ installation found.
        if "%DRY_CHECK%"=="0" pause
        exit /b 1
    )
    "%BASE_PY%" -m venv "%VENV_DIR%"
    if errorlevel 1 (
        echo [ERROR] Failed to create .venv.
        if "%DRY_CHECK%"=="0" pause
        exit /b 1
    )
)

"%VENV_PYTHON%" -c "import torch, ultralytics, cv2, mss, win32api, screeninfo; assert torch.cuda.is_available()" >nul 2>&1
if errorlevel 1 (
    echo [WARN] Runtime dependencies or CUDA PyTorch missing in .venv, running setup...
    call run_ai.bat --setup-only
    if errorlevel 1 (
        if "%DRY_CHECK%"=="0" pause
        exit /b 1
    )
)

echo [1/3] Switching config.ini to Logitech driver mode (preserving tuning params)...
"%VENV_PYTHON%" -c "import configparser, pathlib; p = pathlib.Path('config.ini'); cp = configparser.ConfigParser(); cp.read(p, encoding='utf-8'); cp.has_section('Mouse') or cp.add_section('Mouse'); cp.has_section('Makcu') or cp.add_section('Makcu'); cp.has_section('Arduino') or cp.add_section('Arduino'); cp.has_section('Capture Methods') or cp.add_section('Capture Methods'); cp.set('Mouse', 'mouse_ghub', 'True'); cp.set('Mouse', 'mouse_rzr', 'False'); cp.set('Makcu', 'makcu_move', 'False'); cp.set('Makcu', 'makcu_shoot', 'False'); cp.set('Arduino', 'arduino_move', 'False'); cp.set('Arduino', 'arduino_shoot', 'False'); caps = [k for k in ('bettercam_capture', 'obs_capture', 'mss_capture') if cp.getboolean('Capture Methods', k, fallback=False)]; len(caps) != 1 and (cp.set('Capture Methods', 'bettercam_capture', 'False'), cp.set('Capture Methods', 'obs_capture', 'False'), cp.set('Capture Methods', 'mss_capture', 'True')); tmp = p.with_suffix('.ini.tmp'); f = tmp.open('w', encoding='utf-8'); cp.write(f); f.close(); tmp.replace(p)"
if errorlevel 1 (
    echo [ERROR] Failed to update config.ini for Logitech mode.
    if "%DRY_CHECK%"=="0" pause
    exit /b 1
)

echo [2/3] Verifying GPU, model, config checks, and Logitech G HUB driver...
"%VENV_PYTHON%" -c "import torch; from logic.config_watcher import cfg; from logic.checks import run_checks; from logic.ghub import gHub; from logic.aim_engine import describe_lock_strength; run_checks(); drv = f'LGHUB virtual HID ({getattr(gHub, \"protocol\", \"v1\")}, gmok=1)' if gHub.gmok else ('SendInput fallback (LGHUB 2022+/2026.x dropped IOCTL)' if getattr(gHub, 'ioctl_dropped', False) else 'SendInput fallback (gmok=0)'); lv, tag, _ = describe_lock_strength(getattr(cfg, 'aim_lock_strength', 0.5)); print(f'[READY] GPU={torch.cuda.get_device_name(0)} | Model={cfg.AI_model_name} | Window={cfg.detection_window_width}x{cfg.detection_window_height} (circle={cfg.circle_capture}) | Input={drv}'); print(f'[READY] DPI={cfg.mouse_dpi} Sens={cfg.mouse_sensitivity} | Profile={cfg.aim_game_profile} | AutoLock={cfg.mouse_auto_aim} (SingleLock={getattr(cfg, \"aim_always_lock_track\", True)}) Lv.{lv} {tag} | Hotkeys: Aim={cfg.hotkey_targeting} Lock={cfg.hotkey_lock_track} Str={cfg.hotkey_lock_strength} Pause={cfg.hotkey_pause} Exit={cfg.hotkey_exit}')"
if errorlevel 1 (
    echo [ERROR] Preflight verification failed! Check config.ini or model files.
    if "%DRY_CHECK%"=="0" pause
    exit /b 1
)

if "%DRY_CHECK%"=="1" (
    echo [INFO] --check passed. Skipping main runtime loop.
    exit /b 0
)

echo [3/3] Starting Sunone Aimbot (Press configured Exit hotkey / default F2 to stop)...
"%VENV_PYTHON%" run.py
set "EXIT_CODE=%errorlevel%"
if not "%EXIT_CODE%"=="0" (
    echo [ERROR] Runtime exited abnormally with code %EXIT_CODE%.
    pause
)
endlocal & exit /b %EXIT_CODE%

:find_base_python
set "BASE_PY="
where py >nul 2>&1
if not errorlevel 1 (
    for /f "delims=" %%I in ('py -3 -c "import sys; print(sys.executable)" 2^>nul') do (
        if exist "%%~I" set "BASE_PY=%%~I"
    )
)
if defined BASE_PY exit /b 0
for /f "delims=" %%I in ('where python 2^>nul') do (
    echo "%%~I" | find /i "WindowsApps" >nul
    if errorlevel 1 (
        if exist "%%~I" (
            set "BASE_PY=%%~I"
            goto :found_py
        )
    )
)
:found_py
if defined BASE_PY exit /b 0
if exist "C:\Users\aurora\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe" (
    set "BASE_PY=C:\Users\aurora\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe"
    exit /b 0
)
exit /b 1
