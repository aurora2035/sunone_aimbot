@echo off
setlocal EnableExtensions
chcp 65001 >nul 2>&1
cd /d "%~dp0"

title Sunone Aimbot - MAKCU Hardware One-Click Launcher

set "VENV_DIR=.venv"
set "VENV_PYTHON=%VENV_DIR%\Scripts\python.exe"
set "DRY_CHECK=0"
set "TEST_MOVE=0"
set "NO_ELEVATE=0"
set "ELEVATED=0"
for %%A in (%*) do (
    if /i "%%~A"=="--check" set "DRY_CHECK=1"
    if /i "%%~A"=="--test-move" set "TEST_MOVE=1"
    if /i "%%~A"=="--no-elevate" set "NO_ELEVATE=1"
    if /i "%%~A"=="--elevated" set "ELEVATED=1"
)
set "PYTHONIOENCODING=utf-8"

echo ============================================================================
echo  Sunone Aimbot - MAKCU Dual-MCU Hardware One-Click Launcher
echo ============================================================================

if not exist "%VENV_PYTHON%" (
    echo [INFO] Virtual environment not found, delegating setup to run_ai.bat logic...
    call run_ai.bat --setup-only
    if errorlevel 1 (
        if "%DRY_CHECK%"=="0" pause
        exit /b 1
    )
)

"%VENV_PYTHON%" -c "import torch, ultralytics, cv2, mss, win32api, screeninfo, serial; assert torch.cuda.is_available()" >nul 2>&1
if errorlevel 1 (
    echo [WARN] Runtime dependencies or pyserial missing in .venv, running setup...
    call run_ai.bat --setup-only
    if errorlevel 1 (
        if "%DRY_CHECK%"=="0" pause
        exit /b 1
    )
)

if "%TEST_MOVE%"=="1" (
    echo [INFO] Running MAKCU serial probe and 10px square hardware test...
    "%VENV_PYTHON%" -m logic.makcu --test-move
    set "EXIT_CODE=%errorlevel%"
    pause
    endlocal & exit /b %EXIT_CODE%
)

echo [1/3] Verifying GPU, model, config checks, and MAKCU CH343 serial connection...
"%VENV_PYTHON%" -c "import ctypes, sys, torch; from logic.config_watcher import cfg; from logic.checks import run_checks; from logic.makcu import list_candidate_ports, MakcuMouse, makcu_config_from_cfg; from logic.aim_engine import describe_lock_strength; dry = ('--check' in [a.lower() for a in sys.argv[1:]]); is_admin = bool(ctypes.windll.shell32.IsUserAnAdmin()); run_checks(); ports = list_candidate_ports(); lv, tag, _ = describe_lock_strength(getattr(cfg, 'aim_lock_strength', 0.5)); print(f'[READY] GPU={torch.cuda.get_device_name(0)} | Model={cfg.AI_model_name} | Window={cfg.detection_window_width}x{cfg.detection_window_height} (circle={cfg.circle_capture}) | OW2Sens={getattr(cfg, \"aim_ow2_sensitivity\", 0.0)} DPI={cfg.mouse_dpi}'); print(f'[READY] Admin={is_admin} Port={cfg.makcu_port} Baud={cfg.makcu_baudrate} | AutoLock={cfg.mouse_auto_aim} SwitchKey={getattr(cfg, \"hotkey_switch_target\", \"None\")} LockKey={cfg.hotkey_lock_track} AimKey={cfg.hotkey_targeting} Str=Lv.{lv} {tag} | Pause={cfg.hotkey_pause} Exit={cfg.hotkey_exit}'); dev = MakcuMouse(makcu_config_from_cfg(cfg), auto_connect=True); ok = dev.is_connected; ver = (dev.firmware_version or 'km.MAKCU') if ok else 'DISCONNECTED'; port = dev.connected_port if ok else 'NONE'; baud = dev.active_baudrate if ok else 0; ok and dev.close(); print(f'[MAKCU] connected={ok} port={port} baud={baud} ver={ver} candidate_ports={[i.device for _, i in ports]}'); (not ok and not dry) and print('\n[WARN] No MAKCU (CH343 USB2 serial port) detected. Verify wiring:\n  1. PC USB <-> MAKCU [USB 1] (HID mouse output)\n  2. PC USB <-> MAKCU [USB 2] (CH343 serial port)\n  3. G502 receiver -> MAKCU [USB 3] (host peripheral input)\n  4. Check Device Manager -> Ports for CH343 (VID_1A86&PID_55D3), use COM1-COM9.\n  5. Hardware square test: run_makcu.bat --check / --test-move\n'); sys.exit(0 if (ok or dry) else 2)" %*
if errorlevel 2 (
    pause
    exit /b 2
) else if errorlevel 1 (
    echo [ERROR] Preflight verification failed!
    if "%DRY_CHECK%"=="0" pause
    exit /b 1
)

if "%DRY_CHECK%"=="1" (
    echo [INFO] --check passed. Keeping config.ini untouched.
    exit /b 0
)

if "%NO_ELEVATE%"=="1" goto :AFTER_ELEVATE
if "%ELEVATED%"=="1" goto :AFTER_ELEVATE
net session >nul 2>&1
if not errorlevel 1 goto :AFTER_ELEVATE
echo [INFO] Requesting Administrator privileges so hotkeys work inside elevated games (Overwatch/NEAC^)...
powershell -NoProfile -ExecutionPolicy Bypass -Command "try { Start-Process -FilePath '%~f0' -ArgumentList '--elevated' -WorkingDirectory '%~dp0' -Verb RunAs; exit 0 } catch { exit 1 }" >nul 2>&1
if not errorlevel 1 exit /b 0
echo [WARN] Elevation declined or unavailable; continuing in standard mode (MAKCU serial button fallback active^)...
:AFTER_ELEVATE

echo [2/3] Switching config.ini to MAKCU hardware HID mode (preserving tuning ^& hotkeys^)...
"%VENV_PYTHON%" -c "import configparser, pathlib; p = pathlib.Path('config.ini'); cp = configparser.ConfigParser(); cp.read(p, encoding='utf-8'); cp.has_section('Mouse') or cp.add_section('Mouse'); cp.has_section('Makcu') or cp.add_section('Makcu'); cp.has_section('Arduino') or cp.add_section('Arduino'); cp.has_section('Capture Methods') or cp.add_section('Capture Methods'); cp.set('Mouse', 'mouse_ghub', 'False'); cp.set('Mouse', 'mouse_rzr', 'False'); cp.set('Makcu', 'makcu_move', 'True'); cp.set('Makcu', 'makcu_shoot', 'True'); cp.set('Arduino', 'arduino_move', 'False'); cp.set('Arduino', 'arduino_shoot', 'False'); caps = [k for k in ('bettercam_capture', 'obs_capture', 'mss_capture') if cp.getboolean('Capture Methods', k, fallback=False)]; len(caps) != 1 and (cp.set('Capture Methods', 'bettercam_capture', 'False'), cp.set('Capture Methods', 'obs_capture', 'False'), cp.set('Capture Methods', 'mss_capture', 'True')); tmp = p.with_suffix('.ini.tmp'); f = tmp.open('w', encoding='utf-8'); cp.write(f); f.close(); tmp.replace(p)"
if errorlevel 1 (
    echo [ERROR] Failed to update config.ini for MAKCU mode.
    pause
    exit /b 1
)

echo [3/3] Starting Sunone Aimbot in MAKCU hardware mode (Press configured Exit hotkey / default F2 to stop)...
"%VENV_PYTHON%" run.py
set "EXIT_CODE=%errorlevel%"
if not "%EXIT_CODE%"=="0" (
    echo [ERROR] Runtime exited abnormally with code %EXIT_CODE%.
    pause
)
endlocal & exit /b %EXIT_CODE%
