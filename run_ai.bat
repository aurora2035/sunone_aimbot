@echo off
setlocal EnableExtensions
cd /d "%~dp0"

set "VENV_DIR=.venv"
set "VENV_PYTHON=%VENV_DIR%\Scripts\python.exe"
set "PY_DEPS_STAMP=%VENV_DIR%\.ai_python_deps.stamp"

if not exist "%VENV_PYTHON%" (
    call :find_base_python
    if errorlevel 1 (
        echo [ERROR] No valid Python 3.12+ interpreter found. Install Python 3.12 and retry.
        pause
        exit /b 1
    )
    echo [INFO] Creating virtual environment using %BASE_PY% ...
    "%BASE_PY%" -m venv "%VENV_DIR%"
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
)

call :check_runtime_ready
if errorlevel 1 goto install_python_deps
echo [INFO] Python CUDA runtime is ready.
goto run_main

:install_python_deps
echo [INFO] Installing/updating CUDA PyTorch and runtime dependencies...
if not exist ".pip-tmp" mkdir ".pip-tmp"
set "TEMP=%~dp0.pip-tmp"
set "TMP=%~dp0.pip-tmp"

"%VENV_PYTHON%" -m pip install --no-cache-dir --upgrade pip
if errorlevel 1 (
    echo [ERROR] Failed to upgrade pip.
    pause
    exit /b 1
)

call :install_torch_cuda
if errorlevel 1 (
    echo [ERROR] Failed to install PyTorch CUDA dependencies.
    pause
    exit /b 1
)

"%VENV_PYTHON%" -m pip install --no-cache-dir numpy opencv-python ultralytics mss pywin32 screeninfo bettercam pyserial pynput keyboard psutil requests supervision onnxruntime-gpu fastapi "uvicorn[standard]" python-multipart
if errorlevel 1 (
    echo [WARN] Default PyPI failed; retrying via Tsinghua PyPI mirror...
    "%VENV_PYTHON%" -m pip install --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple/ numpy opencv-python ultralytics mss pywin32 screeninfo bettercam pyserial pynput keyboard psutil requests supervision onnxruntime-gpu fastapi "uvicorn[standard]" python-multipart
    if errorlevel 1 (
        echo [ERROR] Failed to install runtime packages.
        pause
        exit /b 1
    )
)

if exist ".pip-tmp" rmdir /s /q ".pip-tmp" >nul 2>&1
powershell -NoProfile -ExecutionPolicy Bypass -Command "$hash = (Get-FileHash -Algorithm SHA256 -LiteralPath 'requirements.txt').Hash; Set-Content -LiteralPath '%PY_DEPS_STAMP%' -Value $hash -NoNewline -Encoding ascii -Force" >nul 2>&1

:run_main
if /i "%~1"=="--setup-only" (
    endlocal & exit /b 0
)
"%VENV_PYTHON%" run.py
set "AI_EXIT_CODE=%errorlevel%"
if not "%AI_EXIT_CODE%"=="0" (
    echo [ERROR] run.py exited with code %AI_EXIT_CODE%.
    pause
)
endlocal & exit /b %AI_EXIT_CODE%

:check_runtime_ready
"%VENV_PYTHON%" -c "import torch, ultralytics, cv2, mss, win32api, screeninfo, serial; assert torch.cuda.is_available(), 'CUDA unavailable'" >nul 2>&1
exit /b %errorlevel%

:install_torch_cuda
"%VENV_PYTHON%" -c "import torch; assert torch.cuda.is_available()" >nul 2>&1
if not errorlevel 1 exit /b 0
"%VENV_PYTHON%" -m pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cu128
if not errorlevel 1 exit /b 0
echo [WARN] Official PyTorch index unreachable; retrying via NJU cu128 mirror...
"%VENV_PYTHON%" -m pip install --no-cache-dir torch==2.9.1+cu128 torchvision --index-url https://mirrors.nju.edu.cn/pytorch/whl/cu128/
exit /b %errorlevel%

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
