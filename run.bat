@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [LocalMesh] First run detected - creating virtual environment...
    where py >nul 2>nul
    if %ERRORLEVEL% EQU 0 (
        py -3.12 -m venv .venv 2>nul || py -3 -m venv .venv
    ) else (
        python -m venv .venv
    )
    if %ERRORLEVEL% NEQ 0 (
        echo [ERROR] Could not create virtual environment. Install Python 3.11+ and retry.
        pause
        exit /b 1
    )
    echo [LocalMesh] Installing lightweight dependencies...
    ".venv\Scripts\pip.exe" install --upgrade pip
    ".venv\Scripts\pip.exe" install -r requirements.txt
    if %ERRORLEVEL% NEQ 0 (
        echo [ERROR] Dependency installation failed.
        pause
        exit /b 1
    )
)

echo [LocalMesh] Starting local desktop assistant...
".venv\Scripts\python.exe" -m backend.main %*
endlocal
