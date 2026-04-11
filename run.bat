@echo off
setlocal

echo.
echo +----------------------------------------------+
echo |   Email Classifier AI - OpenEnv Launcher    |
echo |   Meta Hackathon Phase 1                    |
echo +----------------------------------------------+
echo.

:: Check Python
python --version >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Python is not installed or not in PATH.
    echo         Please install Python 3.10+ from https://python.org
    pause
    exit /b 1
)

:: Check if packages installed, if not, install them
python -c "import fastapi" >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo [INFO] Installing dependencies...
    pip install -r requirements.txt
    if %ERRORLEVEL% NEQ 0 (
        echo [ERROR] Failed to install dependencies.
        pause
        exit /b 1
    )
    echo [OK] Dependencies installed.
    echo.
)

:: Start the server
echo [INFO] Starting server at http://localhost:8000 ...
echo [INFO] Press Ctrl+C to stop.
echo.
echo  Open your browser at: http://localhost:8000
echo  API Docs available:   http://localhost:8000/docs
echo.

start "" "http://localhost:8000"

python -m uvicorn server.app:app --host 0.0.0.0 --port 8000 --reload

endlocal
