@echo off
REM ============================================================
REM  One-time setup (Windows): Python venv for the API + npm deps
REM ============================================================
cd /d "%~dp0"
echo [1/3] Creating Python virtual environment (.venv) ...
python -m venv .venv || (echo Python not found on PATH & pause & exit /b 1)
echo [2/3] Installing API requirements ...
call .venv\Scripts\python -m pip install --upgrade pip
call .venv\Scripts\python -m pip install -r dashboard-api\requirements.txt || (pause & exit /b 1)
echo [3/3] Installing dashboard (npm) packages ...
cd dashboard
call npm install || (pause & exit /b 1)
cd ..
echo.
echo Setup complete. Run start.bat to launch the system.
pause
