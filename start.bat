@echo off
REM ============================================================
REM  Launch the API (port 8000) and the dashboard (port 5173)
REM ============================================================
cd /d "%~dp0"
set PY=python
if exist ".venv\Scripts\python.exe" set PY=%~dp0.venv\Scripts\python.exe
start "AntraLens API  :8000" cmd /k "cd /d "%~dp0dashboard-api" && "%PY%" -m uvicorn main:app --port 8000"
start "AntraLens UI  :5173" cmd /k "cd /d "%~dp0dashboard" && npm run dev"
echo Waiting for the servers to start ...
timeout /t 8 /nobreak >nul
start "" http://localhost:5173
