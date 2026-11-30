@echo off
title LexPredict AI - Supreme Court Decision Forecasting System
echo ====================================================================
echo        Starting LexPredict AI LegalTech Web Application...
echo ====================================================================
echo.

cd /d "%~dp0"

set "PYTHON_EXE=python"
if exist "C:\Users\Vivek\AppData\Local\Programs\Python\Python310\python.exe" (
    set "PYTHON_EXE=C:\Users\Vivek\AppData\Local\Programs\Python\Python310\python.exe"
)

echo Using Python Environment: %PYTHON_EXE%
echo.
echo [1/2] Opening application in your web browser at http://127.0.0.1:8000 ...
start http://127.0.0.1:8000
echo.
echo [2/2] Starting FastAPI Backend & Model Engine on http://127.0.0.1:8000 ...
echo --------------------------------------------------------------------
echo NOTE: Keep this terminal window open while using the application!
echo To stop the server, press Ctrl+C in this window.
echo --------------------------------------------------------------------
echo.

"%PYTHON_EXE%" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
pause
