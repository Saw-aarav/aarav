@echo off
setlocal
cd /d "%~dp0"
title Tweet Sentiment Analyzer

set "PYTHON_EXE=.venv\Scripts\python.exe"
if not exist "%PYTHON_EXE%" (
    where python >nul 2>&1
    if errorlevel 1 (
        echo [ERROR] Python was not found in .venv or PATH.
        echo Please create the virtual environment and install requirements.txt first.
        pause
        exit /b 1
    )
    set "PYTHON_EXE=python"
)

echo Starting Tweet Sentiment Analyzer...
echo Your default web browser will open automatically.
echo Press Ctrl+C or close this window to stop the server.
echo.

"%PYTHON_EXE%" -m streamlit run app.py --server.headless false --server.showEmailPrompt false --browser.gatherUsageStats false

if errorlevel 1 (
    echo.
    echo [ERROR] The app exited with an error.
    pause
    exit /b 1
)
