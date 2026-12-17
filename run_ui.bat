@echo off
rem Stickman Video Studio - double-click to start the local UI.
chcp 65001 >nul
cd /d "%~dp0"
title Stickman Video Studio

if not exist ".venv\Scripts\python.exe" (
    echo [setup] Creating Python environment in .venv ...
    py -3 -m venv .venv 2>nul || python -m venv .venv
    if not exist ".venv\Scripts\python.exe" (
        echo Python 3.10+ is required: https://www.python.org/downloads/
        pause
        exit /b 1
    )
    echo [setup] Installing packages ...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt -r requirements-voice.txt
)

where ffmpeg >nul 2>nul
if errorlevel 1 (
    echo.
    echo WARNING: ffmpeg was not found on PATH. Video rendering needs it.
    echo Install it from https://www.gyan.dev/ffmpeg/builds/ and add its bin folder to PATH.
    echo.
)

".venv\Scripts\python.exe" ui\server.py
pause
