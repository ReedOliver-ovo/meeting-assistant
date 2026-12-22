@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
"%~dp0.venv\Scripts\python.exe" -m meeting_assistant.cli tray %*
endlocal
