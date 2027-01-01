@echo off
rem Shorts Cutter: native desktop window (pywebview + Edge WebView2), no console.
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" goto novenv
start "" ".venv\Scripts\pythonw.exe" -m app.cli desktop
exit /b 0

:novenv
echo [ERROR] Python environment .venv not found.
echo Run setup.bat first: it creates .venv and installs the required packages.
pause
exit /b 1
