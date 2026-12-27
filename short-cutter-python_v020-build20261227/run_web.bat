@echo off
rem Shorts Cutter: fallback browser mode (serves the UI at http://127.0.0.1:8000 and opens it).
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" goto novenv
".venv\Scripts\python.exe" -m app.cli serve --open
pause
exit /b 0

:novenv
echo [ERROR] Python environment .venv not found.
echo Run setup.bat first: it creates .venv and installs the required packages.
pause
exit /b 1
