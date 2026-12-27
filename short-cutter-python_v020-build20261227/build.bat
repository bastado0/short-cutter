@echo off
rem Portable-сборка Shorts Cutter (PyInstaller onedir) -> dist\ShortsCutter\ShortsCutter.exe
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo [ERROR] .venv not found. Run setup.bat first.
  exit /b 1
)
".venv\Scripts\python.exe" -m PyInstaller --noconfirm --clean --distpath dist --workpath build ShortsCutter.spec
if errorlevel 1 (
  echo [ERROR] Build failed.
  exit /b 1
)
if exist "PORTABLE_README.md" copy /Y "PORTABLE_README.md" "dist\ShortsCutter\README.md" >nul
echo.
echo Build done: dist\ShortsCutter\ShortsCutter.exe
echo Copy the whole dist\ShortsCutter folder; data\ appears next to the exe on first run.
exit /b 0
