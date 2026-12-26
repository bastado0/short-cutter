@echo off
rem Shorts Cutter: one-time Windows setup (creates .venv and installs Python packages).
setlocal
cd /d "%~dp0"

echo ============================================
echo  Shorts Cutter - установка зависимостей
echo ============================================
echo.

if exist ".venv\Scripts\python.exe" goto install

set "PY="
py -3.12 -c "import sys" >nul 2>nul
if not errorlevel 1 set "PY=py -3.12"
if not defined PY (
  python -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
  if not errorlevel 1 set "PY=python"
)
if not defined PY goto nopython

echo [1/2] Создаю виртуальное окружение .venv ...
%PY% -m venv .venv
if errorlevel 1 goto fail
if not exist ".venv\Scripts\python.exe" goto fail

:install
echo [2/2] Устанавливаю пакеты из requirements.txt ...
echo       Это может занять несколько минут при первом запуске.
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto fail

echo.
echo Готово! Теперь запустите run.bat (нативное окно) или run_web.bat (браузер).
echo.
pause
exit /b 0

:nopython
echo [ОШИБКА] Не найден Python 3.10+ (рекомендуется 3.12).
echo.
echo Установите Python 3.12 с https://www.python.org/downloads/
echo При установке обязательно отметьте "Add python.exe to PATH",
echo затем запустите setup.bat ещё раз.
echo.
pause
exit /b 1

:fail
echo.
echo [ОШИБКА] Установка не завершена. Проверьте сообщения выше и подключение к интернету.
echo.
pause
exit /b 1
