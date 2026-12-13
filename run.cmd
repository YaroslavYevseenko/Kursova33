@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
if not exist ".venv\Scripts\python.exe" (
  echo Віртуальне середовище не знайдено. Спочатку запустіть setup.cmd
  pause
  exit /b 1
)
start "" /b cmd /c "timeout /t 4 >nul & start http://127.0.0.1:8000/"
".venv\Scripts\python.exe" -m app.main
pause
