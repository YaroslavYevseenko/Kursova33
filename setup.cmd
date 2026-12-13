@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
echo === OntoBuilder: встановлення залежностей ===
where py >nul 2>nul && (set PY=py -3) || (set PY=python)
if not exist ".venv\Scripts\python.exe" (
  echo Створення віртуального середовища .venv ...
  %PY% -m venv .venv || goto :error
)
".venv\Scripts\python.exe" -m pip install --upgrade pip || goto :error
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto :error
echo Завантаження моделей spaCy (англійська та українська) ...
".venv\Scripts\python.exe" -m spacy download en_core_web_sm || goto :error
".venv\Scripts\python.exe" -m spacy download uk_core_news_sm || goto :error
rem Стандартна конфігурація — sm. Додатково (необов'язково): setup.cmd lg — моделі lg (~700 МБ) і ONTO_NLP_MODEL_SIZE=lg у .env
if /i "%~1"=="lg" (
  echo Завантаження додаткових моделей spaCy lg ...
  ".venv\Scripts\python.exe" -m spacy download en_core_web_lg || echo Модель en_core_web_lg не встановлено - буде використано sm
  ".venv\Scripts\python.exe" -m spacy download uk_core_news_lg || echo Модель uk_core_news_lg не встановлено - буде використано sm
)
if not exist ".env" copy ".env.example" ".env" >nul
if /i "%~1"=="lg" findstr /b /c:"ONTO_NLP_MODEL_SIZE=" ".env" >nul || echo ONTO_NLP_MODEL_SIZE=lg>>".env"
echo.
echo Готово. Додайте API-ключ пошуку у файл .env (див. README.md) та запустіть run.cmd
pause
exit /b 0
:error
echo ПОМИЛКА встановлення. Див. повідомлення вище.
pause
exit /b 1
