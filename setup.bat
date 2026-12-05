@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (
  echo Python 3.11 was not found. Install 64-bit Python 3.11 and retry.
  exit /b 1
)
py -3.11 --version
if errorlevel 1 (
  echo Python 3.11 is required.
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" py -3.11 -m venv .venv
call ".venv\Scripts\activate.bat"
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
if errorlevel 1 exit /b 1
if not exist datasets mkdir datasets
if not exist reports mkdir reports
if not exist models mkdir models
python -c "from database.db_manager import initialize_database; initialize_database()"
if errorlevel 1 exit /b 1
echo Setup complete. Run run.bat to launch Green AI Optimizer.
