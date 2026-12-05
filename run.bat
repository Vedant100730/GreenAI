@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\streamlit.exe" (
  echo Run setup.bat first.
  exit /b 1
)
echo Opening Green AI Optimizer at http://localhost:8501
call ".venv\Scripts\streamlit.exe" run app.py
