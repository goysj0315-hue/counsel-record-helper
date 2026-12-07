@echo off
cd /d "%~dp0"
python -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\pip install -r requirements_light.txt
echo.
echo DONE. Copy the .env file into this folder, then run the second bat file.
pause
