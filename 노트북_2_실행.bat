@echo off
cd /d "%~dp0"
if not exist .env echo [!] .env file is missing in this folder.
.venv\Scripts\streamlit run app.py --browser.gatherUsageStats false
pause
