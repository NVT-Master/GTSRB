@echo off
echo Starting GTSRB Traffic Sign Recognition App...
echo.
cd /d "%~dp0"
streamlit run src/streamlit_app.py
pause
