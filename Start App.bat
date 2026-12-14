@echo off
title Synthetic Defect Generator
cd /d "%~dp0"
echo Starting the Synthetic Defect Generator...
echo Keep this window open while you use the app. Close it (or press Ctrl+C) to stop.
echo.
".venv\Scripts\python.exe" run_app.py
echo.
echo The app has stopped. If you see an error above, it may already be running:
echo try opening http://127.0.0.1:8000 in your browser.
pause
