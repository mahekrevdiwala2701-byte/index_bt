@echo off
title Mutual Fund Portfolio
cd /d "%~dp0"

rem Already running? Then only open the page.
netstat -an | findstr /r /c:":8510 .*LISTENING" >nul
if not errorlevel 1 goto open

set "PY=python"
if exist "%LocalAppData%\Programs\Python\Python314\python.exe" set "PY=%LocalAppData%\Programs\Python\Python314\python.exe"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"

echo Opening the dashboard. Keep this window open while you use it.
"%PY%" -m streamlit run app.py --server.port 8510
echo.
echo The dashboard has stopped. If there is an error above, send a picture of it.
pause
exit /b

:open
start "" "http://localhost:8510"