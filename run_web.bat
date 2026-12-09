@echo off
cd /d "%~dp0"
echo Starting Violence Detection Web App...
set "PY=%~dp0.venv\Scripts\python.exe"
set "IP="
for /f "delims=" %%i in ('"%PY%" make_cert.py --ip') do set "IP=%%i"
echo Computer: http://127.0.0.1:8001
echo Phone on the same Wi-Fi: http://%IP%:8001
echo Phone camera access requires HTTPS; use run_webcam_phone.bat for that.
echo.
rem SelectorEventLoop: the default Windows Proactor loop logs WinError 10054
rem and can stop accepting connections when the browser drops a request.
"%PY%" -m uvicorn src.api:app --host 0.0.0.0 --port 8001 --loop asyncio:SelectorEventLoop
pause
