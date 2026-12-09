@echo off
cd /d "%~dp0"
set "PY=%~dp0.venv\Scripts\python.exe"
set "IP="
for /f "delims=" %%i in ('"%PY%" make_cert.py --ip') do set "IP=%%i"
echo Webcam trial: http://127.0.0.1:8001/live
echo Same Wi-Fi phone: http://%IP%:8001/live
echo Phone camera requires HTTPS; use run_webcam_phone.bat.
"%PY%" -m uvicorn src.api:app --host 0.0.0.0 --port 8001 --loop asyncio:SelectorEventLoop
pause
