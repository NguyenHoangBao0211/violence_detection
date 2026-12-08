@echo off
cd /d "%~dp0"
set "PY=%~dp0.venv\Scripts\python.exe"
"%PY%" -c "import cryptography" 2>nul || "%PY%" -m pip install cryptography
if not exist certs\cert.pem "%PY%" make_cert.py
set "IP="
for /f "delims=" %%i in ('"%PY%" make_cert.py --ip') do set "IP=%%i"
echo.
echo May tinh (laptop) mo:  https://127.0.0.1:8001/live
echo Dien thoai (cung wifi) mo:  https://%IP%:8001/live
echo Trinh duyet se canh bao chung chi: bam "Nang cao" ^> "Tiep tuc truy cap".
echo.
"%PY%" -m uvicorn src.api:app --host 0.0.0.0 --port 8001 --ssl-keyfile certs\key.pem --ssl-certfile certs\cert.pem --loop asyncio:SelectorEventLoop
pause
