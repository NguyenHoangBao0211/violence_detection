@echo off
cd /d "%~dp0"
set PY="%~dp0.venv\Scripts\python.exe"
%PY% -c "import cryptography" 2>nul || %PY% -m pip install cryptography
if not exist certs\cert.pem %PY% make_cert.py
for /f %%i in ('%PY% -c "import socket;s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);s.connect(('8.8.8.8',80));print(s.getsockname()[0])"') do set IP=%%i
echo.
echo Dien thoai (cung wifi) mo:  https://%IP%:8001/live
echo Trinh duyet se canh bao chung chi: bam "Nang cao" ^> "Tiep tuc truy cap".
echo.
%PY% -m uvicorn src.api:app --host 0.0.0.0 --port 8001 --ssl-keyfile certs\key.pem --ssl-certfile certs\cert.pem --loop asyncio:SelectorEventLoop
pause
