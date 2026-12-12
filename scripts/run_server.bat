@echo off
rem Start the staging server and open the page. Argument "mambad" selects the single-model mode.
setlocal
cd /d "%~dp0..\server"
if /i "%~1"=="mambad" set "AD_MAMBAD_ONLY=1"
start "AD staging server" cmd /k python app.py
set /a tries=0
:wait
timeout /t 1 /nobreak >nul
set /a tries+=1
powershell -NoProfile -Command "try{$c=New-Object Net.Sockets.TcpClient;$c.Connect('127.0.0.1',5000);$c.Close();exit 0}catch{exit 1}" >nul 2>&1
if not errorlevel 1 goto ready
if %tries% geq 40 goto giveup
goto wait
:ready
start "" http://127.0.0.1:5000
goto end
:giveup
echo The server did not respond after 40 seconds. Check the server window.
pause
:end
endlocal
