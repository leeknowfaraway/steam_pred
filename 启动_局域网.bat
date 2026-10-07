@echo off
rem ============================================================
rem  steam_pred LAN start v3 (2026-09-22)
rem  1. Put this file IN THE SAME FOLDER as steam_pred.exe
rem  2. RIGHT-CLICK this bat, choose "Run as administrator"
rem     (admin is needed to open firewall port 8050)
rem  3. Close the running steam_pred window first (Ctrl+C)
rem  v3: before starting, detect port 8050 already in use.
rem      Double-instance is a top cause of "page shows
rem      disconnected on this PC / other PCs cannot see":
rem      old instance (double-clicked, listening 127.0.0.1 only)
rem      holds the port, new instance exits silently, and the
rem      page actually talks to the OLD one.
rem ============================================================
cd /d "%~dp0"
echo.

netstat -ano | findstr /c:":8050 " | findstr /c:"LISTENING" >nul 2>&1
if not errorlevel 1 (
    echo [ERROR] Port 8050 is already in use by:
    netstat -ano | findstr /c:":8050 " | findstr /c:"LISTENING"
    tasklist | findstr /i "steam_pred"
    echo.
    echo An old steam_pred is still running ^(probably double-clicked,
    echo listening on 127.0.0.1 only - that is why pages show
    echo "disconnected" and other PCs see nothing^).
    echo Close ALL steam_pred windows ^(or taskkill /IM steam_pred.exe /F^),
    echo then run this bat again.
    echo.
    pause
    exit /b 1
)

net session >nul 2>&1
if errorlevel 1 goto NOADMIN

echo [firewall] opening TCP 8050 inbound rule ...
netsh advfirewall firewall show rule name="steam_pred_web_8050" | findstr /c:"steam_pred_web_8050" >nul 2>&1
if errorlevel 1 (
    netsh advfirewall firewall add rule name="steam_pred_web_8050" dir=in action=allow protocol=TCP localport=8050
) else (
    echo [firewall] rule already exists, skip
)
goto START

:NOADMIN
echo [NOTE] NOT running as administrator - firewall rule NOT added.
echo        If other PCs still cannot open the page, close this,
echo        RIGHT-CLICK this bat and "Run as administrator".

:START
echo.
echo This machine IP addresses:
ipconfig | findstr /i "IPv4 IP Address"
echo.
echo Open from other PCs  :  http://[IPv4 shown above]:8050
echo On this machine      :  http://127.0.0.1:8050
echo Quick check on any PC:  open http://[IP]:8050/api/state in browser
echo                           - a page of JSON text means connected
echo                           - error page means blocked, see firewall
echo.
echo [tray] 本程序已转入托盘后台运行(右下角图标), 误关本窗口不影响服务
echo        找服务=看右下角, 右键图标可打开界面/查看状态/退出。
start "steam_pred" steam_pred.exe ui --host 0.0.0.0 --tray
pause
