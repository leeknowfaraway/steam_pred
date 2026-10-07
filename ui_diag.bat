@echo off
rem ============================================================
rem  steam_pred UI connectivity diagnose (2026-09-19)
rem  Usage: double-click ON THE MACHINE RUNNING steam_pred.exe
rem         optional: ui_diag.bat <host>   (test from another PC)
rem  Result: ui_diag_result.txt next to this file. Send it back.
rem ============================================================
setlocal
set HOST=%1
if "%HOST%"=="" set HOST=127.0.0.1
set PORT=8050
set OUT=%~dp0ui_diag_result.txt

echo ==== steam_pred UI diagnose ==== > "%OUT%"
echo time   = %date% %time% >> "%OUT%"
echo host   = %HOST% >> "%OUT%"
echo port   = %PORT% >> "%OUT%"
echo machine = %COMPUTERNAME% >> "%OUT%"
echo. >> "%OUT%"

echo [1] steam_pred.exe processes >> "%OUT%"
tasklist /fi "imagename eq steam_pred.exe" >> "%OUT%" 2>&1
echo. >> "%OUT%"

echo [2] port listen state >> "%OUT%"
netstat -ano | findstr ":%PORT%" >> "%OUT%" 2>&1
echo. >> "%OUT%"

echo [3] HTTP GET /api/state - PowerShell - browser bypassed >> "%OUT%"
powershell -NoProfile -Command "$t=[Diagnostics.Stopwatch]::StartNew(); try{ $r=Invoke-WebRequest -UseBasicParsing -TimeoutSec 15 'http://%HOST%:%PORT%/api/state'; $t.Stop(); 'RESULT: OK HTTP '+[int]$r.StatusCode+' bytes='+$r.RawContentLength+' elapsed_ms='+$t.ElapsedMilliseconds; $r.Content.Substring(0,[Math]::Min(200,$r.Content.Length)) } catch { $t.Stop(); 'RESULT: FAIL after_ms='+$t.ElapsedMilliseconds+' :: '+$_.Exception.Message }" >> "%OUT%" 2>&1
echo. >> "%OUT%"

echo [4] HTTP GET / - page >> "%OUT%"
powershell -NoProfile -Command "$t=[Diagnostics.Stopwatch]::StartNew(); try{ $r=Invoke-WebRequest -UseBasicParsing -TimeoutSec 15 'http://%HOST%:%PORT%/'; $t.Stop(); 'RESULT: OK HTTP '+[int]$r.StatusCode+' bytes='+$r.RawContentLength+' elapsed_ms='+$t.ElapsedMilliseconds } catch { $t.Stop(); 'RESULT: FAIL after_ms='+$t.ElapsedMilliseconds+' :: '+$_.Exception.Message }" >> "%OUT%" 2>&1
echo. >> "%OUT%"

echo [5] system proxy - WinINET >> "%OUT%"
powershell -NoProfile -Command "Get-ItemProperty 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Internet Settings' | Select-Object ProxyEnable,ProxyServer,ProxyOverride,AutoConfigURL | Format-List" >> "%OUT%" 2>&1
echo. >> "%OUT%"

echo ==== DONE ==== >> "%OUT%"
type "%OUT%"
echo.
echo Result saved to: %OUT%
echo Please send this file back.
pause
