@echo off
rem ============================================================
rem  开机自启 安装(2026-10-07 托盘版)
rem  原理: cscript + WScript.Shell 在 shell:startup 建指向
rem        启动_局域网.bat 的 .lnk —— 免管理员/免PowerShell。
rem  本文件必须与 启动_局域网.bat/steam_pred.exe 同目录。
rem ============================================================
cd /d "%~dp0"
set LNK=%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup\steam_pred.lnk
if exist "%LNK%" del "%LNK%"
> "%TEMP%\steam_pred_autostart.vbs" (
 echo Set s=CreateObject^("WScript.Shell"^)
 echo Set L=s.CreateShortcut^("%LNK%"^)
 echo L.TargetPath=s.CurrentDirectory ^& "\启动_局域网.bat"
 echo L.WorkingDirectory=s.CurrentDirectory
 echo L.WindowStyle=7
 echo L.Description="steam_pred tray autostart"
 echo L.IconLocation=s.CurrentDirectory ^& "\steam_pred.ico, 0"
 echo L.Save
)
cscript //nologo "%TEMP%\steam_pred_autostart.vbs"
del "%TEMP%\steam_pred_autostart.vbs"
if exist "%LNK%" (
    echo [OK] 自启动已安装: %LNK%
) else (
    echo [FAIL] .lnk 未生成, 请把本目录放在英文路径后重试
)
pause
