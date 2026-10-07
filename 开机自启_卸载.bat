@echo off
rem  开机自启 卸载(2026-10-07 托盘版): 删除 startup 里的 .lnk
set LNK=%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup\steam_pred.lnk
if exist "%LNK%" (
    del "%LNK%"
    echo [OK] 自启动已卸载
) else (
    echo [NOTE] 未发现自启动项^(本就未安装^)
)
pause
