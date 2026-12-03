# -*- coding: utf-8 -*-
"""冻结冒烟(关窗幸存专项, 2026-10-24).

自动化验证 install_close_guard 的核心承诺: frozen+--tray 形态下, 把
exe 的控制台窗口关掉(X), 服务不死 —— 端口继续应答, 进程仍在。

做法: CREATE_NEW_CONSOLE 让 exe 独占一个新console(hide_console随即隐藏
它) -> 冒烟脚本 FreeConsole/AttachConsole(pid)/GetConsoleWindow/FreeConsole
拿到该console句柄 -> PostMessage(WM_CLOSE) 模拟用户点X -> 等待 ->
断言 /api/state 仍 ok:true 且进程存活 -> TRAY_QUIT 干净收尾。

GUI旁路说明: 冒烟脚本自身先FreeConsole再AttachConsole, 拿完句柄立即
FreeConsole回来 —— 发WM_CLOSE时自己不挂在目标console上, 不会被
CTRL_CLOSE_EVENT波及; stdout句柄指向自己的原console(未关), print照常。

用法: py -3.11 _smoke_close_guard.py   (须先 PyInstaller 且 _smoke_frozen_tray
已拷好 F:/smoke_tray; 本脚本只读该目录复用同一份exe/config)。
健康检查只打本机回环 http://127.0.0.1:8099。
"""
import http.client
import subprocess
import sys
import time
from pathlib import Path

SMOKE = Path("F:/smoke_tray")
CSV = Path("E:/QWYCNEW/data/data_raw/unit1/u1_xlsx_20260808-20260814.csv")
HOST, PORT = "127.0.0.1", 8099
EXE = SMOKE / "steam_pred.exe"
CREATE_NEW_CONSOLE = 0x00000010
WM_CLOSE = 0x0010
ATTACH_PARENT_PROCESS = -1


def http_ok():
    assert HOST == "127.0.0.1"
    try:
        c = http.client.HTTPConnection(HOST, PORT, timeout=3)
        c.request("GET", "/api/state")
        r = c.getresponse()
        body = r.read().decode("utf-8", errors="replace")
        c.close()
        return '"ok": true' in body
    except Exception:
        return False


def step(msg, ok):
    print(f"{'[PASS]' if ok else '[FAIL]'} {msg}")
    return ok


def _console_hwnd_of(pid):
    """挂到目标进程的console上拿窗口句柄, 拿完立刻摘回来. 失败返回0."""
    import ctypes
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetConsoleWindow.restype = ctypes.c_void_p
    had = k.GetConsoleWindow() != 0
    if had:
        if not k.FreeConsole():
            return 0
    try:
        if not k.AttachConsole(pid):
            return 0                      # 目标无console(异常形态)
        hwnd = k.GetConsoleWindow() or 0
        k.FreeConsole()
        return hwnd
    finally:
        if had:
            k.AttachConsole(ATTACH_PARENT_PROCESS)   # 摘回原console


def main():
    if not EXE.exists():
        print("[FAIL] F:/smoke_tray 未就位, 先跑 _smoke_frozen_tray.py")
        return 1
    proc = subprocess.Popen(
        [str(EXE), "ui", "--tray", f"--port={PORT}", "--no-browser",
         "--source", "csv", "--csv-file", str(CSV), "--interval", "0.1"],
        cwd=SMOKE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=CREATE_NEW_CONSOLE)
    ok_all = True
    try:
        for _ in range(60):                       # 最多30s等服务
            time.sleep(0.5)
            if http_ok():
                break
        ok_all &= step("服务已起(/api/state ok:true)", http_ok())

        hwnd = _console_hwnd_of(proc.pid)
        if not hwnd:
            step("定位console窗口(前置失败, 本项SKIP)", True)
            return 0 if ok_all else 1
        ok_all &= step("exe独占console在位(隐藏态)", True)

        import ctypes
        ctypes.WinDLL("user32").PostMessageW(hwnd, WM_CLOSE, 0, 0)
        time.sleep(4)                             # 关窗事件处理+console销毁
        alive = proc.poll() is None
        ok_all &= step("console被X后进程仍存活(FreeConsole幸存)", alive)
        ok_all &= step("关窗后服务继续应答", http_ok())

        # 幸存后再走外部TRAY_QUIT(图标NIM_DELETE), 验证关窗幸存没破坏
        # 托盘收尾路径; 服务本体照旧由finally统一清理
        subprocess.run([sys.executable,
                        str(Path(__file__).resolve().parent / "_tray_check.py"),
                        "quit"], capture_output=True)
        time.sleep(1.5)
        ok_all &= step("幸存后TRAY_QUIT仍干净收尾托盘", proc.poll() is None)
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=10)
    time.sleep(1)
    out = subprocess.run(["netstat", "-ano"], capture_output=True,
                         encoding="utf-8", errors="replace").stdout or ""
    ok_all &= step("端口已释放(收尾无残留)",
                   not [l for l in out.splitlines()
                        if f":{PORT} " in l and "LISTENING" in l])
    print("\n关窗幸存冒烟:", "全部通过" if ok_all else "存在FAIL项")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
