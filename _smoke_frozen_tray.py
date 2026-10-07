# -*- coding: utf-8 -*-
"""冻结冒烟(托盘版 B6 清单自动化部分, 2026-10-07).

组装临时冒烟目录(F:\\smoke_tray, 仓库外) -> 冻结exe以 --tray 跑CSV回放 ->
逐项检查: HTTP/api/state(含NameError修复) / ui.log tee / 托盘窗口 /
外部TRAY_QUIT干净收尾 / 进程退出无残留。GUI项(图标可见性/菜单点击/气泡)
留给人工清单, 本脚本覆盖全部可自动断言项。

用法: py -3.11 _smoke_frozen_tray.py [--skip-copy]
健康检查只打本机回环地址 http://127.0.0.1:8098 (http.client 显式指定,
不做任何外部请求)。
"""
import http.client
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DIST = HERE / "build_pkg" / "dist" / "steam_pred"
SMOKE = Path("F:/smoke_tray")
CSV = Path("E:/QWYCNEW/data/data_raw/unit1/u1_xlsx_20260808-20260814.csv")
HOST, PORT = "127.0.0.1", 8098     # 本机回环, 冒烟专用端口
EXE = SMOKE / "steam_pred.exe"


def http_get_status():
    """GET /api/state, 返回响应体文本; 连不上返回 ''. 只连回环HOST."""
    assert HOST == "127.0.0.1"      # 冒烟脚本只允许打本机
    try:
        c = http.client.HTTPConnection(HOST, PORT, timeout=3)
        c.request("GET", "/api/state")
        r = c.getresponse()
        body = r.read().decode("utf-8", errors="replace")
        c.close()
        return body
    except Exception:
        return ""


def step(msg, ok, extra=""):
    print(f"{'[PASS]' if ok else '[FAIL]'} {msg} {extra}")
    return ok


def _find_hwnd():
    import ctypes
    u = ctypes.WinDLL("user32")
    u.FindWindowW.restype = ctypes.c_void_p
    h = u.FindWindowW("SteamPredTrayWnd", "steam_pred tray")
    return h


def main():
    if "--skip-copy" not in sys.argv:
        if SMOKE.exists():
            shutil.rmtree(SMOKE)
        SMOKE.mkdir(parents=True)
        for item in ("steam_pred.exe", "backfill_6m.exe", "_internal"):
            src = DIST / item
            dst = SMOKE / Path(item).name
            (shutil.copytree if src.is_dir() else shutil.copy2)(src, dst)
        for f in ("config.yaml", "taglist_u1.csv", "steam_pred.ico"):
            shutil.copy2(HERE / f, SMOKE / f)
        shutil.copytree(HERE / "models", SMOKE / "models")
    (SMOKE / "output").mkdir(exist_ok=True)
    (SMOKE / "output" / "ui.log").unlink(missing_ok=True)

    proc = subprocess.Popen(
        [str(EXE), "ui", "--tray", f"--port={PORT}", "--no-browser",
         "--source", "csv", "--csv-file", str(CSV), "--interval", "0.1"],
        cwd=SMOKE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ok_all = True
    try:
        state = ""
        for _ in range(60):                      # 最多等30s: 服务起来
            time.sleep(0.5)
            state = http_get_status()
            if '"ok": true' in state:
                break
        ok_all &= step("HTTP /api/state ok:true", '"ok": true' in state)
        for _ in range(60):                      # 再等引擎首轮: targets就位
            if '"主汽温"' in state:
                break
            time.sleep(0.5)
            state = http_get_status()
        ok_all &= step("targets已就位(NameError修复生效)",
                       '"主汽温"' in state and '"status": "running"' in state)
        time.sleep(2)
        log = SMOKE / "output" / "ui.log"
        ui_log = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
        ok_all &= step("ui.log tee落盘", len(ui_log) > 100)
        ok_all &= step("托盘窗口在位", _find_hwnd() is not None)
        ok_all &= step("--tray路径执行(frozen)", "托盘模式" in ui_log)
        # 外部TRAY_QUIT: 泵线程干净收尾(图标NIM_DELETE+窗口销毁), 服务本体继续
        subprocess.run([sys.executable, str(HERE / "_tray_check.py"), "quit"],
                       capture_output=True)
        time.sleep(1)
        ok_all &= step("TRAY_QUIT后托盘窗干净销毁", _find_hwnd() is None)
        ok_all &= step("收尾后服务本体仍在(外部退出不杀服务)",
                       '"ok": true' in http_get_status())
    finally:
        proc.kill()
        proc.wait(timeout=10)
    time.sleep(1)
    alive = subprocess.run(["netstat", "-ano"], capture_output=True,
                           encoding="utf-8", errors="replace").stdout or ""
    listening = [l for l in alive.splitlines()
                 if f":{PORT} " in l and "LISTENING" in l]
    ok_all &= step("端口已释放(进程无残留)", not listening)
    print("\n冻结冒烟:", "全部通过" if ok_all else "存在FAIL项")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
