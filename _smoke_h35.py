# -*- coding: utf-8 -*-
"""视野收敛[3,5]的冻结验证: 页面注入H=[3,5] + state只含3/5两档区间."""
import http.client
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DIST = HERE / "build_pkg" / "dist" / "steam_pred"
SMOKE = Path("F:/smoke_tray_h35")
CSV = Path("E:/QWYCNEW/data/data_raw/unit1/u1_xlsx_20260808-20260814.csv")
HOST, PORT = "127.0.0.1", 8099
EXE = SMOKE / "steam_pred.exe"


def get(path):
    try:
        c = http.client.HTTPConnection(HOST, PORT, timeout=3)
        c.request("GET", path)
        r = c.getresponse()
        b = r.read().decode("utf-8", errors="replace")
        c.close()
        return b
    except Exception:
        return ""


def check(msg, cond):
    print(f"{'[PASS]' if cond else '[FAIL]'} {msg}")
    return cond


def main():
    assert HOST == "127.0.0.1"
    if SMOKE.exists():
        shutil.rmtree(SMOKE)
    SMOKE.mkdir(parents=True)
    for item in ("steam_pred.exe", "_internal"):
        src = DIST / item
        (shutil.copytree if src.is_dir() else shutil.copy2)(src, SMOKE / item)
    for f in ("config.yaml", "taglist_u1.csv"):
        shutil.copy2(HERE / f, SMOKE / f)
    shutil.copytree(HERE / "models", SMOKE / "models")
    (SMOKE / "output").mkdir()
    proc = subprocess.Popen(
        [str(EXE), "ui", f"--port={PORT}", "--no-browser",
         "--source", "csv", "--csv-file", str(CSV), "--interval", "0.1"],
        cwd=SMOKE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ok = True
    try:
        for _ in range(80):
            time.sleep(0.5)
            state = get("/api/state")
            if '"主汽温"' in state and '"status": "running"' in state:
                break
        time.sleep(3)  # 让预测轮跑起来
        page = get("/")
        ok &= check("页面注入 const H=[3, 5]", "const H=[3, 5]" in page)
        ok &= check("页面无+10min/+15min残留",
                    "+10min" not in page and "+15min" not in page)
        st = get("/api/state")
        ok &= check("预测区间含3/5两档",
                    '"int_now": {"3"' in st and '"5": [' in st)
        ok &= check("预测区间无10/15档",
                    '"int_now": {"10"' not in st and '"15": [' not in st
                    and '"10": [' not in st)
    finally:
        proc.kill()
        proc.wait(timeout=10)
    print("全部通过" if ok else "有失败项")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
