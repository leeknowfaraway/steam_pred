# -*- coding: utf-8 -*-
"""全新包解压即用实测: 1号机全新.zip -> 解压到F: -> csv回放 -> 预测/报警链就位."""
import http.client
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
Z = HERE / "部署包_20261021_视野收敛版_1号机全新.zip"
TGT = Path("F:/fresh_install_h35")
CSV = Path("E:/QWYCNEW/data/data_raw/unit1/u1_xlsx_20260808-20260814.csv")
HOST, PORT = "127.0.0.1", 8097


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
    if TGT.exists():
        shutil.rmtree(TGT)
    with zipfile.ZipFile(Z) as zf:
        zf.extractall(TGT)
    root = next(TGT.iterdir())
    for d in ("state", "history", "output", "reports"):
        check(f"解压后{d}/为空目录", (root / d).is_dir() and not any((root / d).iterdir()))
    check("无.mimosa", not (root / ".mimosa").exists())
    proc = subprocess.Popen(
        [str(root / "steam_pred.exe"), "ui", f"--port={PORT}", "--no-browser",
         "--source", "csv", "--csv-file", str(CSV), "--interval", "0.1"],
        cwd=root, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ok = True
    try:
        state = ""
        for _ in range(120):
            time.sleep(0.5)
            state = get("/api/state")
            if '"主汽温"' in state and '"status": "running"' in state:
                break
        time.sleep(3)
        st = get("/api/state")
        ok &= check("服务起来(解压即用)", '"status": "running"' in st)
        ok &= check("预测区间只有3/5档",
                    '"int_now": {"3"' in st and '"5": [' in st
                    and '"10": [' not in st and '"15": [' not in st)
        ok &= check("分类器概率在位", '"cls_prob"' in st)
        ok &= check("引擎落档output/", (root / "output" / "predictions.csv").exists())
    finally:
        proc.kill()
        proc.wait(timeout=10)
    print("全新包实测:", "全部通过" if ok else "有失败项")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
