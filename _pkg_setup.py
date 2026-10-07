# -*- coding: utf-8 -*-
"""组装部署包_20260924_坏点治理版: 以09-22接口诊断版目录为基底, 换新exe/
_internal/config/升级说明, models/data/taglist/工作簿等资产沿用(与09-22包同源,
即项目当前 models/ 与部署包data/), 最后打zip. 打包前自检: config含sanity_ranges.

用法: python _pkg_setup.py   (须先完成 PyInstaller 打包: build_pkg/dist 就绪)
"""
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE / "部署包_20260922_接口诊断版"     # 结构基底(升级说明等历史文档)
DIST = HERE / "build_pkg" / "dist"
PKG = HERE / "部署包_20260924_坏点治理版"
ZIP = HERE / "部署包_20260924_坏点治理版.zip"


def main():
    exe = DIST / "steam_pred" / "steam_pred.exe"
    if not exe.exists():
        print("[!] build_pkg/dist 未就绪, 先跑 PyInstaller")
        return 1
    if PKG.exists():
        shutil.rmtree(PKG)
    # 1) 基底整拷(含历史升级说明/README/工作簿/bat/宏/空目录)
    shutil.copytree(BASE, PKG)
    # 2) 新 exe + _internal(两入口共用一个COLLECT目录dist/steam_pred)
    shutil.copy(exe, PKG / "steam_pred.exe")
    shutil.copy(DIST / "steam_pred" / "backfill_6m.exe", PKG / "backfill_6m.exe")
    shutil.rmtree(PKG / "_internal")
    shutil.copytree(DIST / "steam_pred" / "_internal", PKG / "_internal")
    # 3) 新 config(含sanity_ranges)与升级说明
    shutil.copy(HERE / "config.yaml", PKG / "config.yaml")
    shutil.copy(HERE / "升级说明_20260924_坏点治理版.txt", PKG)
    # 4) 自检: 包内config必须含量程段(缺段=M1/M3整体静默关闭)
    cfg = (PKG / "config.yaml").read_text(encoding="utf-8")
    assert "sanity_ranges:" in cfg, "包内config缺少sanity_ranges段!"
    n = cfg.count(": [") if False else sum(
        1 for ln in cfg.splitlines()
        if ln.startswith('  "01:') and "[" in ln)
    print(f"[check] 包内config sanity_ranges量程条目: {n} (预期20)")
    assert n == 20, "量程条目数不对"
    # 5) zip
    if ZIP.exists():
        ZIP.unlink()
    r = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         f"Compress-Archive -Path '{PKG}' -DestinationPath '{ZIP}' -Force"],
        capture_output=True, text=True)
    if r.returncode != 0:
        print(f"[!] zip失败: {r.stderr[:300]}")
        return 1
    print(f"部署包就绪: {ZIP} ({ZIP.stat().st_size / 1e6:.0f}MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
