# -*- coding: utf-8 -*-
"""就地刷新部署包_20261021_视野收敛版×2: 换新exe/_internal(含2026-10-24
关窗幸存补丁), 升级说明追加补丁块, 重打zip。

背景: 20261021两包"已出厂未发", 在原目录原zip名上刷新, 不另立新包
(避免同一视野收敛内容出现两代zip)。用法: python _pkg_refresh_20261024.py
(须先完成 PyInstaller 打包: build_pkg/dist 就绪)。
"""
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
DIST = HERE / "build_pkg" / "dist" / "steam_pred"
PKGS = [HERE / "部署包_20261021_视野收敛版_1号机全新",
        HERE / "部署包_20261021_视野收敛版_2号机全新"]
NOTE = """
================================================================
[2026-10-24 补丁] 关窗幸存(close guard) —— 本包exe已含
  托盘右键菜单"显示控制台(调试)"重新亮出的窗口, 被点X关闭时进程
  默认会被Windows随console一并终结 —— 这是"关闭后托盘运行"语义的
  最后一块缺口。现在CTRL_CLOSE_EVENT处理器FreeConsole摘除本进程:
  窗口照关, 服务继续在托盘运行(弹一次气泡提示), 之后菜单再选
  "显示控制台"会新开一屏并接回屏显日志。Ctrl+C干净退出/注销/关机
  行为不变。纯运维形态加固, 预测行为零改动(对应tray.py
  install_close_guard, 单测见test_tray.py)。
================================================================
"""


def main():
    exe = DIST / "steam_pred.exe"
    if not exe.exists():
        print("[!] build_pkg/dist 未就绪, 先跑 PyInstaller")
        return 1
    for pkg in PKGS:
        if not pkg.exists():
            print(f"[!] 缺目录: {pkg.name}")
            return 1
        shutil.copy2(exe, pkg / "steam_pred.exe")
        shutil.copy2(DIST / "backfill_6m.exe", pkg / "backfill_6m.exe")
        shutil.rmtree(pkg / "_internal")
        shutil.copytree(DIST / "_internal", pkg / "_internal")
        note_file = pkg / "升级说明_20261021_视野收敛版.txt"
        txt = note_file.read_text(encoding="utf-8")
        if "[2026-10-24 补丁]" not in txt:
            note_file.write_text(txt.rstrip("\n") + "\n" + NOTE,
                                 encoding="utf-8")
        print(f"[ok] 已刷新 {pkg.name}")
    # 源码区说明同步(仓库留档)
    src_note = HERE / "升级说明_20261021_视野收敛版.txt"
    txt = src_note.read_text(encoding="utf-8")
    if "[2026-10-24 补丁]" not in txt:
        src_note.write_text(txt.rstrip("\n") + "\n" + NOTE, encoding="utf-8")
    for pkg in PKGS:
        zip_path = pkg.with_suffix(".zip")
        if zip_path.exists():
            zip_path.unlink()
        r = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             f"Compress-Archive -Path '{pkg}' -DestinationPath '{zip_path}' "
             f"-Force"],
            capture_output=True, text=True)
        if r.returncode != 0:
            print(f"[!] zip失败({pkg.name}): {r.stderr[:300]}")
            return 1
        print(f"[ok] {zip_path.name} ({zip_path.stat().st_size / 1e6:.0f}MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
