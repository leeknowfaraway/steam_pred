# -*- coding: utf-8 -*-
"""组装部署包_20261021_视野收敛版: 托盘全功能基础上预测视野收敛为[3,5].

用法: python _pkg_setup_tray.py   (须先完成 PyInstaller: build_pkg/dist 就绪)

与 20261008托盘全功能版的差异:
  - config.yaml/config_u2.yaml horizons=[3,5](砍10/15档, 依据见config注释);
  - 1号机包models=现役18模型文件(8回归+8区间+2分类器, h10/h15已删);
  - 升级说明 = 升级说明_20261021_视野收敛版.txt;
  - live_ui 横轴未来端随视野自适应(exe需重打)。
"""
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DIST = HERE / "build_pkg" / "dist"
BASE_ZIP = HERE / "部署包_20260925_全功能合并版.zip"
BASE = HERE / "build_pkg" / "base_0925"

P1 = HERE / "部署包_20261021_视野收敛版_1号机全新"
P2 = HERE / "部署包_20261021_视野收敛版_2号机全新"
Z1 = P1.with_suffix(".zip")
Z2 = P2.with_suffix(".zip")

TRAY_FILES = ("steam_pred.ico", "开机自启_安装.bat", "开机自启_卸载.bat")


def fresh(p: Path):
    if p.exists():
        shutil.rmtree(p)
    return p


def copy_new(pkg: Path):
    """新exe+_internal+仓库资产(两包共用)."""
    shutil.copy(DIST / "steam_pred" / "steam_pred.exe", pkg / "steam_pred.exe")
    shutil.copy(DIST / "steam_pred" / "backfill_6m.exe", pkg / "backfill_6m.exe")
    shutil.rmtree(pkg / "_internal")
    shutil.copytree(DIST / "steam_pred" / "_internal", pkg / "_internal")
    for f in ("config.yaml", "config_u2.yaml", "taglist_u1.csv", "taglist_u2.csv",
              "fast_tags.csv", "fast_tags_u2.csv", "README.md",
              "升级说明_20261021_视野收敛版.txt"):
        shutil.copy(HERE / f, pkg / f)
    # 托盘资产 + --tray 版启动bat(仓库根目录即权威版本); ui_diag.bat 来自
    # 0925基底(随包诊断工具, PowerShell依赖为遗留现状)
    for f in TRAY_FILES:
        shutil.copy(HERE / f, pkg / f)
    shutil.copy(HERE / "启动_局域网.bat", pkg / "启动_局域网.bat")
    # 2026-10-21: 先清空基底(0925)带来的旧models再拷现役 —— 砍h10/h15后
    # 基底里的34模型会残留旧档(单纯覆盖不删除), 出厂自检模型数兜底
    fresh(pkg / "models").mkdir()
    for f in (HERE / "models").iterdir():
        shutil.copy(f, pkg / "models" / f.name)   # 1号机现役18模型(8回归+8区间+2分类器)+meta(2026-10-21砍h10/h15)


def retext_gbk(p: Path, old: str, new: str):
    """GBK bat 文本替换(_pkg_setup_2u.retext 是 utf-8 版, 启动bat现为GBK)."""
    t = p.read_bytes().decode("gbk")
    assert old in t, f"{p.name}: 未找到 {old!r}"
    p.write_bytes(t.replace(old, new).encode("gbk"))


def main():
    exe = DIST / "steam_pred" / "steam_pred.exe"
    if not exe.exists():
        print("[!] build_pkg/dist 未就绪, 先跑 PyInstaller")
        return 1
    if not (HERE / "steam_pred.ico").exists():
        print("[!] 缺 steam_pred.ico (先跑 py -3.11 _make_icon.py)")
        return 1

    # 0) 结构基底: 解压09-25包(历史升级说明/工作簿/宏/README)
    if not (BASE / "README.md").exists():
        fresh(BASE)
        with zipfile.ZipFile(BASE_ZIP) as z:
            z.extractall(BASE)
    base_dir = next(BASE.iterdir())

    # ---------- 1号机全新包(2026-10-21应用户要求改全新安装形态) ----------
    # 全新语义: 不携带任何现场运行时残留 —— 显式建空 state/history/output/
    # reports; models(现役18)+data(1号机历史CSV重训语料)仍随包, 解压即用
    fresh(P1)
    shutil.copytree(base_dir, P1)
    copy_new(P1)
    for d in ("state", "history", "output", "reports"):
        if (P1 / d).exists():
            fresh(P1 / d)
        (P1 / d).mkdir()

    # ---------- 2号机全新包 ----------
    fresh(P2)
    shutil.copytree(P1, P2)
    # 基底(0925)携带的.mimosa扫描器历史(9月遗留json)不属于部署物, 两包都清
    for pkg in (P1, P2):
        shutil.rmtree(pkg / ".mimosa", ignore_errors=True)
    shutil.copy(HERE / "config_u2.yaml", P2 / "config.yaml")
    for d in ("models", "data"):
        fresh(P2 / d)
        (P2 / d).mkdir()
    for d in ("state", "history", "output", "reports"):
        if (P2 / d).exists():
            fresh(P2 / d)
            (P2 / d).mkdir()
    retext_gbk(P2 / "启动_局域网.bat", "8050", "8051")
    ui = P2 / "ui_diag.bat"
    ui.write_bytes(ui.read_bytes().replace(
        b"set PORT=8050", b"set PORT=8051"), )

    # ---------- 自检 ----------
    import yaml
    c1 = yaml.safe_load((P1 / "config.yaml").read_text(encoding="utf-8"))
    c2 = yaml.safe_load((P2 / "config.yaml").read_text(encoding="utf-8"))
    assert (c1.get("unit_prefix", "01")) == "01"
    assert c2["unit_prefix"] == "02" and c2["paths"]["taglist"] == "taglist_u2.csv"
    assert int(c2["ui"]["port"]) == 8051
    assert len(list((P1 / "models").glob("*.txt"))) == 18, "1号机包模型数!=18(8回归+8区间+2分类器)"
    assert not list((P2 / "models").glob("*")), "2号机包models必须为空"
    for pkg in (P1, P2):   # 全新包纪律: 运行时目录必须为空
        for d in ("state", "history", "output", "reports"):
            assert (pkg / d).is_dir() and not any((pkg / d).iterdir()), \
                f"{pkg.name}/{d} 必须为空目录(全新包不带现场残留)"
    for pkg in (P1, P2):
        for f in TRAY_FILES:
            if f == "ui_diag.bat":
                continue
            assert (pkg / f).exists(), f"{pkg.name} 缺 {f}"
        bat = (pkg / "启动_局域网.bat").read_bytes().decode("gbk")
        assert "--tray" in bat, f"{pkg.name} 启动bat缺 --tray"
        assert "steam_pred.ico" in (pkg / "开机自启_安装.bat") \
            .read_bytes().decode("gbk"), "自启bat缺图标引用"
    assert "8051" in (P2 / "启动_局域网.bat").read_bytes().decode("gbk")
    bat2 = (P2 / "启动_局域网.bat").read_bytes().decode("gbk")
    assert "8050" not in bat2, "2号机bat残留8050(retext漏替换?)"
    # 冻结产物必须真支持 --tray(对抗审查R1 P2-2): 陈旧dist直接拒绝出厂.
    # mtime防线 + 解析自检(--help 不绑端口不起引擎, 安全)
    for f in ("tray.py", "live_ui.py", "units.py", "launcher.py"):
        assert exe.stat().st_mtime >= (HERE / f).stat().st_mtime, \
            f"dist陈旧: exe早于{f}, 重跑PyInstaller"
    r = subprocess.run([str(exe), "ui", "--help"], capture_output=True,
                       text=True, encoding="utf-8", errors="replace",
                       timeout=120)
    assert "--tray" in ((r.stdout or "") + (r.stderr or "")), \
        "冻结exe不认识--tray(重打包!)"
    print(f"[check] 冻结exe: ui --help 含 --tray (mtime+解析双防线通过)")
    print(f"[check] 1号机包: 模型18, --tray+ico+自启bat就位")
    print(f"[check] 2号机包: models/data空, config=02, 端口8051, 托盘资产就位")

    # ---------- zip ----------
    for pkg, z in ((P1, Z1), (P2, Z2)):
        if z.exists():
            z.unlink()
        r = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             f"Compress-Archive -Path '{pkg}' -DestinationPath '{z}' -Force"],
            capture_output=True, text=True)
        if r.returncode != 0:
            print(f"[!] zip失败: {r.stderr[:300]}")
            return 1
        print(f"部署包就绪: {z.name} ({z.stat().st_size / 1e6:.0f}MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
