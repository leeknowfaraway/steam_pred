# -*- coding: utf-8 -*-
"""组装部署包_20261007_两号机版: 同一次PyInstaller产物, 出两个安装包.

  1号机升级包: config.yaml=1号机(与09-25语义一致), models=现役34模型,
               data=1号机历史CSV —— 现有1号机现场机可原位升级(可选, 不强制).
  2号机全新包: config.yaml=2号机(unit_prefix=02/端口8051/142点清单),
               models=空(等待首训), data=空(等backfill_6m.exe回取),
               bat/ui_diag端口改8051 —— 防止U1模型/U1数据误入2号机.

用法: python _pkg_setup_2u.py   (须先完成 PyInstaller: build_pkg/dist 就绪)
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

P1 = HERE / "部署包_20261007_两号机版_1号机升级"
P2 = HERE / "部署包_20261007_两号机版_2号机全新"
Z1 = P1.with_suffix(".zip")
Z2 = P2.with_suffix(".zip")

NOTE = """================================================================
部署包_20261007_两号机版 (2026-10-07)
================================================================
本次为"两号机版": 同一套代码支持1号机/2号机, 机号由config.yaml顶层的
unit_prefix决定(01=1号机, 02=2号机), 测点名/锚点/量程/杠杆/清单全部
随前缀生成, 代码不再写死机号.

本目录是哪个机号, 看config.yaml第一屏:
  unit_prefix: "01"  -> 1号机 (本包默认, 与09-25全功能合并版语义一致)
  unit_prefix: "02"  -> 2号机 (config_u2.yaml派生: 端口8051/142点清单/
                              快层fast_tags_u2.csv/回取文件recorded_02_*)

【1号机升级包】(部署包_20261007_两号机版_1号机升级.zip)
  与09-25包升级方式完全一致: 停服务 -> 整目录替换(保留现场已有的
  state/history/output可搬回) -> 管理员运行启动_局域网.bat.
  行为变化: 无(阈值/模型/清单同源沿用). 可升可不升 —— 09-25现装包继续
  跑没问题; 建议与2号机部署同窗口升级, 两台机代码代际一致便于维护.

【2号机全新包】(部署包_20261007_两号机版_2号机全新.zip)
  models/和data/故意为空: 2号机首装无模型无历史, 带1号机的会张冠李戴.
  装机顺序(缺一不可):
    1) 解压到独立目录(如D:\\steam_pred_u2, 不要与1号机共用目录)
    2) backfill_6m.exe --dry-run      # 看AF SDK DLL状态与142点计划
    3) backfill_6m.exe                # 六个月回取, 数小时~1天, 断点续取
    4) 双击steam_pred.exe(或启动_局域网.bat) -> 引擎等待首训,
       未训过会立即自动触发首训(吃data/recorded_02_*.csv全部历史)
    5) 首训完成(约1~4小时)后曲线/报警/日报逐步就位
  端口8051(同机与1号机双实例防冲突); 防火墙规则steam_pred_web_8051.
  【待现场核对】sanity量程表/报警线545/advisor杠杆/precursor阈值均沿用
  1号机口径(同模板机组推定一致), 2号机数据落地后按1号机同流程复核.

【两号机共用的代码改动】
  - 新增units.py: 机号前缀助手(全代码禁止再写死"01:xxx")
  - fetch_pi/backfill_6m取数程序: 回取文件名/快层清单/过滤全部随机号
  - LivePredictor: models/meta.json缺失时引擎等待首训(此前会崩, 全新
    部署必须先手工train) —— 2号机首装路径的前提
  - ui.port可写进config(此前只认命令行)
  - 1号机回归: 全量测试套件通过, 默认前缀01行为与09-25一致
================================================================
"""


def fresh(p: Path):
    if p.exists():
        shutil.rmtree(p)
    return p


def copy_new(pkg: Path):
    """新exe+_internal+双机号资产(两包共用)."""
    shutil.copy(DIST / "steam_pred" / "steam_pred.exe", pkg / "steam_pred.exe")
    shutil.copy(DIST / "steam_pred" / "backfill_6m.exe", pkg / "backfill_6m.exe")
    shutil.rmtree(pkg / "_internal")
    shutil.copytree(DIST / "steam_pred" / "_internal", pkg / "_internal")
    for f in ("config.yaml", "config_u2.yaml", "taglist_u1.csv", "taglist_u2.csv",
              "fast_tags.csv", "fast_tags_u2.csv", "README.md",
              "升级说明_20261007_两号机版.txt"):
        shutil.copy(HERE / f, pkg / f)
    (pkg / "models").mkdir(exist_ok=True)
    for f in (HERE / "models").iterdir():
        shutil.copy(f, pkg / "models" / f.name)   # 1号机现役34模型+meta+cls


def retext(p: Path, old: str, new: str):
    t = p.read_text(encoding="utf-8")
    assert old in t, f"{p.name}: 未找到 {old!r}"
    p.write_text(t.replace(old, new), encoding="utf-8")


def main():
    exe = DIST / "steam_pred" / "steam_pred.exe"
    if not exe.exists():
        print("[!] build_pkg/dist 未就绪, 先跑 PyInstaller")
        return 1

    # 0) 结构基底: 解压09-25包(拿历史升级说明/工作簿/bat/宏/README)
    if not (BASE / "README.md").exists():
        fresh(BASE)
        with zipfile.ZipFile(BASE_ZIP) as z:
            z.extractall(BASE)
    base_dir = next(BASE.iterdir())   # 部署包_20260925_全功能合并版/

    note = HERE / "升级说明_20261007_两号机版.txt"
    note.write_text(NOTE, encoding="utf-8")

    # ---------- 1号机升级包 ----------
    fresh(P1)
    shutil.copytree(base_dir, P1)
    copy_new(P1)

    # ---------- 2号机全新包 ----------
    fresh(P2)
    shutil.copytree(P1, P2)
    # config.yaml整体替换为2号机版(config_u2.yaml同时保留作参照)
    shutil.copy(HERE / "config_u2.yaml", P2 / "config.yaml")
    # models/data清空(1号机模型/历史不得进2号机)
    for d in ("models", "data"):
        fresh(P2 / d)
        (P2 / d).mkdir()
    # 工作目录遗留(state/history/output/reports)清空
    for d in ("state", "history", "output", "reports"):
        if (P2 / d).exists():
            fresh(P2 / d)
            (P2 / d).mkdir()
    # bat端口 8050 -> 8051
    retext(P2 / "启动_局域网.bat", "8050", "8051")
    retext(P2 / "ui_diag.bat", "set PORT=8050", "set PORT=8051")

    # ---------- 自检 ----------
    import yaml
    c1 = yaml.safe_load((P1 / "config.yaml").read_text(encoding="utf-8"))
    c2 = yaml.safe_load((P2 / "config.yaml").read_text(encoding="utf-8"))
    assert (c1.get("unit_prefix", "01")) == "01"
    assert c2["unit_prefix"] == "02" and c2["paths"]["taglist"] == "taglist_u2.csv"
    assert int(c2["ui"]["port"]) == 8051
    n1 = sum(1 for ln in (P1 / "config.yaml").read_text(encoding="utf-8").splitlines()
             if ln.startswith('  "01:') and "[" in ln)
    n2 = sum(1 for ln in (P2 / "config.yaml").read_text(encoding="utf-8").splitlines()
             if ln.startswith('  "02:') and "[" in ln)
    assert n1 == 20, f"1号机量程条目{n1}!=20"
    assert n2 == 20, f"2号机量程条目{n2}!=20"
    assert len(list((P1 / "models").glob("*.txt"))) == 34, "1号机包模型数!=34"
    assert not list((P2 / "models").glob("*")), "2号机包models必须为空"
    assert not list((P2 / "data").glob("*")), "2号机包data必须为空"
    tl2 = (P2 / "taglist_u2.csv").read_text(encoding="utf-8-sig").splitlines()
    assert len(tl2) == 143, f"taglist_u2行数{len(tl2)}!=143(142点+表头)"
    assert "8051" in (P2 / "启动_局域网.bat").read_text(encoding="utf-8", errors="replace")
    print(f"[check] 1号机包: 量程{n1}, 模型34, config=01")
    print(f"[check] 2号机包: 量程{n2}, models/data空, config=02, 端口8051")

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
