# -*- coding: utf-8 -*-
"""验包(09-25定稿法): zip内直读config/meta/模型清单 + exe CRC与dist对照."""
import json
import zipfile
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
DIST = HERE / "build_pkg" / "dist" / "steam_pred"
ZIPS = [HERE / "部署包_20261021_视野收敛版_1号机全新.zip",
        HERE / "部署包_20261021_视野收敛版_2号机全新.zip"]

ok = True


def check(msg, cond):
    global ok
    print(f"{'[PASS]' if cond else '[FAIL]'} {msg}")
    ok &= cond


def crc(path):
    return zlib.crc32(path.read_bytes())


for z in ZIPS:
    with zipfile.ZipFile(z) as f:
        names = f.namelist()
        root = next(n.split("/")[0] for n in names)
        get = lambda p: f.read(f"{root}/{p}")
        print(f"\n== {z.name} ==")
        import yaml
        cfg = yaml.safe_load(get("config.yaml"))
        check("config horizons=[3,5]", cfg.get("horizons") == [3, 5])
        mtxt = [n for n in names if "/models/" in n and n.endswith(".txt")]
        if mtxt:
            meta = json.loads(get("models/meta.json"))
            check("meta horizons=[3,5]", meta["horizons"] == [3, 5])
            check("blend只含h3/h5", all("_h10" not in k and "_h15" not in k
                                        for k in meta["blend_weights"]))
            check("模型txt=18且无h10/h15",
                  len(mtxt) == 18 and not any("_h10" in n or "_h15" in n for n in mtxt))
            check("分类器随包", any("over_cls" in n for n in mtxt))
        else:
            check("2号机models为空", not [n for n in names if "/models/" in n and
                                          not n.endswith("/models/")])
        check("升级说明随包", any("升级说明_20261021" in n for n in names))
        rt = [n for n in names if not n.endswith("/") and any(
            f"/{d}/" in n for d in ("state", "history", "output", "reports"))]
        check("运行时目录无文件(全新包不带残留)", not rt)
        check("无.mimosa扫描器遗留", not any(".mimosa" in n for n in names))
        exe_crc = None
        for n in names:
            if n.endswith("/steam_pred.exe"):
                exe_crc = zlib.crc32(f.read(n))
                break
        check("exe与dist同源(CRC一致)", exe_crc == crc(DIST / "steam_pred.exe"))
print("\n验包:", "全部通过" if ok else "存在失败")
raise SystemExit(0 if ok else 1)
