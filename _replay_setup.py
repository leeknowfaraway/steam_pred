# -*- coding: utf-8 -*-
"""搭建2026-09-24坏点治理回放验证沙箱: _replay/ 下复制运行所需文件(不污染
真实output/history/state), 并生成注入坏点的回放CSV与对照组CSV.

用法: python _replay_setup.py
"""
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path("E:/QWYCNEW/data/data_raw/unit1/u1_xlsx_20260808-20260814.csv")
HERE = Path(__file__).resolve().parent
BOX = HERE / "_replay"


def main():
    if BOX.exists():
        shutil.rmtree(BOX)
    BOX.mkdir()
    for p in HERE.glob("*.py"):
        shutil.copy(p, BOX / p.name)
    for f in ("config.yaml", "taglist_u1.csv", "fast_tags.csv"):
        shutil.copy(HERE / f, BOX / f)
    shutil.copytree(HERE / "models", BOX / "models")
    shutil.copytree(HERE / "state", BOX / "state")
    (BOX / "output").mkdir()
    (BOX / "history").mkdir()

    df = pd.read_csv(SRC)
    rng = np.random.default_rng(42)
    n_inj = {}
    for tag in ("01:23TE07", "01:23TE11"):
        i, cnt = 150, 0
        while i < len(df) - 260:
            k = int(rng.integers(3, 6))     # 每~200分钟3~5个坏点
            for j in range(k):
                # 0(坏值典型)与620(满量程典型)交替, sanity量程[400,600]外
                df.loc[i + j, tag] = 0.0 if j % 2 == 0 else 620.0
            cnt += k
            i += 200
        n_inj[tag] = cnt
    df.to_csv(BOX / "replay_bad.csv", index=False)
    pd.read_csv(SRC).to_csv(BOX / "replay_clean.csv", index=False)
    print(f"沙箱就绪: {BOX}")
    print(f"注入坏点数: {n_inj} (总行数{len(df)})")


if __name__ == "__main__":
    sys.exit(main())
