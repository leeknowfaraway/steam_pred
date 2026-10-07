# -*- coding: utf-8 -*-
"""各因素对预测目标的影响占比评估: 把LightGBM gain重要度聚合回测点与领域分组.

用法:
  python report_drivers.py                          # 默认评估 主汽温+再热汽温
  python report_drivers.py main_steam_temp          # 只看主汽温
  python report_drivers.py main_steam_press drum_press

输出(reports/):
  drivers_{key}.csv            测点级: 每视野gain + 平均占比(从大到小, 含累计占比)
  drivers_{key}_by_group.csv   分组级: 领域分组占比(从大到小)

口径说明:
  - gain = 该特征在所有树中带来的平方误差下降总量, 占比=单测点(或分组)gain/全部特征gain;
    反映"模型靠什么做决策", 是相关性度量而非因果结论.
  - 目标自身历史(__y_*)单列一组"目标自身惯性"; __tod_*为日内时钟; __y_now为当前值先验.
  - 特征名在训练时把tag中的":"替换为"_"(LightGBM限制), 这里映射回原始tag.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from model_io import load_booster

ROOT = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) \
    else Path(__file__).resolve().parent


def sanitize(t: str) -> str:
    return t.replace(":", "_").replace("[", "_").replace("]", "_").replace(",", "_")


def feature_to_tag_map(taglist: pd.DataFrame):
    """构建 特征名前缀 -> (tag, 名称, 分组) 映射(长tag优先, 避免前缀误匹配)."""
    m = {}
    for _, r in taglist.iterrows():
        m[sanitize(str(r["tag"]))] = (r["tag"], r["name"], r["grp"])
    return m


def classify(fname: str, prefmap: dict):
    """特征名 -> (tag, 名称, 分组). __y_*/__tod_*归为特殊组."""
    if fname == "__y_now":
        return ("__y_now", "目标当前值", "目标自身惯性")
    if fname.startswith("__y_"):
        return (fname.split("_lag")[0].split("_d")[0].split("_rm")[0].split("_rs")[0]
                or "__y", "目标自身历史", "目标自身惯性")
    if fname.startswith("__tod_"):
        return ("__tod", "日内时钟(负荷模式)", "日内时钟")
    for pref in sorted(prefmap, key=len, reverse=True):
        if fname == pref or fname.startswith(pref + "_"):
            return prefmap[pref]
    return (fname, "?", "其他")


def evaluate(cfg, key):
    taglist = pd.read_csv(ROOT / cfg["paths"]["taglist"])
    prefmap = feature_to_tag_map(taglist)
    mdir = ROOT / cfg["paths"]["models_dir"]
    horizons = cfg["horizons"]
    tname = cfg["targets"][key]["name"]

    rows = {}
    for h in horizons:
        name = f"{key}_h{h}"
        f = mdir / f"{name}.txt"
        if not f.exists():
            print(f"[skip] 模型不存在: {name}")
            continue
        b = load_booster(f)
        gain = b.feature_importance("gain")
        total = gain.sum()
        if total <= 0:
            continue
        for fname, g in zip(b.feature_name(), gain):
            tag, desc, grp = classify(fname, prefmap)
            r = rows.setdefault((tag, desc, grp), {})
            r[f"h{h}"] = r.get(f"h{h}", 0.0) + float(g)
    if not rows:
        print(f"[error] {key}: 没有任何可聚合的重要度")
        return

    df = pd.DataFrame([dict(tag=t, name=d, grp=g, **v) for (t, d, g), v in rows.items()])
    for h in horizons:
        c = f"h{h}"
        if c not in df.columns:
            df[c] = 0.0
    df["gain_avg"] = df[[f"h{h}" for h in horizons]].mean(axis=1)
    df = df.sort_values("gain_avg", ascending=False).reset_index(drop=True)
    tot = df["gain_avg"].sum()
    df["占比%"] = (df["gain_avg"] / tot * 100).round(2)
    df["累计%"] = df["占比%"].cumsum().round(1)
    df = df[["tag", "name", "grp"] + [f"h{h}" for h in horizons] + ["gain_avg", "占比%", "累计%"]]

    rpt = ROOT / cfg["paths"]["reports_dir"]
    rpt.mkdir(exist_ok=True)
    out1 = rpt / f"drivers_{key}.csv"
    df.to_csv(out1, index=False, encoding="utf-8-sig")

    g = df.groupby("grp")["占比%"].sum().sort_values(ascending=False).reset_index()
    g.columns = ["分组", "占比%"]
    g["累计%"] = g["占比%"].cumsum().round(1)
    g.to_csv(rpt / f"drivers_{key}_by_group.csv", index=False, encoding="utf-8-sig")

    print(f"\n===== {tname}({key}) 影响占比(按3个视野平均gain, 从大到小) =====")
    print(g.to_string(index=False))
    print(f"\nTop15 测点:")
    top = df.head(15)[["tag", "name", "grp", "占比%", "累计%"]]
    print(top.to_string(index=False))
    print(f"-> {out1}")


def main():
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    keys = sys.argv[1:] or ["main_steam_temp", "reheat_steam_temp"]
    for key in keys:
        if key not in cfg["targets"]:
            print(f"[error] 未知目标: {key}, 可选: {list(cfg['targets'])}")
            continue
        evaluate(cfg, key)


if __name__ == "__main__":
    main()
