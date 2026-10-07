# -*- coding: utf-8 -*-
"""重训频率实验(扩展): 更短间隔(每天/12小时/6小时)对主汽温前向精度的影响.
设计与 exp_cadence.py 相同(时间前向、防泄漏、各节奏评估集一致), 输出 reports/retrain_cadence2.csv
"""
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from features import build_features, make_labels
from train import load_config, load_wide

T0 = time.time()
cfg = load_config()
tl = pd.read_csv(Path(__file__).resolve().parent / "taglist_u1.csv")

base = load_wide(cfg, cfg["paths"]["train_csv"])
test = load_wide(cfg, cfg["paths"]["test_csv"])
alltags = set(tl["tag"])
for d in (base, test):
    for t in alltags - set(d.columns):
        d[t] = np.nan
t0, t_end = test.index.min(), test.index.max()
pool = pd.concat([base[base.index < t0], test]).sort_index()
pool = pool[~pool.index.duplicated(keep="first")]

tag, H = "01:02TE92", [5, 10, 15]


def train_at(R):
    cut = R - pd.Timedelta(minutes=15)
    tr = pool[pool.index <= cut]
    X = build_features(tr, tag, tl, cfg)
    Y = make_labels(tr, tag, H)
    y15 = Y[15]
    split = tr.index[max(0, len(tr) - 2 * 1440)]
    while split > tr.index[3 * 1440]:
        win = y15[(y15.index > split) & (y15.index <= split + pd.Timedelta(days=2))]
        if len(win) and np.isfinite(win).mean() >= 0.5:
            break
        split = tr.index[tr.index.get_loc(split) - 1440]
    vmask = (X.index > split) & (X.index <= split + pd.Timedelta(days=2))
    Xtr, Xva = X[~vmask], X[vmask]
    models = {}
    for h in H:
        ytr, yva = Y[h][Xtr.index], Y[h][Xva.index]
        ok1, ok2 = np.isfinite(ytr), np.isfinite(yva)
        d1 = lgb.Dataset(Xtr[ok1], label=ytr[ok1])
        d2 = lgb.Dataset(Xva[ok2], label=yva[ok2], reference=d1)
        p = dict(cfg["train"]["params"])
        p["seed"] = 42 + h
        b = lgb.train(p, d1, cfg["train"]["num_boost_round"], valid_sets=[d2],
                      callbacks=[lgb.early_stopping(cfg["train"]["early_stopping_rounds"], verbose=False)])
        models[h] = b
    return models


Xf = build_features(test, tag, tl, cfg)
Yf = make_labels(test, tag, H)
model_cache = {}


def get_model(R):
    if R not in model_cache:
        tt = time.time()
        model_cache[R] = train_at(R)
        print(f"  [train] R={R} 用时{time.time()-tt:.0f}s", flush=True)
    return model_cache[R]


cadences = [("每天", 24), ("每12小时", 12), ("每6小时", 6)]
rows = []
for cname, hrs in cadences:
    points = []
    r = t0
    while r <= t_end:
        points.append(r)
        r = r + pd.Timedelta(hours=hrs)
    acc = {h: ([], []) for h in H}
    for i, R in enumerate(points):
        seg_end = t_end + pd.Timedelta(minutes=1) if i == len(points) - 1 else R + pd.Timedelta(hours=hrs)
        models = get_model(R)
        m = (test.index >= R) & (test.index < seg_end)
        for h in H:
            ok = m & np.isfinite(Yf[h])
            p = models[h].predict(Xf[ok], num_iteration=models[h].best_iteration or -1)
            acc[h][0].append(Yf[h][ok].values)
            acc[h][1].append(p)
    for h in H:
        yt = np.concatenate(acc[h][0])
        yp = np.concatenate(acc[h][1])
        rmse = float(np.sqrt(np.mean((yp - yt) ** 2)))
        rows.append(dict(cadence=cname, horizon=h, rmse=round(rmse, 3),
                         hit2c=round(float((np.abs(yp - yt) <= 2).mean()) * 100, 1), n=len(yt)))
    r_last = [r for r in rows if r["cadence"] == cname]
    print(f"[{cname}] " + " | ".join(f"h{r['horizon']}: RMSE={r['rmse']} 命中={r['hit2c']}%" for r in r_last), flush=True)

pd.DataFrame(rows).to_csv(Path(__file__).resolve().parent / "reports/retrain_cadence2.csv", index=False, encoding="utf-8-sig")
print(f"\n总用时{time.time()-T0:.0f}s -> reports/retrain_cadence2.csv")
