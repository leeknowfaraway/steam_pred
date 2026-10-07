# -*- coding: utf-8 -*-
"""重训频率实验: 在8月8-14日测试周上模拟不同重训节奏的滚动重训前向精度.

模拟部署真实形态: 训练池 = 1月 + 8月1-7日月度(静态基线) + 测试周内已"到达"的数据
(=运行期rolling.csv的角色), 每次重训在R时刻用 <= R-15min 的数据训练(防标签泄漏),
预测 (R, R+cadence] 区间; 逐段拼接覆盖整周, 各节奏评估集完全一致, 可直接对比.
输出: reports/retrain_cadence.csv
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
# 部署形态: 月度静态导出截断到测试周前, 测试周数据扮演运行期rolling存档
pool = pd.concat([base[base.index < t0], test]).sort_index()
pool = pool[~pool.index.duplicated(keep="first")]

tag, H = "01:02TE92", [5, 10, 15]     # 主汽温: 对重训最敏感的目标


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


# 测试周特征(与训练集无关, 只算一次)
Xf = build_features(test, tag, tl, cfg)
Yf = make_labels(test, tag, H)

model_cache = {}


def get_model(R):
    if R not in model_cache:
        tt = time.time()
        model_cache[R] = train_at(R)
        print(f"  [train] R={R} ({len(model_cache)}个重训点) 用时{time.time()-tt:.0f}s", flush=True)
    return model_cache[R]


cadences = [("静态_不重训", None), ("每6天", 6), ("每3天", 3), ("每2天", 2), ("每天", 1)]
rows = []
for cname, days in cadences:
    if days is None:
        points = [t0]
    else:
        points = []
        r = t0
        while r <= t_end:
            points.append(r)
            r = r + pd.Timedelta(days=days)
    acc = {h: ([], []) for h in H}
    for i, R in enumerate(points):
        seg_end = t_end + pd.Timedelta(minutes=1) if i == len(points) - 1 else R + pd.Timedelta(days=days)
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
        pers = Xf[np.isfinite(Yf[h])]["__y_now"].values  # 参考: 基线RMSE(与节奏无关)
        rmse = float(np.sqrt(np.mean((yp - yt) ** 2)))
        rows.append(dict(cadence=cname, horizon=h, rmse=round(rmse, 3),
                         hit2c=round(float((np.abs(yp - yt) <= 2).mean()) * 100, 1),
                         n=len(yt),
                         rmse_persistence=round(float(np.sqrt(np.mean((pers - yt) ** 2))), 3)))
    r_last = [r for r in rows if r["cadence"] == cname]
    print(f"[{cname}] " + " | ".join(f"h{r['horizon']}: RMSE={r['rmse']} 命中±2℃={r['hit2c']}%" for r in r_last), flush=True)

out = pd.DataFrame(rows)
out.to_csv(Path(__file__).resolve().parent / "reports/retrain_cadence.csv", index=False, encoding="utf-8-sig")
print(f"\n总用时{time.time()-T0:.0f}s -> reports/retrain_cadence.csv")
