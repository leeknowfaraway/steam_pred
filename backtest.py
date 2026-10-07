# -*- coding: utf-8 -*-
"""回测评估(两种部署场景), 生成 reports/backtest_report.csv 与逐时刻预测明细.

场景A 跨期基线模型: 训练=1月+8月初(基线模型, 即交付的静态模型), 测试=8月周全部.
场景B 同源滚动重训: 训练=测试段起始前65%同源数据, 测试=后35% -- 模拟部署中
        "每周用最近PI数据重训" 的推荐运维方式(注意: 场景B的测试段短, 指标仅作参考).
两场景均报告: RMSE / persistence基线RMSE / 提升% / MAE / ±2℃(±0.3MPa)命中率.
"""
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml

from features import build_xy
from model_io import load_booster
from train import load_config, load_wide, best_blend_weight, eval_metrics

ROOT = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) \
    else Path(__file__).resolve().parent
TOL = {"temp": 2.0, "press": 0.3}   # 命中阈值: 温度±2℃, 压力±0.3MPa


def hit_rate(y_true, y_pred, tol):
    ok = np.isfinite(y_true) & np.isfinite(y_pred)
    return float((np.abs(y_pred[ok] - y_true[ok]) <= tol).mean()), int(ok.sum())


def run_scenario(key, tag, cfg, taglist, test_df, h, scenario):
    params = dict(cfg["train"]["params"])
    params["seed"] = 42 + h
    # 特征与标签分段构建(测试CSV单一连续, 分段是无操作; 多文件拼接时防跨档污染)
    Xs, Ys_all = build_xy(test_df, tag, taglist, cfg, cfg["horizons"])
    Ys = {h: Ys_all[h] for h in [h]}
    if scenario == "A":
        model_file = ROOT / "models" / f"{key}_h{h}.txt"
        if not model_file.exists():
            return None
        booster = load_booster(model_file)
        # 特征列对齐到模型训练时的列序(模型与当前taglist不一致的过渡期:
        # 列数不符会抛错, 列数恰好相同则静默错位)
        try:
            fc = json.loads((ROOT / "models" / "meta.json").read_text(encoding="utf-8")) \
                .get("feature_cols")
        except Exception:
            fc = None
        if fc:
            Xs = Xs.reindex(columns=fc)
    else:
        okS = np.isfinite(Ys[h])
        cut = test_df.index[int(len(test_df) * 0.65)]
        # cut前h分钟样本的标签落在cut后评估段: 剔除, 防止训练标签窥视评估段
        pre = (Xs.index <= cut - pd.Timedelta(minutes=h)) & okS
        # 三段划分: cut前60%训练 + cut前尾部12h早停验证 + cut后35%独立评估.
        # 早停验证不能与最终评估段重合(在评估段上选best_iteration再报同段指标
        # 是系统性乐观), 混合权重在早停验证段估计(与train.py部署口径一致)
        pre_times = Xs.index[pre]
        if len(pre_times) == 0:
            return None   # 该tag在cut前无有效标签(缺列/坏点): 跳过, 不拖垮整场回测
        val_start = pre_times[max(0, len(pre_times) - 720)]
        # 训练段与早停验证段之间的标签桥剔除(与train.py同口径)
        tr_mask = pre & (Xs.index < val_start - pd.Timedelta(minutes=h))
        dtr = lgb.Dataset(Xs[tr_mask], label=Ys[h][tr_mask])
        dva_mask = pre & (Xs.index >= val_start)
        dva = lgb.Dataset(Xs[dva_mask], label=Ys[h][dva_mask], reference=dtr)
        # 最小样本护栏(与train.py同口径): 短测试段/坏段会让训练集为空,
        # 空Dataset抛异常击穿整场回测
        if int(tr_mask.sum()) < 200 or int(dva_mask.sum()) < 50:
            return None
        booster = lgb.train(params, dtr, cfg["train"]["num_boost_round"], valid_sets=[dva],
                            callbacks=[lgb.early_stopping(cfg["train"]["early_stopping_rounds"], verbose=False)])
    Xt = Xs
    if scenario == "A":
        mask = np.isfinite(Ys[h])
    else:
        mask = (Xt.index > test_df.index[int(len(test_df) * 0.65)]) & np.isfinite(Ys[h])
    p = booster.predict(Xt[mask], num_iteration=booster.best_iteration or -1)
    y = Ys[h][mask].values
    pers = Xt[mask]["__y_now"].values
    if scenario == "B":
        # 与部署同口径: 权重在早停验证段(cut前尾部)估计, 不碰评估段
        p_va = booster.predict(Xs[dva_mask], num_iteration=booster.best_iteration or -1)
        w = best_blend_weight(Ys[h][dva_mask].values, p_va, Xs[dva_mask]["__y_now"].values)
    else:
        try:
            w = json.loads((ROOT / "models" / "meta.json").read_text(encoding="utf-8")) \
                ["blend_weights"].get(f"{key}_h{h}", 1.0)
        except Exception:
            w = 1.0   # meta缺失/损坏: 与部署端self.w.get(name,1.0)同口径兜底
    pb = w * p + (1 - w) * pers
    m = eval_metrics(y, pb, pers)
    tol = TOL["press"] if "press" in key else TOL["temp"]
    hit, n = hit_rate(y, pb, tol)
    m.update(hit=hit, w_blend=w, scenario=scenario, target=key, horizon=h)
    return m, pd.DataFrame({"ts": Xt.index[mask], "y_true": y, "y_pred": pb,
                            "y_persist": pers, "err": pb - y})


def main():
    cfg = load_config()
    taglist = pd.read_csv(ROOT / cfg["paths"]["taglist"])
    test_df = load_wide(cfg, cfg["paths"]["test_csv"])
    all_tags = set(taglist["tag"])
    for t in all_tags - set(test_df.columns):
        test_df[t] = np.nan

    rows, details = [], []
    for key, tcfg in cfg["targets"].items():
        for h in cfg["horizons"]:
            for sc in ("A", "B"):
                # 单场景失败(样本不足/单视野异常)只跳过该格: 不让一个坏组合
                # 丢掉整场已算好的结果
                try:
                    r = run_scenario(key, tcfg["tag"], cfg, taglist, test_df, h, sc)
                except Exception as e:
                    print(f"[{sc}] {key}_h{h:02d}: 回测失败({type(e).__name__}: {e}), 跳过")
                    continue
                if r is None:
                    continue
                m, det = r
                m["name"] = tcfg["name"]
                rows.append(m)
                det["target"], det["horizon"], det["scenario"] = key, h, sc
                details.append(det)
                print(f"[{sc}] {key}_h{h:02d}: RMSE={m['rmse']:.3f} 基线={m['rmse_persistence']:.3f} "
                      f"({m['improve_pct']:+.1f}%) MAE={m['mae']:.3f} 命中±{TOL['press'] if 'press' in key else TOL['temp']}={m['hit']*100:.1f}% "
                      f"n={m['n']} w={m['w_blend']:.2f}")

    rpt = ROOT / cfg["paths"]["reports_dir"]
    cols = ["scenario", "target", "name", "horizon", "rmse", "rmse_persistence",
            "improve_pct", "mae", "hit", "w_blend", "n"]
    pd.DataFrame(rows)[cols].to_csv(rpt / "backtest_report.csv", index=False, encoding="utf-8-sig")
    pd.concat(details).to_csv(rpt / "backtest_detail.csv", index=False, encoding="utf-8-sig")
    print(f"\n-> {rpt/'backtest_report.csv'}")


if __name__ == "__main__":
    main()
