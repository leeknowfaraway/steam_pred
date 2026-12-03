# -*- coding: utf-8 -*-
"""训练 LightGBM 直接多视野模型: 4目标 × config视野(当前[3,5], 2026-10-21砍10/15).

数据: 1月(2026-01-01~01-31, 主训练) + 8月周(2026-08-08~08-14, 前向测试)
验证: 按时间切分, 1月后20%做早停验证; 8月周完全不参与训练, 用于跨月前向评估.
基线: persistence(用当前值当作未来值), 报告RMSE/MAE/命中率提升.
"""
import json
import os
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml

from features import build_xy
from model_io import save_booster
from units import U, unit_prefix

ROOT = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) \
    else Path(__file__).resolve().parent


def resolve_num_threads(cfg):
    """训练线程数(2026-09-12): 默认=逻辑核的一半(约50%CPU).

    LightGBM不设num_threads时默认吃满全部核 —— 部署机上重训子进程全核跑几十
    分钟, 值班机整机卡死只能强杀(强杀留混代模型目录废掉在线预测, 见README).
    config train.num_threads: 0=自动(核数/2, 向下取整至少1); >0=指定; <0=LightGBM默认全核.
    """
    v = (cfg.get("train") or {}).get("num_threads", 0)
    try:
        v = int(v)
    except (TypeError, ValueError):
        v = 0
    if v > 0:
        return v
    if v < 0:
        return None   # 不注入, LightGBM默认全核(兼容旧行为, 不推荐)
    return max(1, (os.cpu_count() or 4) // 2)


def load_config():
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    return cfg


SEG_GAP = pd.Timedelta(days=7)     # 文件内部大洞阈值: 超过则切段(长期停采/坏行)
SEG_GRID_MAX = 200_000             # 单段1分钟网格行数上限(防稀疏爆炸)


def _grid_file(d, fname):
    """单文件规整到1分钟网格: 跨度远大于行数时剔孤立坏行/按大洞切段.

    返回DataFrame(或None=放弃该文件). 三层防线:
    1) 跨度有界(max(20万行, 4倍行数)): 整文件直接reindex(密集长档不修剪);
    2) 剔"两侧邻行都>7天"的孤立坏时间戳(2106/1970年坏格);
    3) 文件内部>7天大洞(rolling跨月停采, 时间戳本身合法): 按洞切成连续段
       逐段网格化后拼接 —— 段间不插全NaN行, build_xy按时间连续性分段,
       特征/标签不会被大洞两侧互相污染; 整文件丢弃会断掉部署机重训闭环.
    """
    def _span_rows(seg):
        return int((seg.index.max() - seg.index.min()).total_seconds() // 60) + 1

    def _ok(seg):
        return _span_rows(seg) <= max(SEG_GRID_MAX, 4 * len(seg))

    if _ok(d):
        return d.reindex(pd.date_range(d.index.min(), d.index.max(), freq="1min"))
    idx = d.index.to_series()
    prev_gap = idx.diff().fillna(pd.Timedelta(days=99))
    next_gap = idx.diff().shift(-1).fillna(pd.Timedelta(days=99))
    bad = (prev_gap > SEG_GAP) & (next_gap > SEG_GAP)   # 两侧都远=孤立坏行
    if bad.any():
        print(f"[warn] {fname}: 剔除离群时间戳{int(bad.sum())}行(与邻行间距>7天)")
        d = d[~bad]
        if not len(d):
            print(f"[warn] {fname}: 剔除后无剩余数据, 放弃该文件")
            return None
        if _ok(d):
            return d.reindex(pd.date_range(d.index.min(), d.index.max(), freq="1min"))
    # 内部大洞切段(注意diff在这里是已剔坏行后的新索引)
    gaps = d.index.to_series().diff()
    bounds = [0] + [i for i in range(1, len(d)) if gaps.iloc[i] > SEG_GAP] + [len(d)]
    pieces = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        seg = d.iloc[a:b]
        if not _ok(seg):
            mx = seg.index.to_series().diff().max() if len(seg) > 1 else pd.NaT
            cells = _span_rows(seg) * max(1, len(seg.columns))
            if (pd.isna(mx) or mx <= pd.Timedelta(days=1)) \
                    and _span_rows(seg) <= 500_000 and cells <= 30_000_000:
                # 稀疏但准连续(如5分钟采样导出, 无>7天洞): 时间戳全部合法,
                # 网格化只有有界的NaN膨胀 —— 按总格子数(≤3千万)放行, 防低配
                # 部署机上与实时进程并存的训练子进程内存爆
                pieces.append(seg.reindex(
                    pd.date_range(seg.index.min(), seg.index.max(), freq="1min")))
                continue
            print(f"[warn] {fname}: 段{seg.index.min()}~{seg.index.max()}时间范围仍异常"
                  f"(网格{_span_rows(seg)}行/数据{len(seg)}行), 丢弃该段")
            continue
        pieces.append(seg.reindex(
            pd.date_range(seg.index.min(), seg.index.max(), freq="1min")))
    if not pieces:
        print(f"[warn] {fname}: 无可用连续段, 放弃该文件")
        return None
    print(f"[warn] {fname}: 检测到>7天数据空洞, 按{len(pieces)}个连续段分别网格化")
    return pd.concat(pieces) if len(pieces) > 1 else pieces[0]


def load_wide(cfg, files, required=True):
    """逐文件规整到1分钟网格后拼接(避免跨文件空档期生成大量全NaN行).

    不存在的文件跳过(部署机上可能只有rolling存档没有历史归档).
    required=False时全部缺失返回None(测试集在部署机上可缺, 前向评估降级跳过).
    """
    dfs = []
    for f in files:
        p = (ROOT / f).resolve()
        if not p.exists():
            print(f"[warn] 训练数据不存在, 跳过: {p}")
            continue
        d = pd.read_csv(p, encoding="utf-8-sig")   # sig: BOM存在则剥离, 无BOM也兼容
        if not len(d):
            print(f"[warn] 训练数据为空(仅表头/被清空), 跳过: {p}")
            continue
        # format=mixed: 兼容早期rolling.csv午夜行被省略成纯日期的遗留格式
        d["ts"] = pd.to_datetime(d["ts"], format="mixed")
        d = d.set_index("ts").sort_index()
        d = d[~d.index.duplicated(keep="first")]
        g = _grid_file(d, p.name)
        if g is None:
            continue
        # float32(2026-09-12): 6个月宽表float64约0.5GB, 与特征矩阵/LightGBM分箱
        # 叠加后在8GB部署机上换页卡死; 数值测点半精度足够(温度/压力量级)
        dfs.append(g.astype(np.float32))
    if not dfs:
        if required:
            raise FileNotFoundError("没有任何可用的训练数据文件")
        return None
    df = pd.concat(dfs) if len(dfs) > 1 else dfs[0]
    # keep="last": 文件列表里rolling/recorded回填排在末尾, 重叠时段以它为准
    # (fetch_pi回填的原始值正是要替代插值伪影; keep="first"会让历史CSV把回填盖掉)
    # sort_index: 后置文件时间段嵌套在前置文件内部时, 去重后行序非单调,
    # 而特征工程的shift/rolling是位置操作, 乱序=特征与标签静默错位
    df = df[~df.index.duplicated(keep="last")].sort_index()
    # 量程清洗(2026-09-24 M3): 与在线run_once同口径(sanity.sanitize), 历史
    # CSV/rolling里已落档的Good坏值在训练侧剔掉(越界->NaN, 行数不变); 未配置
    # sanity_ranges=无操作; 存量rolling.csv不回写, 只在训练时清洗
    from sanity import load_ranges, sanitize
    detail = {}
    n_bad = sanitize(df, load_ranges(cfg), detail)[0]
    if n_bad:
        top = sorted(detail.items(), key=lambda x: -x[1])[:8]
        print(f"[sanity] 训练数据量程清洗: {n_bad}格越界置NaN {dict(top)}")
    return df


def discover_data_archives(root=None):
    """部署包data/目录下的历史训练CSV自动纳入(u1_*.csv / recorded_*.csv, 排序稳定).

    历史数据随包部署(2026-09-07 P1-4): 部署机没有../data/data_raw目录, 此前重训
    只吃rolling(2~3天/工况覆盖窄, 温度长视野best_iter低至个位数, 与124点/1033特征
    的模型复杂度不匹配) —— 包内data/放上历史CSV(或fetch_pi --train-backfill的
    recorded回填)后, 重训=长工况覆盖+近期漂移兼得, 无需改config.
    """
    root = Path(root) if root else ROOT
    d = root / "data"
    if not d.is_dir():
        return []
    out = []
    for pat in ("u1_*.csv", "u2_*.csv", "recorded_*.csv"):
        out += [str(p.resolve()) for p in sorted(d.glob(pat))]
    return list(dict.fromkeys(out))


# 负荷分层评估(2026-09-07 P2-9): 09-06概念漂移(140~175MW深低负荷)正是被整体
# 均值掩盖的重灾区 —— "平均好看、低负荷翻车"必须显式暴露
# (LOAD_TAG按config unit_prefix解析, 见train_one_target; 此常量为1号机默认)
LOAD_TAG = "01:GENMW"
LOAD_BINS = [(0, 170), (170, 220), (220, 260), (260, float("inf"))]


def stratified_metrics(idx, y_true, y_pred, y_persist, load, model):
    """按GENMW负荷段分层评估: 返回逐段行(样本<50的段跳过).

    idx为样本时间索引; y_true/y_pred/y_persist同长数组; load为与idx对齐的负荷序列.
    """
    rows = []
    s = pd.Series(np.asarray(load, dtype=float), index=idx)
    ok = np.isfinite(y_true) & np.isfinite(y_pred) & np.isfinite(y_persist) \
        & np.isfinite(s.values)
    yt, yp, pp, sv = (np.asarray(y_true)[ok], np.asarray(y_pred)[ok],
                      np.asarray(y_persist)[ok], s.values[ok])
    for lo, hi in LOAD_BINS:
        m = (sv >= lo) & (sv < hi)
        if int(m.sum()) < 50:
            continue
        seg = f"{lo:g}~{hi:g}MW" if np.isfinite(hi) else f">{lo:g}MW"
        rows.append(dict(model=model, 负荷段=seg,
                         **{f"seg_{k}": v for k, v in eval_metrics(
                             yt[m], yp[m], pp[m]).items()}))
    return rows


def eval_metrics(y_true, y_pred, y_persist):
    m = {}
    err = y_pred - y_true
    pe = y_persist - y_true
    ok = np.isfinite(y_true) & np.isfinite(y_pred) & np.isfinite(y_persist)
    yt, yp, pp = y_true[ok], y_pred[ok], y_persist[ok]
    m["n"] = int(ok.sum())
    m["rmse"] = float(np.sqrt(np.mean((yp - yt) ** 2)))
    m["rmse_persistence"] = float(np.sqrt(np.mean((pp - yt) ** 2)))
    m["improve_pct"] = float((1 - m["rmse"] / m["rmse_persistence"]) * 100) if m["rmse_persistence"] > 0 else 0.0
    m["mae"] = float(np.mean(np.abs(yp - yt)))
    return m


def best_blend_weight(y_true, p_model, p_persist, floor=0.2):
    """验证段上最优凸组合权重 w: pred = w*model + (1-w)*persistence, 下限floor保底模型贡献.

    先剔除非有限样本: __y_now为NaN的验证行(测点间歇掉线, 标签有限但当前值
    缺席)会让NaN均值传染所有候选w, 41个e全为NaN时比较永假、恒返回初值1.0
    —— persistence安全网被静默禁用(2026-09-05实测: 8月末验证窗16.7%行有毒)."""
    ok = np.isfinite(y_true) & np.isfinite(p_model) & np.isfinite(p_persist)
    if ok.sum() < 30:
        return 1.0   # 有效样本不足: 无法估计混合, 纯模型(部署端persistence由守卫兜底)
    yt, pm, pp = y_true[ok], p_model[ok], p_persist[ok]
    best_w, best_e = 1.0, np.inf
    for w in np.linspace(0, 1, 41):
        e = np.mean((w * pm + (1 - w) * pp - yt) ** 2)
        if e < best_e:
            best_w, best_e = w, e
    return float(max(best_w, floor))


def _drop_quantile_files(mdir, name, levels):
    """删除该视野的全部quantile模型文件(缺席=实时端优雅降级为无区间口径).

    删除失败必须可见: 静默吞掉的话新主模型+旧区间文件的跨代混搭会继续存在,
    而调用方日志已宣称"已移除" —— 排障时完全无从察觉."""
    import time as _time
    for lv in (levels or []):
        f = mdir / f"{name}_p{int(round(float(lv) * 100))}.txt"
        for attempt in (1, 2):   # AV/索引器短暂锁定: 0.5s后重试一次
            try:
                f.unlink(missing_ok=True)
                break
            except OSError as e:
                if attempt == 2:
                    print(f"[warn] 区间文件删除失败(可能被AV/索引锁定, 跨代区间"
                          f"可能残留, 建议手工删除): {f} ({e})")
                else:
                    _time.sleep(0.5)


def train_one_target(key, tcfg, cfg, taglist, train_df, test_df, horizons,
                     mdir, q_targets, q_levels, results, importance,
                     blend_weights, meta_cache, strat_all):
    """训练单个目标的全部视野模型(+quantile区间模型), 原子落盘并登记指标."""
    tag = tcfg["tag"]
    # 分段构建: 多文件拼接处(数月空档)位置型shift/rolling会把前文件尾部当成
    # "N分钟前", 标签也会跨档 —— 分段后跨档行为NaN(见features.build_xy)
    X, Y = build_xy(train_df, tag, taglist, cfg, horizons)
    # 早停验证窗: 末尾2天; 数据不足2天时收缩到末尾20%(至少留出训练段,
    # 否则验证窗会吞掉全部样本, 训练集为空)
    val_rows = min(2 * 1440, max(144, int(len(train_df) * 0.2)))
    split_pos = max(0, len(train_df) - val_rows)
    split = train_df.index[split_pos]
    # 若目标在验证窗标签缺失(如压力tag不在8月85测点集), 逐日向前回退到最近
    # 一个标签有效率>=50%的窗口; 短数据(<=3天+2天)不再回退(回退会把训练集掏空),
    # index[min(...)]夹紧防止越界(rolling刚够1440行的部署机重训场景)
    floor_ts = train_df.index[min(3 * 1440, max(0, len(train_df) - 1))]
    y_last = Y[horizons[-1]]
    while split > floor_ts:
        win = y_last[(y_last.index > split) & (y_last.index <= split + pd.Timedelta(days=2))]
        if len(win) and np.isfinite(win).mean() >= 0.5:
            break
        split_pos = max(0, train_df.index.get_loc(split) - 1440)
        split = train_df.index[split_pos]
    val_mask = (X.index > split) & (X.index <= split + pd.Timedelta(days=2))
    # 测试特征(各视野共用); 无测试数据时跳过前向评估
    Xt = Yt = None
    if test_df is not None:
        Xt, Yt = build_xy(test_df, tag, taglist, cfg, horizons)
    for h in horizons:
      try:
        # 标签桥剔除: split前h分钟内的样本其标签(t+h)落在验证段前缘, 会给
        # 早停/权重选择泄露验证信息
        bridge = (X.index > split - pd.Timedelta(minutes=int(h))) & (X.index <= split)
        tr_mask = ~val_mask & ~bridge
        Xtr, Xva = X[tr_mask], X[val_mask]
        ytr, yva = Y[h][Xtr.index], Y[h][Xva.index]
        ok_tr = np.isfinite(ytr)
        ok_va = np.isfinite(yva)
        if int(ok_tr.sum()) < 200 or int(ok_va.sum()) < 50:
            raise ValueError(
                f"有效样本不足(train={int(ok_tr.sum())}, val={int(ok_va.sum())})")
        dtr = lgb.Dataset(Xtr[ok_tr], label=ytr[ok_tr])
        dva = lgb.Dataset(Xva[ok_va], label=yva[ok_va], reference=dtr)
        params = dict(cfg["train"]["params"])
        params["seed"] = 42 + h
        booster = lgb.train(
            params, dtr, num_boost_round=cfg["train"]["num_boost_round"],
            valid_sets=[dva],
            callbacks=[lgb.early_stopping(cfg["train"]["early_stopping_rounds"], verbose=False)])
        # 验证段指标
        pv = booster.predict(Xva[ok_va], num_iteration=booster.best_iteration)
        mv = eval_metrics(yva[ok_va].values, pv, Xva[ok_va]["__y_now"].values)
        # 验证段最优persistence混合权重(部署安全网)
        w_blend = best_blend_weight(yva[ok_va].values, pv, Xva[ok_va]["__y_now"].values)
        name = f"{key}_h{h}"
        row = dict(target=key, name=tcfg["name"], horizon=h,
                   best_iter=booster.best_iteration, w_blend=w_blend,
                   **{f"va_{k}": v for k, v in mv.items()})
        # 前向测试(应用混合); 无测试数据时跳过该组指标
        if test_df is not None:
            ok_t = np.isfinite(Yt[h])
            pt = booster.predict(Xt[ok_t], num_iteration=booster.best_iteration)
            pb = w_blend * pt + (1 - w_blend) * Xt[ok_t]["__y_now"].values
            mt = eval_metrics(Yt[h][ok_t].values, pb, Xt[ok_t]["__y_now"].values)
            row.update(**{f"ft_{k}": v for k, v in mt.items()})
        # 负荷段分层评估(2026-09-07 P2-9): 验证/前向都按GENMW分段复核,
        # "平均好看、低负荷翻车"显式暴露(09-06深低负荷漂移教训); 失败不影响训练
        try:
            if U(cfg, "GENMW") in train_df.columns:
                load_va = train_df[U(cfg, "GENMW")].reindex(Xva.index)[ok_va]
                pvb = w_blend * pv + (1 - w_blend) * Xva[ok_va]["__y_now"].values
                va_rows = stratified_metrics(Xva.index[ok_va], yva[ok_va].values,
                                             pvb, Xva[ok_va]["__y_now"].values,
                                             load_va.values, name)
                if va_rows:
                    strat_all.extend(va_rows)
                    print(f"{'  分层 ' + name:26s} " + " | ".join(
                        f"{r['负荷段']}(n={r['seg_n']}) RMSE{r['seg_rmse']:.2f}"
                        f"({r['seg_improve_pct']:+.0f}%)" for r in va_rows))
        except Exception as e:
            print(f"[warn] {name}: 分层评估失败(不影响训练): {e}")
        try:
            if test_df is not None and U(cfg, "GENMW") in test_df.columns:
                load_t = test_df[U(cfg, "GENMW")].reindex(Xt.index)[ok_t]
                strat_all.extend(stratified_metrics(
                    Xt.index[ok_t], Yt[h][ok_t].values, pb,
                    Xt[ok_t]["__y_now"].values, load_t.values, name + "/前向"))
        except Exception as e:
            print(f"[warn] {name}: 前向分层评估失败(不影响训练): {e}")
        # quantile区间模型(P10/P90): 报警分级用"90%置信上界", 与L2共用特征/数据.
        # 失败隔离: quantile训练/保存失败只失去区间功能, 不绑架主模型刷新;
        # 且删除该视野旧区间文件 —— 实时端按文件存在自动降级为无区间口径,
        # "缺席"比"新主模型+旧区间"的跨代混搭安全(区间不对应新模型误差分布,
        # P10≥线立即报警的分级会失准)
        q_local = {}
        if key in q_targets and q_levels:
            try:
                for lv in q_levels:
                    pq = dict(cfg["train"]["params"])
                    pq.update(objective="quantile", alpha=lv, metric="quantile")
                    pq["seed"] = 42 + h + int(lv * 100)
                    q_local[lv] = lgb.train(
                        pq, dtr, num_boost_round=cfg["train"]["num_boost_round"],
                        valid_sets=[dva],
                        callbacks=[lgb.early_stopping(cfg["train"]["early_stopping_rounds"],
                                                      verbose=False)])
            except Exception as e:
                q_local = {}
                print(f"[warn] {name}: quantile训练失败({type(e).__name__}: {e}); "
                      f"移除旧区间文件, 本视野退化为无区间模式")
                _drop_quantile_files(mdir, name, q_levels)
        # 主模型落盘(quantile训练失败也照常刷新主模型)
        save_booster(booster, mdir / f"{name}.txt", num_iteration=booster.best_iteration)
        meta_cache["n_saved"] += 1
        blend_weights[name] = w_blend
        if q_local:
            try:
                for lv, bq in q_local.items():
                    save_booster(bq, mdir / f"{name}_p{int(round(lv * 100))}.txt",
                                 num_iteration=bq.best_iteration)
            except Exception as e:
                # 保存中途失败(AV锁/磁盘): 删净该视野区间文件, 不留半新半旧对
                q_local = {}
                print(f"[warn] {name}: 区间模型保存失败({type(e).__name__}: {e}); "
                      f"移除本视野区间文件(防跨代混搭)")
                _drop_quantile_files(mdir, name, q_levels)
        results.append(row)
        imp = pd.Series(booster.feature_importance("gain"), index=X.columns)
        for t, v in imp.sort_values(ascending=False).head(40).items():
            importance.append(dict(model=name, feature=t, gain=v))
        ft_txt = (f" | 前向RMSE={row['ft_rmse']:.3f}(基线{row['ft_rmse_persistence']:.3f},"
                  f" +{row['ft_improve_pct']:.1f}%)") if "ft_rmse" in row else " | 前向: 无测试数据"
        print(f"{name:26s} it={booster.best_iteration:5d} | "
              f"验证RMSE={mv['rmse']:.3f}(基线{mv['rmse_persistence']:.3f}, +{mv['improve_pct']:.1f}%)"
              + ft_txt)
        if q_local and 0.1 in q_local and 0.9 in q_local:
            try:   # 覆盖率只是复核打印: 读盘失败(AV短暂锁定)不该撞进外层except
                preds_q = {lv: bq.predict(Xva[ok_va], num_iteration=bq.best_iteration)
                           for lv, bq in q_local.items()}
                yv = yva[ok_va].values
                cov = float(np.mean((preds_q[0.1] <= yv) & (yv <= preds_q[0.9])))
                msg = (f"{'  ' + name + ' P10/P90':26s} "
                       f"区间宽度均值={(preds_q[0.9] - preds_q[0.1]).mean():.2f} | "
                       f"验证覆盖率={cov:.0%}(名义80%)")
                # 部署端P10/P90与主预测同口径做persistence混合(predict_live),
                # 混合后区间单侧收窄 —— 用混合口径在前向段复核一次实际覆盖率
                if test_df is not None and "ft_rmse" in row:
                    yn_t = Xt[ok_t]["__y_now"].values
                    q10 = w_blend * bq_predict(mdir, name, "p10", Xt[ok_t]) \
                        + (1 - w_blend) * yn_t
                    q90 = w_blend * bq_predict(mdir, name, "p90", Xt[ok_t]) \
                        + (1 - w_blend) * yn_t
                    yv_t = Yt[h][ok_t].values
                    cov_b = float(np.mean((q10 <= yv_t) & (yv_t <= q90)))
                    msg += f" | 前向混合口径覆盖率={cov_b:.0%}"
                print(msg)
            except Exception as e:
                print(f"[warn] {name}: 区间覆盖率复核失败(不影响已落盘模型): {e}")
      except Exception as e:
        # 单视野失败(样本不足/训练异常)只跳过该视野: 已成功的视野照常生效,
        # 失败视野的旧模型与旧权重由main继承, 不许一个坏视野拖死整个目标
        print(f"[error] {key}_h{h} 训练失败({type(e).__name__}: {e}), "
              f"保留旧模型")
    # feature_cols只在"本轮该目标确有模型落盘"时更新: 全部视野失败时磁盘上是
    # 旧模型, 把列序改成新taglist会让实时端对齐机制给旧模型喂错特征
    if meta_cache["n_saved"] > 0:
        meta_cache["feature_cols"] = list(X.columns)


def bq_predict(mdir, name, suf, X):
    """读取刚落盘的quantile模型预测(load_booster走Unicode IO, 兼容中文路径)."""
    from model_io import load_booster as _lb
    return _lb(mdir / f"{name}_{suf}.txt").predict(X)


def main():
    t0 = time.time()
    cfg = load_config()
    nt = resolve_num_threads(cfg)
    if nt is not None:
        cfg["train"]["params"]["num_threads"] = nt
        print(f"[train] LightGBM线程数={nt}(默认逻辑核一半, 约50%CPU; "
              f"config train.num_threads可调, <0=恢复全核)")
    taglist = pd.read_csv(ROOT / cfg["paths"]["taglist"])
    horizons = cfg["horizons"]
    max_h = max(horizons)
    mdir = ROOT / cfg["paths"]["models_dir"]
    mdir.mkdir(exist_ok=True)
    rpt = ROOT / cfg["paths"]["reports_dir"]
    rpt.mkdir(exist_ok=True)

    train_files = list(cfg["paths"]["train_csv"])
    # 随包历史数据(2026-09-07 P1-4): 包内data/目录的CSV自动纳入(部署机没有
    # ../data/data_raw; 不带历史重训=只吃rolling的窄工况覆盖), 排在config清单
    # 之后rolling之前 —— load_wide按keep="last"去重, 重叠时段后读文件为准
    known = {str((ROOT / f).resolve()) for f in train_files}
    for p in discover_data_archives():
        if p not in known:
            train_files.append(p)
            print(f"[data] 纳入随包历史数据: {Path(p).name}")
    # 运行期滚动存档(实时程序逐分钟追加)存在且足够长则自动纳入, 实现"定期重训"闭环
    rolling = Path(os.environ.get("STEAM_PRED_ROLLING", ROOT / "history" / "rolling.csv"))
    if rolling.exists():
        r = pd.read_csv(rolling, usecols=["ts"], encoding="utf-8-sig")
        if len(r) >= 1440:
            train_files.append(str(rolling))
            print(f"[rolling] 纳入运行期滚动数据: {len(r)}行")
    train_df = load_wide(cfg, train_files)
    # 测试集缺失时降级: 部署机上往往只有rolling存档, 不能因缺历史测试文件而拒绝重训
    test_df = load_wide(cfg, cfg["paths"]["test_csv"], required=False)
    if test_df is not None and len(test_df) == 0:
        test_df = None
    if test_df is not None:
        # 防泄漏: 只剔除测试窗本身与其前max_h分钟(标签前瞻会伸进测试窗)的样本;
        # 测试期之后的数据(运行期rolling)必须保留 —— 那是重训闭环的数据来源,
        # 整体截断到测试开始之前会把rolling全删光, 重训等于空转
        leak_lo = test_df.index.min() - pd.Timedelta(minutes=max_h)
        dropped = (train_df.index >= leak_lo) & (train_df.index <= test_df.index.max())
        if dropped.any():
            print(f"[leak] 剔除测试窗及其前{max_h}分钟样本: {int(dropped.sum())}行"
                  f"({train_df.index[dropped].min()} ~ {train_df.index[dropped].max()})")
            train_df = train_df[~dropped]
        # 测试期之后的rolling数据保留(重训闭环数据来源), 但前向指标从此不再是
        # 纯"跨月前向"口径 —— 打标提醒, 防止读者把ft_*当无泄漏泛化估计采信
        if (train_df.index > test_df.index.max()).any():
            print("[note] 训练集含测试期之后的数据(rolling闭环): ft_*前向指标"
                  "含同期信息, 仅作参考")
    if test_df is not None:
        print(f"train: {train_df.shape} {train_df.index.min()} -> {train_df.index.max()}")
        print(f"test : {test_df.shape} {test_df.index.min()} -> {test_df.index.max()}")
    else:
        print(f"train: {train_df.shape} {train_df.index.min()} -> {train_df.index.max()}")
        print("test : 无可用测试数据(部署机仅有rolling), 跳过前向评估, 只输出验证段指标")
    if len(train_df) < 300:
        raise SystemExit(f"训练数据不足({len(train_df)}行<300), 放弃本次重训(旧模型保留)")

    # 缺列补齐(两个来源tag集基本一致)
    all_tags = set(taglist["tag"])
    for d in ([train_df] if test_df is None else [train_df, test_df]):
        for t in all_tags - set(d.columns):
            d[t] = np.nan
    # 不确定性区间: 给配置的目标(默认两个汽温)额外训练quantile模型
    qcfg = (cfg["train"].get("quantiles") or {})
    q_targets = set(qcfg.get("targets", []))
    q_levels = list(qcfg.get("levels", []))
    results, importance, blend_weights = [], [], {}
    strat_all = []   # 负荷段分层指标(2026-09-07): 防低负荷翻车被均值掩盖
    meta_cache = {"feature_cols": [], "n_saved": 0}   # n_saved>0才写feature_cols(与落盘模型同源)
    # 旧meta: 部分目标/视野失败时旧模型文件保留, 权重必须继承, 否则实时端
    # self.w.get(name, 1.0)退化成纯模型输出失去persistence安全网; 全轮零成功时
    # feature_cols/train_range也继承旧值(磁盘模型没变, 元数据不能谎报)
    old_meta = {}
    if (mdir / "meta.json").exists():
        try:
            old_meta = json.loads((mdir / "meta.json").read_text(encoding="utf-8"))
        except Exception:
            old_meta = {}
    old_w = old_meta.get("blend_weights", {}) or {}

    for key, tcfg in cfg["targets"].items():
        try:
            train_one_target(key, tcfg, cfg, taglist, train_df, test_df, horizons,
                             mdir, q_targets, q_levels, results, importance,
                             blend_weights, meta_cache, strat_all)
        except Exception as e:
            # 单目标坏数据(标签全NaN等)不能拖死整体重训: 记录后继续, 旧模型保留
            print(f"[error] {key} 训练失败({type(e).__name__}: {e}), 保留旧模型")
        # 该目标失败的视野: 旧模型文件未被覆盖, 权重从旧meta继承(与新模型配对)
        for h in horizons:
            name = f"{key}_h{h}"
            if name not in blend_weights and name in old_w:
                blend_weights[name] = old_w[name]
                print(f"[keep] {name}: 本轮未训练, 沿用旧模型与旧混合权重")

    res = pd.DataFrame(results)
    if len(res):
        res.to_csv(rpt / "train_metrics.csv", index=False, encoding="utf-8-sig")
    if len(strat_all):
        pd.DataFrame(strat_all).to_csv(rpt / "stratified_metrics.csv",
                                       index=False, encoding="utf-8-sig")
        print(f"[strat] 负荷段分层指标 -> reports/stratified_metrics.csv"
              f"({len(strat_all)}行; 低负荷段劣化会在这里显形, 整体均值会掩盖它)")
    pd.DataFrame(importance).to_csv(rpt / "feature_importance.csv", index=False, encoding="utf-8-sig")
    # 保存特征列序(实时预测必须一致)与混合权重; meta.json原子写: 写一半截断会让
    # 实时端LivePredictor启动时json.loads直接失败
    n_saved = meta_cache["n_saved"]
    feature_cols = meta_cache["feature_cols"] or old_meta.get("feature_cols") or []
    train_range = ([str(train_df.index.min()), str(train_df.index.max())]
                   if n_saved else old_meta.get("train_range"))
    if n_saved == 0:
        print("[warn] 本轮0个模型训练成功, meta的feature_cols/train_range沿用旧值"
              "(磁盘模型未变, 新taglist需修好失败原因后重训才生效)")
    meta = {"targets": {k: v["tag"] for k, v in cfg["targets"].items()},
            "horizons": horizons,
            "feature_cols": feature_cols,
            "blend_weights": blend_weights,
            "train_range": train_range,
            "test_range": ([str(test_df.index.min()), str(test_df.index.max())]
                           if test_df is not None else None)}
    from model_io import write_text_atomic
    write_text_atomic(mdir / "meta.json", json.dumps(meta, ensure_ascii=False))
    # 越线分类器随批重训(2026-09-18): 与回归模型同生命周期, 自动重训闭环不漏它;
    # 单目标失败保留旧模型; 阈值用calibrate_threshold重标定(训练段, 误报<=4次/天
    # 预算+防退化约束, 与离线门禁同规则), 标定无可行解时沿用旧阈值 —— 概率语义
    # 随代际漂移时阈值跟着动, 不让"固定阈值+漂移概率"悄悄变成另一个灵敏度
    if (cfg.get("over_cls") or {}).get("train_enabled", True):
        try:
            import over_cls as oc
            _st = oc.short_tags(unit_prefix(cfg))   # 短名重命名表随机号
            short = train_df.rename(columns={v: k for k, v in _st.items()})
            have = [c for c in _st if c in short.columns]
            print(f"\n[over_cls] 分类器重训: 特征源列{len(have)}/{len(_st)}, "
                  f"{len(short)}分钟")
            old_cls_meta = {}
            jf = mdir / "over_cls.json"
            if jf.exists():
                try:
                    old_cls_meta = json.loads(jf.read_text(encoding="utf-8"))
                except Exception:
                    old_cls_meta = {}
            for key in ("reheat", "main"):
                tcol = oc.TARGET_COLS[key]
                if tcol not in short.columns or short[tcol].notna().sum() < 20000:
                    print(f"[over_cls] {key}: 目标列数据不足, 保留旧模型")
                    continue
                try:
                    vs = short.index[int(len(short) * 0.8)]   # 内部早停切分(时间序)
                    r = oc.train(short, key, vs)
                    p = pd.Series(r["booster"].predict(r["Xy"]), index=r["Xy"].index)
                    thr, st = oc.calibrate_threshold(short[tcol], p)
                    if thr is None:
                        thr = float((old_cls_meta.get(key) or {}).get("threshold", (
                            cfg["over_cls"].get("thresholds") or {}).get(key, 0.8)))
                        print(f"[over_cls] {key}: 阈值标定无可行解, 沿用{thr}")
                    oc.save_with_meta(
                        r["booster"], mdir, key, thr,
                        int(cfg["over_cls"].get("horizon_min", 15)),
                        r["valid_metrics"])
                    msg = f"[over_cls] {key}: {r['valid_metrics']}"
                    if st is not None:
                        msg += (f", 阈值{thr}(recall{st['recall']:.2f}/提前量"
                                f"{st['lead_med']:.0f}min/误报{st['false_day']:.1f}次每天)")
                    print(msg)
                except Exception as e:
                    print(f"[over_cls] {key} 训练失败({type(e).__name__}: {e}), 保留旧模型")
        except Exception as e:
            print(f"[over_cls] 分类器重训整体失败({e}), 保留旧模型")
    print(f"\n完成, 用时{time.time()-t0:.0f}s -> {mdir}")
    if len(res):
        cols = ["target", "horizon", "va_rmse", "va_improve_pct"]
        if "ft_rmse" in res.columns:
            cols += ["ft_rmse", "ft_improve_pct"]
        print(res[cols].to_string(index=False))


if __name__ == "__main__":
    main()
