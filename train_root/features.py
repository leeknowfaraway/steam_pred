# -*- coding: utf-8 -*-
"""特征工程(训练与实时共用): 输入按分钟索引的宽表, 输出模型特征矩阵.

约定:
  - df.index: DatetimeIndex, 1分钟间隔(允许缺行, 内部重采样对齐)
  - 列: taglist中的tag
  - 特征变换只用"过去"窗口(shift/rolling min_periods控制), 无未来信息泄漏
"""
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)


def _col(df: pd.DataFrame, tag: str) -> pd.Series:
    return df[tag] if tag in df.columns else pd.Series(np.nan, index=df.index)


def tag_transforms(df: pd.DataFrame, tag: str, core: bool, cfg: dict) -> pd.DataFrame:
    """单个测点的特征变换. core=True 用完整变换集, 否则精简集.

    输出float32(2026-09-12): 6个月×1353列的特征矩阵在float64下约3.9GB, 部署机
    (8GB内存)重训时与LightGBM直方图合计直接把系统推进换页 swamp, 整机卡死只能
    强杀(留下混代模型目录). float32减半到~2GB, LightGBM内部本就按float32分箱,
    树模型对这点精度差不敏感.
    """
    fcfg = cfg["features"]
    s = _col(df, tag)
    out = {}
    if core:
        for L in fcfg["lags"]:
            out[f"{tag}_lag{L}"] = s.shift(L)
        for D in fcfg["deltas"]:
            out[f"{tag}_d{D}"] = s - s.shift(D)
        for R in fcfg["rolls"]:
            out[f"{tag}_rm{R}"] = s.rolling(R, min_periods=max(2, R // 2)).mean()
            out[f"{tag}_rs{R}"] = s.rolling(R, min_periods=max(2, R // 2)).std()
    else:
        out[f"{tag}_lag5"] = s.shift(5)
        out[f"{tag}_d1"] = s.diff()
        out[f"{tag}_d5"] = s - s.shift(5)
        out[f"{tag}_rm15"] = s.rolling(15, min_periods=5).mean()
    return pd.DataFrame(out, index=df.index).astype(np.float32)


def build_features(df: pd.DataFrame, target_tag: str, taglist: pd.DataFrame,
                   cfg: dict) -> pd.DataFrame:
    """构建单目标的特征矩阵(不含标签)."""
    fcfg = cfg["features"]
    parts = []
    for _, r in taglist.iterrows():
        if r["use"] == "feature" or r["use"] == "anchor":
            parts.append(tag_transforms(df, r["tag"], bool(r["core"]), cfg))
        elif r["use"] == "target":
            # 目标类tag(含被预测目标自身及其他同族tag如再热A/B侧)都作为强特征
            parts.append(tag_transforms(df, r["tag"], True, cfg))
    # 目标自身扩展历史
    y = _col(df, target_tag)
    ext = {}
    for L in fcfg["target_lags"]:
        ext[f"__y_lag{L}"] = y.shift(L)
    for D in (1, 5, 15):
        ext[f"__y_d{D}"] = y - y.shift(D)
    for R in fcfg["rolls"]:
        ext[f"__y_rm{R}"] = y.rolling(R, min_periods=max(2, R // 2)).mean()
        ext[f"__y_rs{R}"] = y.rolling(R, min_periods=max(2, R // 2)).std()
    parts.append(pd.DataFrame(ext, index=df.index).astype(np.float32))
    # 时间特征(日内负荷模式)
    if fcfg.get("use_time_of_day", True):
        tod = df.index.hour * 60 + df.index.minute
        parts.append(pd.DataFrame({
            "__tod_sin": np.sin(2 * np.pi * tod / 1440),
            "__tod_cos": np.cos(2 * np.pi * tod / 1440),
        }, index=df.index))
    X = pd.concat(parts, axis=1)
    # 目标当前时刻值单独放最后一列(模型最强先验)
    X["__y_now"] = y
    X = X.astype(np.float32)
    # lightgbm不支持特征名中的JSON特殊字符(tag含":"), 统一替换
    X.columns = [c.replace(":", "_").replace("[", "_").replace("]", "_").replace(",", "_")
                 for c in X.columns]
    return X


def make_labels(df: pd.DataFrame, target_tag: str, horizons) -> dict:
    return {h: df[target_tag].shift(-h) for h in horizons}


def segment_bounds(df: pd.DataFrame):
    """时间不连续(1分钟网格断档)处的分段边界位置(不含0).

    多个归档文件拼接后(如1月末+8月初), 中间是数月空档但行位相邻:
    shift/rolling是位置操作, 会把前一文件尾部当成"30分钟前", 标签shift(-h)
    会让前文件末行吃到后文件头部的值 —— 特征与标签跨档污染.
    """
    if len(df) < 2:
        return []
    d = df.index.to_series().diff()
    return [i for i in range(1, len(df)) if d.iloc[i] != pd.Timedelta(minutes=1)]


def build_xy(df: pd.DataFrame, target_tag: str, taglist: pd.DataFrame,
             cfg: dict, horizons):
    """分段构建特征与标签(训练/回测用): 各时间连续段独立调用build_features/
    make_labels后拼接, 跨档行的滞后特征与标签自然为NaN而不是混入别档工况.
    实时端窗口单一连续, 不经过本函数."""
    bounds = segment_bounds(df) + [len(df)]
    Xs, ys = [], {h: [] for h in horizons}
    start = 0
    for b in bounds:
        seg = df.iloc[start:b]
        start = b
        if len(seg) == 0:
            continue
        Xs.append(build_features(seg, target_tag, taglist, cfg))
        yl = make_labels(seg, target_tag, horizons)
        for h in horizons:
            ys[h].append(yl[h])
    X = pd.concat(Xs) if len(Xs) > 1 else Xs[0]
    Y = {h: (pd.concat(v) if len(v) > 1 else v[0]) for h, v in ys.items()}
    return X, Y
