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


# 跨测点派生特征(2026-09-15 阶段3): 回测证明分钟级2~3×越线概率提升的征兆量进模型.
# 单tag变换(tag_transforms)表达不了跨测点组合, 这里集中定义; train/predict共用
# build_features同一入口, 口径天然一致; 分段由build_xy外层保证(段内位置滚动,
# 跨档行NaN). 测点缺列时整列NaN, 旧数据/旧模型按列名对齐自动忽略.
# 派生特征源测点KKS后缀(两台机同模板, 机号前缀经units.U按config生成)
DRV_SUFFIX = ("O2AVE", "27FT78", "27FT79", "MSPRS", "MPSP",
              "RHSPWFLOW", "RH1AENDTE", "RH1BENDTE", "MFWFLOW",
              "TOTALFUEL", "GENMW")


def derived_features(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """跨测点派生特征层(~9列, __drv_前缀). 全部只用过去窗口, 无未来信息.

    列与含义(阈值默认与precursor共享组同源, features.derived可覆盖spray_top):
      __drv_o2_min60    氧量60min滚动min(min15) —— 低氧征兆
      __drv_f2max_ma60  过热二级喷水max(A,B)的60min滚动max(min15) —— 喷水持续高位
      __drv_f2_top_min  二级喷水>=spray_top的连续分钟(封顶top_cap_min) —— 触顶持续
      __drv_pdev_min15  (机前压力-滑压设定)15min滚动min(min5) —— 压力亏欠
      __drv_rhw_d15     再热喷水15min增量 —— 再热喷水快升
      __drv_rh1_dev     |末再出口A-B|(当前值) —— 再热A/B热偏差
      __drv_fw_coal     给水-7×总煤量 —— 水煤比余量(7:1热力估算基准)
      __drv_coal_d15    总煤量15min增量(门量)
      __drv_mw_d15      负荷15min增量(门量)
    """
    dcfg = (cfg.get("features") or {}).get("derived") or {}
    out = {}
    if dcfg.get("enabled", True):
        from units import U
        spray_top = float(dcfg.get("spray_top", 50.0))
        o2 = _col(df, U(cfg, "O2AVE"))
        out["__drv_o2_min60"] = o2.rolling(60, min_periods=15).min()
        f2 = pd.concat([_col(df, U(cfg, "27FT78")), _col(df, U(cfg, "27FT79"))],
                       axis=1).max(axis=1)
        out["__drv_f2max_ma60"] = f2.rolling(60, min_periods=15).max()
        over = (f2 >= spray_top).fillna(False)
        grp = (over != over.shift()).cumsum()
        run = over.groupby(grp).cumcount() + 1
        # 封顶60: 实时取数窗口hist_window_min=90, 在线持续分钟最多数到~90 ——
        # 训练侧若允许数到更长(如240), 同一段持续触顶在线/离线特征值会系统性
        # 错位; 两端同封60, 超过即饱和, 口径一致
        out["__drv_f2_top_min"] = run.where(over, 0).clip(upper=60.0)
        pdev = _col(df, U(cfg, "MSPRS")) - _col(df, U(cfg, "MPSP"))
        out["__drv_pdev_min15"] = pdev.rolling(15, min_periods=5).min()
        rhw = _col(df, U(cfg, "RHSPWFLOW"))
        out["__drv_rhw_d15"] = rhw - rhw.shift(15)
        out["__drv_rh1_dev"] = (_col(df, U(cfg, "RH1AENDTE"))
                                - _col(df, U(cfg, "RH1BENDTE"))).abs()
        fw = _col(df, U(cfg, "MFWFLOW"))
        coal = _col(df, U(cfg, "TOTALFUEL"))
        out["__drv_fw_coal"] = fw - 7.0 * coal
        out["__drv_coal_d15"] = coal - coal.shift(15)
        mw = _col(df, U(cfg, "GENMW"))
        out["__drv_mw_d15"] = mw - mw.shift(15)
    return pd.DataFrame(out, index=df.index).astype(np.float32)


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
    # 跨测点派生特征(2026-09-15阶段3): 追加在单tag变换之后, 与旧列集是纯追加
    # 关系 —— 旧booster按列名对齐自动忽略新列, 新booster缺源tag时整列NaN
    parts.append(derived_features(df, cfg))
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
