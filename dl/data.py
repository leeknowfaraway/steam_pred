# -*- coding: utf-8 -*-
"""窗口数据管线(P1 A2): 复用 train.load_wide 装配, 切分/窗口/归一化/事件标签.

纪律(与《实现_P1深度学习与托盘后台.md》A2 一一对应):
  - 装配复用 train.load_wide(cfg, files): sanity 量程清洗 / keep="last" 重叠
    去重 / >7天洞切段三件白拿; 数据源与 train.py 完全一致
    (config train_csv + discover_data_archives() + history/rolling.csv)。
  - 窗口 X = [t-120, t] × 145 测点列 + 2 列时刻 sin/cos; DL 直接吃原值序列,
    不做 shift/rolling 特征工程(特征错位类问题天然规避)。
  - 窗口不跨段(与 train.py 分段构建同一纪律), 且标签前瞻(t+max_h)也不跨段。
  - train = 归档数据去掉末尾 14 天; valid = 末尾 14 天(早停用); test = 测试周
    (与 LGBM 的 ft_* 前向指标完全同窗); 切分边界两侧 embargo 1 天。
  - 归一化 per-tag z-score, 统计量只从 train 算, 随工件保存(norm.npz)。
    NaN 统一置 0(=train 均值); 标签保持原始工程量纲(头直接预测 ℃)。
  - 事件标签复用 over_cls 口径(SIG_PEAK/SIG_DUR/EVENT_GAP, 炉侧 02TE92/02TE31),
    逐段调用 over_cls.build_labels —— 不复制第二份口径, 也防跨段位置错配。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) \
    else Path(__file__).resolve().parent.parent

# 机侧考核点(预测目标)与炉侧标签源(事件口径): 与 config targets/over_cls 同源,
# 但本包按 1 号机定死 —— P1 实验只用 1 号机历史数据, 不吃 config 随机号切换
TARGET_KEYS = ("main", "reheat")
TARGET_TAGS = {"main": "01:23TE07", "reheat": "01:23TE11"}   # Y 的来源(机侧考核点)
EVENT_TAGS = {"main": "01:02TE92", "reheat": "01:02TE31"}    # 事件标签来源(炉侧)
HORIZONS = (3, 5)   # 2026-10-21与生产同步砍掉10/15(DL一期价值/分位头只做[3,5],
                    # 长提前量归事件头); 要复跑长视野对照实验时在此临时改回
MAX_H = max(HORIZONS)
QUANTILES = (0.1, 0.5, 0.9)
EMBARGO_DAYS = 1          # 切分边界(含测试窗)两侧的数据丢弃
VALID_DAYS = 14           # 早停验证窗长度

MIN_TRAIN_ROWS = 300      # 与 train.py 的"训练数据不足"闸口同值


def load_config(path=None):
    import yaml
    p = Path(path) if path else ROOT / "config.yaml"
    return yaml.safe_load(p.read_text(encoding="utf-8"))


def _rolling_path(cfg):
    import os
    return Path(os.environ.get("STEAM_PRED_ROLLING",
                               ROOT / "history" / "rolling.csv"))


_FRAMES_CACHE = {}


def load_frames(cfg):
    """train.py 同源的宽表装配: 返回 (归档宽表, 测试周宽表或None).

    进程级缓存: eval 按窗长分组时每组都调 prepare->load_frames, 同一 config
    反复读几百MB归档纯属浪费(对抗审查R1 P3-14); 键=数据文件清单。"""
    import train
    files = list(cfg["paths"]["train_csv"])
    known = {str((ROOT / f).resolve()) for f in files}
    for p in train.discover_data_archives():
        if p not in known:
            files.append(p)
    r = _rolling_path(cfg)
    if r.exists():
        try:
            if len(pd.read_csv(r, usecols=["ts"], encoding="utf-8-sig")) >= 1440:
                files.append(str(r))
        except Exception:
            pass
    key = (tuple(files), tuple(cfg["paths"]["test_csv"]))
    hit = _FRAMES_CACHE.get("key")
    if hit == key:
        return _FRAMES_CACHE["val"]
    df = train.load_wide(cfg, files)
    test = train.load_wide(cfg, cfg["paths"]["test_csv"], required=False)
    if test is not None and len(test) == 0:
        test = None
    _FRAMES_CACHE["key"], _FRAMES_CACHE["val"] = key, (df, test)
    return df, test


def _segments(idx: pd.DatetimeIndex):
    """时间不连续(>1分钟)处的分段: 返回 [(start_pos, end_pos_exclusive), ...]."""
    if len(idx) == 0:
        return []
    gap = idx.to_series().diff()
    bounds = [0] + [i for i in range(1, len(idx))
                    if not pd.isna(gap.iloc[i]) and gap.iloc[i] > pd.Timedelta(minutes=1)]
    bounds.append(len(idx))
    return [(a, b) for a, b in zip(bounds[:-1], bounds[1:])]


class SplitData:
    """一个切分的向量化窗口装配器: 大数组一次物化, 批次用花式索引现场拼窗."""

    def __init__(self, name, df, tags, window, horizons=HORIZONS):
        import over_cls
        self.name = name
        self.window = int(window)              # 窗内历史步数(不含t): X 步数 = window+1
        self.horizons = tuple(int(h) for h in horizons)
        self.max_h = max(self.horizons)
        self.tags = list(tags)
        self.index = df.index
        # 特征矩阵: 测点列(缺列补NaN) + 时刻sin/cos; 先原值物化, prepare() 里再z-score
        cols = [df[t].to_numpy(dtype=np.float32) if t in df.columns
                else np.full(len(df), np.nan, dtype=np.float32) for t in self.tags]
        hh = df.index.hour.to_numpy() + df.index.minute.to_numpy() / 60.0
        cols.append(np.sin(2 * np.pi * hh / 24.0).astype(np.float32))
        cols.append(np.cos(2 * np.pi * hh / 24.0).astype(np.float32))
        self.raw = np.stack(cols, axis=1)      # (N, len(tags)+2) float32
        # 标签: y[k, t, j] = 目标k在 t+h_j 的原值; y_now = 目标k在 t 的原值(persistence)
        self.y = np.stack([
            np.stack([self._shift(df[t] if t in df.columns
                                  else pd.Series(np.nan, index=df.index), h)
                      for h in self.horizons], axis=1)
            for t in (TARGET_TAGS[k] for k in TARGET_KEYS)], axis=0)  # (2,N,H)
        self.y_now = np.stack([
            (df[TARGET_TAGS[k]].to_numpy(dtype=np.float32)
             if TARGET_TAGS[k] in df.columns
             else np.full(len(df), np.nan, dtype=np.float32))
            for k in TARGET_KEYS], axis=0)                              # (2,N)
        # 事件标签: 逐段 build_labels(防跨段位置错配), 只取窗末位置 t 的标签值
        ev = np.zeros((len(TARGET_KEYS), len(df)), dtype=np.float32)
        for k, key in enumerate(TARGET_KEYS):
            col = df[EVENT_TAGS[key]] if EVENT_TAGS[key] in df.columns \
                else pd.Series(np.nan, index=df.index)
            for a, b in _segments(df.index):
                if b - a >= 2:
                    ev[k, a:b] = over_cls.build_labels(col.iloc[a:b],
                                                       self.max_h).to_numpy()
        self.ev = ev                                                     # (2,N)
        # 标签 z-score(训练目标空间): 头从0起步学540℃量级太慢(DLinear实测
        # 60epoch仍RMSE~170℃, 全部轮次耗在爬偏置上); 统计量从train算, 随
        # 工件保存, eval侧反归一化回工程量纲
        self.ymu = np.zeros((len(TARGET_KEYS), len(self.horizons)), np.float32)
        self.ysig = np.ones((len(TARGET_KEYS), len(self.horizons)), np.float32)
        # 可用窗起点: 窗与标签前瞻都落在同一段内
        starts = []
        for a, b in _segments(df.index):
            lo = a + self.window
            hi = b - 1 - self.max_h
            if hi >= lo:
                starts.extend(range(lo, hi + 1))
        self.starts = np.asarray(starts, dtype=np.int64)
        self.norm = None                 # prepare() 后: (mu, sigma) per 列

    @staticmethod
    def _shift(s: pd.Series, h: int) -> np.ndarray:
        """位置右移 h: s.iloc[i+h] 对齐到 i —— 网格内的未来值; NaN 原样(掩码吃掉)."""
        v = s.to_numpy(dtype=np.float32)
        out = np.full_like(v, np.nan)
        if len(v) > h:
            out[:-h] = v[h:]
        return out

    def set_norm(self, mu, sigma):
        mu = np.asarray(mu, dtype=np.float32)
        sigma = np.asarray(sigma, dtype=np.float32)
        sigma = np.where(np.isfinite(sigma) & (sigma > 1e-8), sigma, 1.0)
        mu = np.where(np.isfinite(mu), mu, 0.0)
        self.norm = (mu, sigma)
        self.arr = (self.raw - mu) / sigma
        self.arr = np.nan_to_num(self.arr, nan=0.0, posinf=0.0, neginf=0.0
                                 ).astype(np.float32)

    def y_normalized(self, y):
        """原始标签 -> 训练目标空间(z-score); 非有限处置0(靠mask屏蔽)."""
        return (y - self.ymu[None]) / self.ysig[None]

    def denorm_q(self, q):
        """归一化分位输出 [N,2,H,3] -> 工程量纲(℃)."""
        return (q * self.ysig[None, :, :, None]) + self.ymu[None, :, :, None]

    def __len__(self):
        return len(self.starts)

    def batches(self, batch_size, shuffle=False, seed=0, drop_last=False):
        """向量化拼窗迭代器: 产出 (x, y, ymask, ynow, ev) 的 torch 可直接吃的 ndarray.

        x float32 (B, window+1, C); y/ymask (B,2,H); ynow (B,2); ev (B,2).
        ymask=标签有限位(persistence 无限的样本同时剔除 —— 与 train.py
        best_blend_weight 剔非有限样本同口径, 否则 NaN 会传染均值)。
        """
        order = self.starts
        if shuffle:
            order = np.random.default_rng(seed).permutation(order)
        offs = np.arange(-self.window, 1, dtype=np.int64)
        n = len(order)
        for i in range(0, n, batch_size):
            idx = order[i:i + batch_size]
            if drop_last and len(idx) < batch_size:
                break
            x = self.arr[idx[:, None] + offs[None, :]]          # (B,W+1,C)
            ynow = self.y_now[:, idx].T                          # (B,2)
            y = self.y[:, idx, :].transpose(1, 0, 2)             # (B,2,H)
            ev = self.ev[:, idx].T                               # (B,2)
            mask = np.isfinite(y) & np.isfinite(ynow)[:, :, None]
            yield (x, y, mask, ynow, ev)

    def starts_times(self):
        return self.index[self.starts]


def prepare(cfg, window=120, horizons=HORIZONS, verbose=True):
    """装配三切分 + train-only 归一化. 返回 dict(train/valid/test/标签信息).

    切分(在"归档宽表去掉测试窗及其 embargo"之后的剩余段上):
      valid = 剩余数据末尾 VALID_DAYS 天; train = 其余(与 valid 边界 embargo 1天);
      测试窗本身从归档里剔除时, 两侧各 embargo 1 天(比 train.py 的 max_h 分钟
      更严 —— 1分钟网格上 15min 前瞻 < 1天, 严不松).
    """
    df, test_df = load_frames(cfg)
    taglist = pd.read_csv(ROOT / cfg["paths"]["taglist"])
    tags = [str(t) for t in taglist["tag"]]

    # 测试窗剔除(含两侧 embargo) —— 与 train.py 防泄漏同目的, 边界更保守
    if test_df is not None:
        lo = test_df.index.min() - pd.Timedelta(days=EMBARGO_DAYS)
        hi = test_df.index.max() + pd.Timedelta(days=EMBARGO_DAYS)
        keep = (df.index < lo) | (df.index > hi)
        if int((~keep).sum()):
            if verbose:
                print(f"[split] 剔除测试窗±{EMBARGO_DAYS}天: {int((~keep).sum())}行")
            df = df[keep]
    if len(df) < MIN_TRAIN_ROWS:
        raise SystemExit(f"训练数据不足({len(df)}行<{MIN_TRAIN_ROWS})")

    # valid = 末尾 VALID_DAYS 天(以最后一个数据时刻倒推); train/valid 边界 embargo
    end = df.index.max()
    v_lo = end - pd.Timedelta(days=VALID_DAYS) + pd.Timedelta(minutes=1)
    t_hi = v_lo - pd.Timedelta(days=EMBARGO_DAYS)
    train_df = df[df.index <= t_hi]
    valid_df = df[df.index >= v_lo]
    if len(train_df) < MIN_TRAIN_ROWS or len(valid_df) < 1440:
        raise SystemExit(f"切分后数据不足(train={len(train_df)}, valid={len(valid_df)})")
    if verbose:
        print(f"[split] train: {len(train_df)}行 {train_df.index.min()}~{train_df.index.max()}")
        print(f"[split] valid: {len(valid_df)}行 {valid_df.index.min()}~{valid_df.index.max()}")
        if test_df is not None:
            print(f"[split] test : {len(test_df)}行 {test_df.index.min()}~{test_df.index.max()}")

    out = {"window": int(window), "horizons": tuple(horizons), "tags": tags,
           "cols": len(tags) + 2}
    train = SplitData("train", train_df, tags, window, horizons)
    valid = SplitData("valid", valid_df, tags, window, horizons)
    # 归一化统计量只从 train 算(训推同源; valid/test 的分布漂移正是要暴露的);
    # 全NaN列(某测点在train期全程缺测) nanmean 报空切片警告 -> 静音, set_norm
    # 对非有限统计量有兜底(mu=0/sigma=1 -> 该列恒0输入, 无信息也不炸)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        mu = np.nanmean(train.raw, axis=0)
        sigma = np.nanstd(train.raw, axis=0)
        # 标签统计量: 只用进入训练批次的窗末样本(与pos_weight同分母口径)
        s = train.starts
        for k in range(len(TARGET_KEYS)):
            for hi in range(len(train.horizons)):
                v = train.y[k][s][:, hi]
                v = v[np.isfinite(v)]
                if len(v):
                    train.ymu[k, hi] = float(np.mean(v))
                    train.ysig[k, hi] = float(max(np.std(v), 1e-3))
    train.set_norm(mu, sigma)
    valid.set_norm(mu, sigma)
    valid.ymu, valid.ysig = train.ymu, train.ysig
    out["train"], out["valid"] = train, valid
    if test_df is not None:
        test = SplitData("test", test_df, tags, window, horizons)
        test.set_norm(mu, sigma)
        test.ymu, test.ysig = train.ymu, train.ysig
        out["test"] = test
    else:
        out["test"] = None
    out["pos_weight"] = {}
    for i, k in enumerate(TARGET_KEYS):
        s = train.starts
        pv = float(train.ev[i][s].sum())
        nv = float((train.ev[i][s] == 0).sum())
        out["pos_weight"][k] = min(max(nv / max(pv, 1.0), 1.0), 50.0)
        if verbose:
            print(f"[split] 事件标签({k}): 全部行 pos={int(train.ev[i].sum())}, "
                  f"训练窗内 pos={int(pv)}/neg={int(nv)} -> pos_weight="
                  f"{out['pos_weight'][k]:.1f}")
    return out
