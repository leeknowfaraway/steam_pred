# -*- coding: utf-8 -*-
"""越线二分类器(2026-09-18): 预测"未来N分钟内出现显著越线事件"的概率.

背景与定位(为什么是分类器):
  - 回归模型对罕见越线尖峰系统性低估(条件均值收缩, 09-12报告: 9次事件预测侧
    0~3次报警), 报警三道门(预测/P90过线/连续2轮)在爬升段全被压住;
  - 规则画像(09-15回测, 5184组网格)做独立报警层误报21~24次/天, 只配提示级;
    其根本限制是"少数手挑条件的二值与或组合"到顶了;
  - 09-17 C2对照证明最强判别信号是**变化率**(dO2_15<=-0.6判别比8.4)而非水平值
    (水平值对主汽lift=1.0) —— 连续型判别量正是分类器的用武之地;
  - 给回归模型加征兆特征已被A/B门禁证伪(09-15: 判据3未过), 样本加权/放宽叶子
    也会被persistence混合与adapt_weights抵消 —— 峰值敏感性只能由直接对事件
    建模的损失函数承载.

落地形态 = 提示级: 概率并入"预警提示"列(与工况征兆同通道), 不进报警列/横幅;
报警通道(R1/R2/P10/P90)零改动. 升格报警需运行侧明确诉求+在线对账数据支持.

离线在线同源约定(混代教训后的铁律):
  build_cls_features是唯一特征实现, 离线训练脚本(分析目录)与predict_live共用;
  输入约定为"短名宽表"(列=SHORT_TAGS的键), 调用方负责把PI tag宽表按SHORT_TAGS
  重命名 —— 两侧永远喂同一个函数, 不存在两份特征代码.
"""
import json
import sys
from pathlib import Path

from units import unit_prefix

import numpy as np
import pandas as pd

# frozen必须按exe目录解析(2026-09-22修复): 此前裸__file__在打包exe里指向
# _internal内部目录, 找不到models/over_cls_*.txt -> 分类器静默停用(enabled=False),
# 09-18部署版的exe里分类器从未生效(源码测试发现不了, 只能冻结态冒烟暴露)
ROOT = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) \
    else Path(__file__).resolve().parent

# 分类器用到的全部测点: 短名 -> KKS后缀(与在线taglist一致, 已核全在册;
# 两台机同模板, 机号前缀由config unit_prefix决定, 见units.py)
SHORT_SUFFIX = {
    "T_main": "02TE92", "T_rh": "02TE31",
    "P": "MSPRS", "Pset": "MPSP",
    "MW": "GENMW", "coal": "TOTALFUEL",
    "SHW": "SHWFLOW", "RHW": "RHSPWFLOW", "SSPW": "SSPWFLOW",
    "F2A": "27FT78", "F2B": "27FT79",
    "tilt": "BNRTDMD", "O2": "O2AVE",
    "FW": "MFWFLOW", "FWDEV": "MFWFLOWDEV",
    "T_hp": "23TE07", "T_ip": "23TE11",
    "TE35a": "02TE35-01", "TE35b": "02TE35-02",
    "RH1AEND": "RH1AENDTE", "RH1BEND": "RH1BENDTE",
}


def short_tags(prefix: str = "01") -> dict:
    """短名 -> 完整PI点名(按机号前缀生成)."""
    return {k: f"{prefix}:{v}" for k, v in SHORT_SUFFIX.items()}


# 兼容旧引用(测试/离线脚本): 1号机口径
SHORT_TAGS = short_tags("01")

TARGET_COLS = {"main": "T_main", "reheat": "T_rh"}
LINE = 545.0            # 考核线(与alarm_hi一致)
SIG_PEAK = 545.5        # 显著事件: 峰值>=此值 或 持续>=SIG_DUR分钟(画像回测口径)
SIG_DUR = 3
EVENT_GAP = 15          # 越线断开<=此分钟数并入同一事件(与事件提取口径一致)


def _exact_diff(s: pd.Series, idx: pd.Series, w: int) -> pd.Series:
    """精确w分钟差分: 索引有缺口(停机/缺数)时不跨洞比较(否则差分语义漂移)."""
    ok = (idx - idx.shift(w)) == pd.Timedelta(minutes=w)
    return (s - s.shift(w)).where(ok)


def _col(df: pd.DataFrame, name: str) -> pd.Series:
    """源列缺失兜底: 整列NaN(LightGBM按缺失处理), 取数断链/清单缺列时
    分类器降级输出而不是每轮抛错."""
    if name in df.columns:
        return df[name]
    return pd.Series(np.nan, index=df.index)


def build_cls_features(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """短名宽表 -> 分类器特征矩阵(全部只用过去窗口, 无未来信息).

    df: 1分钟网格的短名宽表(列见SHORT_TAGS键, 缺列按NaN降级); target: "main"|"reheat".
    特征组: 目标温度动量 / 氧量水平+动态 / 喷水状态 / 压力亏欠 / 负荷燃料动态 /
    结构量(摆角/热偏差/末再进口/机侧) / 小时.
    """
    idx = df.index.to_series()
    d = pd.DataFrame(index=df.index)
    tcol = TARGET_COLS[target]
    ocol = TARGET_COLS["reheat" if target == "main" else "main"]
    T = _col(df, tcol)
    O = _col(df, ocol)
    # -- 目标温度动量(爬升段判别的第一信号) --
    d["T"] = T
    for w in (5, 10, 15):
        d[f"T_d{w}"] = _exact_diff(T, idx, w)
    d["T_other"] = O
    d["T_other_d15"] = _exact_diff(O, idx, 15)
    # -- 氧量: 水平 + 60min低值 + 15/60min降幅(dO2是最强单一判别量, 09-17) --
    O2 = _col(df, "O2")
    d["O2"] = O2
    d["O2_min60"] = O2.rolling(60, min_periods=15).min()
    d["O2_d15"] = _exact_diff(O2, idx, 15)
    d["O2_d60"] = _exact_diff(O2, idx, 60)
    # -- 喷水: 二级当前/60min高值/触顶持续 + 再热当前与15min抬升 --
    f2 = pd.concat([_col(df, "F2A"), _col(df, "F2B")], axis=1).max(axis=1)
    d["F2_cur"] = f2
    d["F2_ma60"] = f2.rolling(60, min_periods=15).max()
    top = (f2 >= 50.0).fillna(False)
    grp = (top != top.shift()).cumsum()       # 每段恒值序列一组, True段内1..L
    run = top.groupby(grp).cumcount() + 1
    d["F2_top_min"] = run.where(top).fillna(0).clip(upper=30)
    RHW = _col(df, "RHW")
    d["RHW"] = RHW
    d["RHW_d15"] = _exact_diff(RHW, idx, 15)
    d["SHW"] = _col(df, "SHW")
    d["SSPW"] = _col(df, "SSPW")
    # -- 压力亏欠(机前-滑压设定): 当前 + 15min低值 --
    pdev = _col(df, "P") - _col(df, "Pset")
    d["Pdev"] = pdev
    d["Pdev_min15"] = pdev.rolling(15, min_periods=5).min()
    # -- 负荷/燃料动态(升负荷是事件高发工况) --
    MW = _col(df, "MW")
    d["MW"] = MW
    d["MW_d15"] = _exact_diff(MW, idx, 15)
    d["MW_d60"] = _exact_diff(MW, idx, 60)
    coal = _col(df, "coal")
    d["coal"] = coal
    d["coal_d15"] = _exact_diff(coal, idx, 15)
    d["FW"] = _col(df, "FW")
    d["FWDEV"] = _col(df, "FWDEV")
    # -- 结构量 --
    d["tilt"] = _col(df, "tilt")
    d["RH1_dev"] = (_col(df, "RH1AEND") - _col(df, "RH1BEND")).abs()
    d["TE35a"] = _col(df, "TE35a")
    d["TE35b"] = _col(df, "TE35b")
    d["T_hp"] = _col(df, "T_hp")
    d["T_ip"] = _col(df, "T_ip")
    d["hour"] = df.index.hour
    return d


def find_sig_events(y: pd.Series, thr: float = LINE, gap: int = EVENT_GAP):
    """显著越线事件提取(与画像回测同口径): >=thr为越线, 断开<=gap分钟并入,
    峰值>=SIG_PEAK或持续>=SIG_DUR分钟才显著(剔除噪声擦线). 返回事件列表."""
    over = (y >= thr).fillna(False)
    if not over.any():
        return []
    grp = (over != over.shift()).cumsum()
    segs = [idx for _, idx in y[over].groupby(grp[over]).groups.items()]
    merged = [list(segs[0])]
    for s in segs[1:]:
        if (s[0] - merged[-1][-1]) <= pd.Timedelta(minutes=gap):
            merged[-1].extend(list(s))
        else:
            merged.append(list(s))
    evs = []
    for m in merged:
        seg = y.loc[m[0]:m[-1]]
        evs.append(dict(start=m[0], end=m[-1], n=len(m), peak=float(seg.max())))
    return [e for e in evs if e["peak"] >= SIG_PEAK or e["n"] >= SIG_DUR]


def build_labels(y: pd.Series, horizon_min: int = 15) -> pd.Series:
    """训练标签: t为正 <=> 未来horizon_min分钟内出现显著事件起点.

    事件进行中的分钟(下一个起点在15min外)多为负 —— 刻意如此: 事件已开始的
    侦测归R1(实测越线即报), 分类器只学前兆; 到期核验口径与画像回测一致.
    """
    label = pd.Series(False, index=y.index)
    pos = {t: i for i, t in enumerate(y.index)}
    for e in find_sig_events(y):
        i = pos.get(e["start"])
        if i is None:
            continue
        label.iloc[max(0, i - horizon_min):i] = True
    return label


class OverCls:
    """在线越线概率预测器(提示级): predict_live每轮调用, 输出进"预警提示"."""

    def __init__(self, cfg, models_dir=None):
        c = cfg.get("over_cls") or {}
        self.short = short_tags(unit_prefix(cfg))   # PI tag宽表列名(随机号)
        self.enabled = bool(c.get("enabled", False))
        self.horizon = int(c.get("horizon_min", 15))
        self.thr = {k: float(v) for k, v in (c.get("thresholds") or {}).items()}
        self.models = {}
        self.cols = {}
        if not self.enabled:
            return
        mdir = Path(models_dir) if models_dir else \
            ROOT / cfg["paths"]["models_dir"]
        # 阈值优先取随模型标定的over_cls.json(重训后calibrate_threshold产物,
        # reload_models重建本对象即热生效); config阈值仅作初始/兜底
        jf = mdir / "over_cls.json"
        if jf.exists():
            try:
                for k, v in json.loads(jf.read_text(encoding="utf-8")).items():
                    if isinstance(v, dict) and "threshold" in v:
                        self.thr[k] = float(v["threshold"])
            except Exception:
                pass
        # 模型加载走model_io.load_booster(Python IO+model_str): lightgbm的
        # model_file走C++窄字符fopen, 中文路径直接Fatal(2026-09-22冻结冒烟暴露,
        # 部署目录名含"部署包_..."中文即触发)
        from model_io import load_booster
        for key in TARGET_COLS:
            f = mdir / f"over_cls_{key}.txt"
            if f.exists():
                b = load_booster(f)
                self.models[key] = b
                self.cols[key] = b.feature_name()
        if not self.models:
            print("[over_cls] 未找到模型文件(over_cls_*.txt), 越线概率提示停用")
            self.enabled = False

    def prob(self, wide: pd.DataFrame):
        """在线wide(PI tag列名) -> {key: 概率}; 特征构建失败返回{}(本轮跳过,
        不让分类器问题影响预测主流程)."""
        if not self.enabled:
            return {}
        try:
            short = pd.DataFrame(index=wide.index)
            for s, t in self.short.items():
                if t in wide.columns:
                    short[s] = wide[t]
            out = {}
            for key, b in self.models.items():
                X = build_cls_features(short, key).iloc[[-1]]
                xa = X.reindex(columns=self.cols[key])
                out[key] = float(b.predict(xa)[0])
            return out
        except Exception as e:
            print(f"[over_cls] 概率计算失败(本轮忽略): {e}")
            return {}


class ClsHintState:
    """提示级episode状态机(在线): 与离线回测同口径 —— 概率>=阈值连续confirm分钟
    才开始提示, 断开<=hyst分钟的回落并入同一段(不重复起段刷屏).

    predict_live每个数据分钟调用step(只在新数据分钟推进, 同分钟细化不重复计);
    越线概率本身每轮都进predictions.csv"越线概率"列, 事后对账不依赖本状态.
    """

    def __init__(self, thr: float, confirm: int = 2, hyst_min: int = 30):
        self.thr = float(thr)
        self.confirm = int(confirm)
        self.hyst = pd.Timedelta(minutes=hyst_min)
        self.streak = 0          # 连续>=阈值的数据分钟数
        self.last_hi = None      # 最近一次>=阈值的数据时间
        self.on = False          # 当前处于提示episode内

    def step(self, ts, p):
        """推进一个数据分钟. ts=数据时间, p=概率(None=缺测按未过阈值处理).
        返回是否处于提示状态(调用方据此挂"预警提示")."""
        if p is not None and np.isfinite(p) and p >= self.thr:
            self.streak += 1
            self.last_hi = ts
        else:
            self.streak = 0
        if self.last_hi is not None:
            self.on = (self.streak >= self.confirm) or (ts - self.last_hi <= self.hyst
                                                        and self.on)
            if ts - self.last_hi > self.hyst:
                self.on = False
        else:
            self.on = False
        return self.on


def _episodes_from_active(a: np.ndarray, confirm: int, hyst: int):
    """紧凑episode提取(active布尔数组->[(fire_pos,end_pos)]), 与离线回测同口径."""
    if not a.any():
        return []
    pad = np.concatenate(([0], a.astype(np.int8), [0]))
    edges = np.diff(pad)
    starts = np.where(edges == 1)[0]
    ends = np.where(edges == -1)[0] - 1
    keep_s, keep_e = [starts[0]], [ends[0]]
    for s, e in zip(starts[1:], ends[1:]):
        if s - keep_e[-1] - 1 <= hyst:
            keep_e[-1] = e
        else:
            keep_s.append(s)
            keep_e.append(e)
    return [(s + confirm - 1, e) for s, e in zip(keep_s, keep_e)
            if e - s + 1 >= confirm]


def calibrate_threshold(y: pd.Series, p: pd.Series, budget: float = 4.0,
                        confirm: int = 2, hyst: int = 30,
                        duty_max: float = 15.0, lead_max: float = 60.0):
    """训练段阈值标定(train.py自动重训用, 与离线门禁同规则).

    在误报<=budget次/天 + 防退化约束(占空比<=duty_max%, 提前量中位<=lead_maxmin)
    内最大化召回; 无可行解时在防退化约束内取折中(recall-0.01*duty).
    返回(thr, stats)或(None, None) —— None时调用方保留旧阈值.
    """
    evs = find_sig_events(y)
    if not evs:
        return None, None
    s_min = np.array([int(e["start"].timestamp() // 60) for e in evs],
                     dtype=np.int64)
    tmin_all = (y.index.astype("datetime64[s]").asi8 // 60).astype(np.int64)
    days = max(len(y) / 1440.0, 1e-9)
    best, best_score = None, -np.inf
    for thr in np.round(np.arange(0.05, 0.96, 0.05), 2):
        a = (p >= thr).to_numpy()
        eps = _episodes_from_active(a, confirm, hyst)
        F = np.array([tmin_all[f] for f, _ in eps], dtype=np.int64)
        En = np.array([tmin_all[e] for _, e in eps], dtype=np.int64)
        if len(F):
            cover = (F[None, :] <= s_min[:, None]) & \
                    (s_min[:, None] <= En[None, :] + 15)
            hits = int(cover.any(axis=1).sum())
            lead_mat = np.where(cover, s_min[:, None] - F[None, :],
                                np.iinfo(np.int64).min)
            leads = lead_mat.max(axis=1)
            leads = leads[leads > np.iinfo(np.int64).min]
            during = ((s_min[:, None] <= F[None, :])
                      & (F[None, :] <= np.array(
                          [int(e["end"].timestamp() // 60) for e in evs])[:, None]
                         )).any(axis=0)
            followed = cover.any(axis=0)
            n_false = int((~followed & ~during).sum())
        else:
            hits, leads, n_false = 0, np.array([]), 0
        n_alarm = len(F) - int(during.sum()) if len(F) else 0
        st = dict(recall=hits / len(evs), lead_med=float(np.median(leads))
                  if len(leads) else np.nan,
                  false_day=n_false / days, duty=100.0 * float(a.mean()))
        sane = (st["duty"] <= duty_max and 1 <= st["lead_med"] <= lead_max) \
            if len(leads) else False
        if not sane:
            continue
        ok = st["false_day"] <= budget and st["recall"] >= 0.5 \
            and st["lead_med"] >= 3
        score = st["recall"] - 0.01 * st["duty"] + (0.2 if ok else 0)
        if score > best_score:
            best, best_score = (float(thr), st), score
    return best


def train(wide: pd.DataFrame, key: str, valid_start, params=None) -> dict:
    """训练单个目标的分类器(离线脚本与train.py共用入口).

    wide: 短名宽表(1分钟网格, 含全部SHORT_TAGS列+目标列);
    valid_start: 时间切分(此时刻起为验证, 之前为训练; 训练内再留尾部20%早停).
    返回dict(booster/valid_metrics/训练信息), 由调用方决定落盘.
    """
    import lightgbm as lgb
    tcol = TARGET_COLS[key]
    X = build_cls_features(wide, key)
    y = build_labels(wide[tcol])
    Xy = X[y.notna()].copy()
    yy = y[y.notna()]
    tr = Xy.index < valid_start
    va = ~tr
    Xtr, ytr = Xy[tr], yy[tr]
    # 训练段尾部20%做早停验证(时间顺序切, 不随机: 防时序泄漏)
    cut = Xtr.index[int(len(Xtr) * 0.8)]
    es = Xtr.index >= cut
    p = dict(objective="binary", metric="auc", learning_rate=0.05,
             num_leaves=31, min_data_in_leaf=100, feature_fraction=0.9,
             bagging_fraction=0.8, bagging_freq=1, verbose=-1, seed=42)
    p.update(params or {})
    spw = float(np.sum(~ytr)) / max(float(np.sum(ytr)), 1.0)
    p["scale_pos_weight"] = min(spw, 50.0)
    ds_tr = lgb.Dataset(Xtr[~es], label=ytr[~es])
    ds_es = lgb.Dataset(Xtr[es], label=ytr[es])
    b = lgb.train(p, ds_tr, num_boost_round=800, valid_sets=[ds_es],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    # AUC手算(Mann-Whitney U): sklearn在frozen端被PyInstaller排除, 不引入依赖;
    # AP等更细口径交给episode级评估(那才是选型门禁), 这里只要一个粗健康度
    pv = b.predict(Xy[va])
    yva = yy[va].to_numpy()
    metrics = {}
    if len(pv) and yva.sum() > 0 and (~yva.astype(bool)).sum() > 0:
        r = pd.Series(pv).rank().to_numpy()
        n1, n0 = int(yva.sum()), int((~yva.astype(bool)).sum())
        auc = (r[yva.astype(bool)].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)
        metrics["valid_auc"] = round(float(auc), 4)
    metrics.update(n_train=int(tr.sum()), n_valid=int(va.sum()),
                   pos_train=int(ytr.sum()), pos_valid=int(yy[va].sum()),
                   best_iter=b.best_iteration)
    return {"booster": b, "valid_metrics": metrics, "Xy": Xy, "yy": yy,
            "tr": tr, "va": va}


def save_with_meta(booster, mdir: Path, key: str, thr: float, horizon: int,
                   metrics: dict):
    """落盘模型+元数据(over_cls_<key>.txt + over_cls.json).

    保存走model_io.save_booster(2026-09-25): lightgbm的save_model(model_file=)
    走C++窄字符fopen, 中文部署目录(如"部署包_...")Fatal且非原子 —— 与加载侧
    同一坑(加载侧09-22已修); meta同步改write_text_atomic原子写.
    """
    from model_io import save_booster, write_text_atomic
    mdir.mkdir(exist_ok=True)
    save_booster(booster, mdir / f"over_cls_{key}.txt",
                 num_iteration=booster.best_iteration)
    meta_f = mdir / "over_cls.json"
    meta = {}
    if meta_f.exists():
        try:
            meta = json.loads(meta_f.read_text(encoding="utf-8"))
        except Exception:
            meta = {}
    meta[key] = {"threshold": round(float(thr), 4), "horizon_min": int(horizon),
                 "trained_at": str(pd.Timestamp.now())[:19],
                 **{k: v for k, v in metrics.items() if isinstance(v, (int, float))}}
    write_text_atomic(meta_f, json.dumps(meta, ensure_ascii=False, indent=1))
    return meta
