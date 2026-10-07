# -*- coding: utf-8 -*-
"""喷水增益实证校准(E, 2026-09-09): 用开环事件对齐回归替换advisor的热力学估算斜率.

背景: config advisor.levers里 c_per_unit 是热力学/运行估算值(再热0.50), 投运后
应实测校准 —— 再热喷水永远手动 = 天然开环, 增益可以无偏估计.

方法(事件对齐回归, 全部1分钟口径):
  1) 阶跃检测: 喷水流量"事件后窗均值-事件前窗均值" >= min_step(t/h), 且前置窗
     平稳(窗内std小)、后置不回吐(30min后仍保持>=50%幅度);
  2) 对齐响应: 目标温度"事件后8~22min均值 - 事件前6~25min均值", 再扣事件前
     温度自身趋势(漂移校正), 得到该阶跃的净降温/升温量;
  3) 混杂排除: 事件窗内负荷变化>±8MW、温度前趋势>0.10℃/min、任一窗缺数的事件
     全部丢弃 —— 留下的是"其他量近似不变"的干净事件;
  4) c_per_unit(15min口径) = -median(ΔT_i/Δ流量_i), 即"每+1t/h喷水15min后的
     降温℃"; bootstrap给95%置信区间. 事件数不足(min-events)或置信区间跨0
     时不落盘(宁缺毋滥).

过热喷水(FT78/79 -> 高压缸进汽温): 自动段闭环相关有偏, 只取手动段样本 ——
仅当数据里存在SH2VAUTO等AUTO位历史时才校准(事件窗内AUTO位全程=0), 否则跳过
并提示: 待快层采集把AUTO位积累进rolling后重跑本命令即可.

数据源(与train.py同源, 自动发现): config train_csv + 部署包data/历史CSV +
data/recorded_u1_*六个月回填 + history/rolling.csv. 六个月回填就位后重跑一次
即得全量口径.

用法:
  python calibrate_gain.py                    # 校准并写 models/gain_calib.json
  python calibrate_gain.py --dry-run          # 只打印报告不落盘
  python calibrate_gain.py --min-step 1.5 --min-events 8
  部署机: steam_pred.exe calib [同款参数]

输出: models/gain_calib.json —— advisor启动时自动读取, 覆盖对应levers的
c_per_unit并标注[实测校准](建议摘要与来源脚注同步体现).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) \
    else Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

GAIN_FILE = ROOT / "models" / "gain_calib.json"

# 校准对象定义(与config advisor.levers的key一一对应):
#   flow: 喷水流量测点(过热为A/B两侧分流量, 求和)
#   target: 响应温度测点(2026-09-07起为机侧考核口径)
#   auto: 判"手动段"的AUTO位(过热闭环段有偏需过滤; 再热恒手动=天然开环无需过滤)
LEVERS = {
    "reheat_spray": {
        "flow": ["01:27FT44B"], "target": "01:23TE11",
        "auto": None, "min_step": 1.5,
        "note": "开环(再热喷水恒手动)",
    },
    "main_spray": {
        "flow": ["01:27FT78", "01:27FT79"], "target": "01:23TE07",
        "auto": ["01:SH2VAUTO"], "min_step": 3.0,
        "note": "仅手动段样本(自动段闭环相关有偏)",
    },
}

MW_TAG = "01:GENMW"          # 混杂排除用的负荷
MAX_DMW = 8.0                # 事件窗内负荷变化超过±N MW -> 丢弃
MAX_TREND = 0.10             # 事件前温度自身趋势超过N ℃/min -> 丢弃(其他驱动主导)
FFILL_LIMIT = 3              # 流量缺数前向填充上限(分钟)


def load_history():
    """与train.py同源的数据发现: config清单 + data/历史CSV + recorded回填 + rolling."""
    import yaml
    import train
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    files = [str((ROOT / f).resolve()) if not Path(f).is_absolute() else f
             for f in cfg["paths"]["train_csv"]]
    known = set(files)
    for p in train.discover_data_archives():
        if p not in known:
            files.append(p)
            known.add(p)
    rolling = ROOT / "history" / "rolling.csv"
    if rolling.exists() and rolling.stat().st_size > 0:
        files.append(str(rolling))
    df = train.load_wide(cfg, files, required=False)
    if df is None or not len(df):
        raise SystemExit("未找到任何历史数据(config train_csv / data/*.csv / rolling)")
    return df


def detect_events(flow, min_step):
    """喷水流量阶跃事件检测: 返回[(t, dflow)](t=阶跃首分钟, dflow=后-前窗均值差).

    窗口(A_t = f的10分钟滚动均值, 即[t-9..t]均值):
      前窗 = A_{t-10}(即[t-19..t-10]), 后窗 = A_{t+10}(即[t+1..t+10]),
      保持窗 = A_{t+30}(即[t+21..t+30]) —— 30分钟后仍保持>=50%幅度才算阶跃
      而不是脉冲/振荡. 前置平稳: 前窗原始std <= max(0.3, 0.25*|dflow|).
    连续候选分钟(阶跃本身持续2~5min)取|dflow|最大的一分钟为代表, 事件间隔
    >=45min(重叠响应会污染回归), 拥挤时保留幅度更大者.
    """
    f = flow.resample("1min").mean().ffill(limit=FFILL_LIMIT)
    A = f.rolling(10, min_periods=8).mean()
    pre = A.shift(10)
    post = A.shift(-10)
    hold = A.shift(-30)
    pre_std = f.rolling(10, min_periods=8).std().shift(10)
    d = post - pre
    cand = (d.abs() >= min_step) & pre_std.notna() \
        & (pre_std <= np.maximum(0.3, 0.25 * d.abs())) \
        & np.sign(hold - pre).eq(np.sign(d)) & ((hold - pre).abs() >= 0.5 * d.abs())
    cand = cand.fillna(False)
    if not cand.any():
        return []
    # 连续候选段: 时间取首个达到98%全幅的分钟(阶跃起算, 响应对齐用), 幅度取段内
    # |d|最大(全幅估计) —— 直接取段首会早2~3分钟(半幅即成候选), 取最大分钟又会在
    # 段内抖动, 都会把响应窗错位到过渡段上, 回归被系统性稀释.
    events = []
    idx = np.where(cand.values)[0]
    start = 0
    for k in range(1, len(idx) + 1):
        if k == len(idx) or idx[k] != idx[k - 1] + 1:
            seg = idx[start:k]
            dv = np.abs(d.values[seg])
            best = seg[int(np.argmax(dv))]
            onset = seg[int(np.argmax(dv >= 0.98 * dv.max()))]
            events.append((f.index[onset], float(d.values[best])))
            start = k
    # 间隔合并(>=45min), 拥挤时保留幅度更大者
    events.sort(key=lambda x: abs(x[1]), reverse=True)
    kept = []
    for t, dv in events:
        if all(abs((t - t2).total_seconds()) >= 45 * 60 for t2, _ in kept):
            kept.append((t, dv))
    kept.sort()
    return kept


def event_response(df, events, target_tag, auto_tags=None):
    """每个事件的(Δ流量, 净响应℃). 漂移校正+混杂排除, 返回干净样本与丢弃明细.

    响应窗=mean(T[t+8..t+22])(~15min口径), 基线窗=mean(T[t-24..t-5])(阶跃前),
    两窗都在原始T上显式取(不做预平滑: 平滑会让窗口各自向前后多扩4分钟,
    基线窗吃进过渡段、响应窗吃进旧水平, 回归被稀释).
    """
    T = df[target_tag].resample("1min").mean() if target_tag in df.columns else None
    if T is None:
        return None, "数据中无目标测点列"
    base = T.rolling(20, min_periods=14).mean().shift(5)      # mean(T[t-24..t-5])
    resp = T.rolling(15, min_periods=10).mean().shift(-22)    # mean(T[t+8..t+22])
    # 事件前趋势(℃/min): [t-29..t-25]与[t-12..t-8]两短均值差/17
    a1 = T.rolling(5, min_periods=4).mean().shift(25)
    a2 = T.rolling(5, min_periods=4).mean().shift(8)
    trend = (a2 - a1) / 17.0
    mw = df[MW_TAG].resample("1min").mean() if MW_TAG in df.columns else None
    auto_ok = None
    if auto_tags:
        aus = [df[t].resample("1min").mean() for t in auto_tags if t in df.columns]
        if len(aus) != len(auto_tags) or not any(a.notna().any() for a in aus):
            return None, ("AUTO位无历史(数据里没有{}/全NaN), 无法过滤闭环段".format(
                "+".join(auto_tags)))
        auto_ok = pd.concat(aus, axis=1).max(axis=1)
    rows, dropped = [], {"缺数": 0, "负荷混杂": 0, "前趋势混杂": 0, "非手动段": 0}
    for t, dflow in events:
        pos = T.index.get_indexer([t], method="nearest")[0]
        if pos < 30 or pos > len(T) - 40:
            dropped["缺数"] += 1
            continue
        b, r, tr = base.iloc[pos], resp.iloc[pos], trend.iloc[pos]
        if not (np.isfinite(b) and np.isfinite(r) and np.isfinite(tr)):
            dropped["缺数"] += 1
            continue
        if mw is not None:
            w0 = mw.iloc[max(0, pos - 20):pos].dropna()
            w1 = mw.iloc[pos + 1:pos + 21].dropna()
            if len(w0) < 10 or len(w1) < 10 or abs(w1.mean() - w0.mean()) > MAX_DMW:
                dropped["负荷混杂"] += 1
                continue
        if abs(tr) > MAX_TREND:
            dropped["前趋势混杂"] += 1
            continue
        if auto_ok is not None:
            seg = auto_ok.iloc[max(0, pos - 30):pos + 26].dropna()
            if len(seg) < 20 or (seg > 0.5).any():
                dropped["非手动段"] += 1
                continue
        dT = float(r - b - tr * 15.0)   # 漂移校正: 前6~25min基线 vs 后8~22min响应
        rows.append((float(dflow), dT))
    return rows, dropped


def fit_gain(rows, min_events):
    """median比值斜率 + bootstrap 95%CI. 返回(c, lo, hi, n, ols)或None."""
    if len(rows) < min_events:
        return None
    d = np.array([r[0] for r in rows])    # Δ流量
    y = np.array([r[1] for r in rows])    # Δ温度(喷水增=降温为负)
    ratios = y / d
    c = -float(np.median(ratios))          # 每+1 t/h的15min降温℃(正值)
    rng = np.random.default_rng(20260909)
    boots = []
    for _ in range(2000):
        k = rng.integers(0, len(ratios), len(ratios))
        boots.append(-float(np.median(ratios[k])))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    ols = -float(np.sum(d * y) / np.sum(d * d)) if np.sum(d * d) > 0 else np.nan
    return c, float(lo), float(hi), len(rows), ols


def main():
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(
        description="喷水增益实证校准: 开环事件对齐回归 -> models/gain_calib.json")
    ap.add_argument("--min-step", type=float, default=None,
                    help="再热阶跃事件最小幅度t/h(默认1.5; 过热按其1.5倍口径)")
    ap.add_argument("--min-events", type=int, default=8,
                    help="干净事件数低于该值不落盘(默认8)")
    ap.add_argument("--dry-run", action="store_true", help="只打印报告不写文件")
    args = ap.parse_args()

    print("=" * 62)
    print("喷水增益实证校准(事件对齐回归, 15min口径)")
    print("=" * 62)
    df = load_history()
    span = f"{df.index.min():%Y-%m-%d} ~ {df.index.max():%Y-%m-%d}"
    print(f"数据: {len(df)}分钟({span}), 来源=config清单+data/+recorded+rolling")

    out, report = {}, []
    for key, spec in LEVERS.items():
        min_step = float(args.min_step if args.min_step is not None
                         else spec["min_step"])
        flows = [df[t] for t in spec["flow"] if t in df.columns]
        if len(flows) != len(spec["flow"]):
            print(f"\n[{key}] 跳过: 流量测点缺列"
                  f"({','.join(t for t in spec['flow'] if t not in df.columns)})")
            continue
        flow = pd.concat(flows, axis=1).sum(axis=1)
        events = detect_events(flow, min_step)
        rows, dropped = event_response(df, events, spec["target"],
                                       auto_tags=spec["auto"])
        print(f"\n[{key}] {spec['note']}")
        print(f"  阶跃事件(>={min_step:g}t/h): {len(events)}个, "
              f"干净样本: {0 if rows is None else len(rows)}个, 丢弃: {dropped}")
        if rows is None:
            print(f"  => 不校准: {dropped}"
                  f"(待快层采集把AUTO位积累进rolling后重跑即可自动纳入)")
            report.append((key, None))
            continue
        fit = fit_gain(rows, args.min_events)
        if fit is None:
            print(f"  => 干净事件不足(<{args.min_events}), 不落盘")
            report.append((key, None))
            continue
        c, lo, hi, n, ols = fit
        old = None
        print(f"  c_per_unit = {c:.3f} ℃/(t/h·15min)  "
              f"[95%CI {lo:.3f}~{hi:.3f}, n={n}, OLS对照{ols:.3f}]")
        if not (lo > 0 and 0.05 <= c <= 3.0):
            print("  => 置信区间跨0或数值离谱, 不落盘(宁缺毋滥, 检查数据/参数)")
            report.append((key, None))
            continue
        out[key] = {
            "c_per_unit": round(c, 3), "ci95": [round(lo, 3), round(hi, 3)],
            "n_events": int(n), "ols": round(ols, 3), "min_step": min_step,
            "calibrated": time.strftime("%Y-%m-%d %H:%M"),
            "data_span": span, "note": spec["note"],
        }
        report.append((key, c))

    if args.dry_run or not out:
        print("\n[dry-run] 未写文件." if args.dry_run
              else "\n[!] 没有可落盘的校准结果.")
        return
    GAIN_FILE.parent.mkdir(exist_ok=True)
    old = json.loads(GAIN_FILE.read_text(encoding="utf-8")) if GAIN_FILE.exists() else {}
    old.update(out)
    GAIN_FILE.write_text(json.dumps(old, ensure_ascii=False, indent=2),
                         encoding="utf-8")
    print(f"\n已写入 {GAIN_FILE}: " + ", ".join(
        f"{k}={v['c_per_unit']}(n={v['n_events']})" for k, v in out.items()))
    print("advisor下次启动自动采用并标注[实测校准]; 六个月回填更新后重跑本命令即可刷新.")


if __name__ == "__main__":
    main()
