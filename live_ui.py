# -*- coding: utf-8 -*-
"""曲线趋势界面: 单进程 = 预测引擎 + 本地网页(纯Python标准库实现HTTP服务, 离线可用).

用法:
  python live_ui.py                                   # 按config取数(默认excel), 打开 http://127.0.0.1:8050
  python live_ui.py --source csv --csv-file <csv> --interval 0.2    # CSV回放演示(快速)
  python live_ui.py --excel-file <.xlsx> --port 8050 --no-browser   # 指定DataLink工作簿
  python live_ui.py --auto-retrain-days 1             # 运行中自动日重训(滚动数据>=1天后触发, 推荐节奏)
  python live_ui.py --auto-retrain-days 1 --auto-retrain-at 04:00   # 每天凌晨四点定时重训

界面: 目标卡片(主汽温/再热汽温/主汽压; 汽包压力默认隐藏, config ui.hide_cards可改),
  每张显示
  - 最近2小时实测曲线 + 未来预测落点(视野随config, 当前[3,5])
  - 历史"+N min预测线"(对齐到其目标时刻, 与实测线直接对比趋势跟踪效果)
  - 超温报警线/主汽压设定线; 顶部报警横幅
数据来自引擎内存(output/predictions.csv 启动时回放加载), 不重复计算.
"""
import argparse
import datetime
import json
import subprocess
import sys
import threading
import time
import webbrowser
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pandas as pd

import predict_live as pl
from pi_source import make_source
from rules import RiskEngine
# 模块级导入(2026-10-07托盘冒烟实锤修复): tag2cls_map 此前只在
# update_state 函数内 import(局部绑定), build_state_json 的
# "分类器阈值通道映射"引用的是模块命名空间 -> 引擎首轮目标就位后
# /api/state 每次调用 NameError, 页面只剩错误横幅
from units import U, tag2cls_map

ROOT = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) \
    else Path(__file__).resolve().parent
PRED_CSV = ROOT / "output" / "predictions.csv"
HORIZONS = [3, 5]           # 默认; main()启动时被config horizons覆盖(2026-10-21砍10/15档)
_HCOLORS = {3: "#4dd0e1", 5: "#ffd166", 10: "#ff9f43", 15: "#d789ff"}
_HCOLOR_POOL = ["#4dd0e1", "#a5d6a7", "#f48fb1", "#ffd166", "#90caf9"]
INT_MAXLEN = 720            # P10/P90区间历史序列长度(12h; JSON载荷控制, 主线仍2400)
ENGINE = {"pred": None}       # 引擎的LivePredictor实例(API取滚动准确率用)
RETRAINER = None              # AutoRetrainer实例(重训设置面板/横幅用, main里创建)


def _new_target():
    """单目标的UI序列容器(实测/预测/区间/设定; hydrate与update_state共用防口径漂移)."""
    return {
        "actual": deque(maxlen=2400),
        "preds": {h: deque(maxlen=2400) for h in HORIZONS},
        "p10s": {h: deque(maxlen=INT_MAXLEN) for h in HORIZONS},
        "p90s": {h: deque(maxlen=INT_MAXLEN) for h in HORIZONS},
        "setpoint": deque(maxlen=2400)}

# 本地时区: 工作簿/CSV解析出的时间是不带时区的本地墙钟时间, 转epoch必须显式
# 挂本地时区; 直接.timestamp()会把naive当UTC, 浏览器再按本地时区渲染=多加8小时
# (2026-09-06现场: 数据时间03:38网页显示11:38)
LOCAL_TZ = __import__("datetime").datetime.now().astimezone().tzinfo


def epoch_min(ts) -> int:
    """naive本地时间/已带时区时间 -> epoch分钟(网页按浏览器本地时区还原墙钟)."""
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        t = t.tz_localize(LOCAL_TZ)
    return int(t.timestamp() // 60)


# ------------------------------------------------------------------ 共享状态
class UiState:
    def __init__(self):
        self.lock = threading.Lock()
        self.engine_status = "starting"      # starting|running|finished|error
        self.engine_msg = ""
        self.mode = ""
        self.last_ts = None                  # 数据时间(epoch分钟)
        # 每目标: {"actual":deque[(t,v)], "preds":{h:deque[(t,v)]}, "setpoint":deque}
        self.targets = {}
        self.alarm_now = {}                  # 目标名 -> 报警文本
        self.risk_now = {}                   # 目标名 -> 考核风险文本
        self.note_now = {}                   # 目标名 -> 区间预警提示文本(不触发报警)
        self.int_now = {}                    # 目标名 -> {h: [P10, P90]}最新区间
        self.prec_now = ""                   # 工况征兆文本(单元级, 2026-09-15阶段1)
        self.cls_now = {}                    # 目标名 -> 越线概率(2026-09-18, 无则None)
        self.stale = None                    # 数据停滞守卫状态(None=健康)
        self.rounds = 0

    def hydrate(self, cfg):
        """启动时从output/predictions.csv回放历史预测(去重保最后一次).

        只读需要的列并按目标分组向量化提取: 长期运行后文件百万行级,
        逐行iterrows的启动耗时会以分钟计.
        """
        name2tag = {t["name"]: t["tag"] for t in cfg["targets"].values()}
        need = {"时间", "目标"} | {f"+{h}min" for h in HORIZONS} \
            | {f"P10({h}min)" for h in HORIZONS} | {f"P90({h}min)" for h in HORIZONS}
        # 输出目录跟随config output.dir(与写入端一致); 模块级PRED_CSV留作默认
        od = (cfg.get("output") or {}).get("dir")
        pred_csv = PRED_CSV if (not od or str(od) == "output") \
            else (ROOT / str(od)).resolve() / "predictions.csv"
        if pred_csv.exists():
            try:
                df = pd.read_csv(pred_csv, usecols=lambda c: c in need,
                                 dtype={"时间": str}, encoding="utf-8-sig")
            except Exception as e:
                print(f"[ui] 历史预测加载失败: {e}")
                df = pd.DataFrame()
        else:
            df = pd.DataFrame()
        # 旧格式/坏文件防护: 时间/目标/任一预测列缺失都跳过回放 —— 缺预测列时
        # 空Series与定长掩码对齐产生含NA掩码, pandas 2.x下mask索引直接抛错,
        # UI整体起不来(比"无历史曲线"严重得多)
        if len(df) and not ({"时间", "目标"} <= set(df.columns)
                            and any(f"+{h}min" in df.columns for h in HORIZONS)):
            print("[ui] predictions.csv列不完整(旧格式?), 跳过历史回放")
            df = pd.DataFrame()
        names = [n for n in (df["目标"].dropna().unique() if len(df) else [])
                 if n in name2tag]
        for name in names:
            sub = df[df["目标"] == name]
            t = STATE.targets.setdefault(name, _new_target())
            try:
                t0 = pd.to_datetime(sub["时间"], errors="coerce")
                t0 = t0.map(lambda x: epoch_min(x) if pd.notna(x) else None)
            except Exception:
                continue
            for h in HORIZONS:
                if f"+{h}min" not in sub.columns:
                    continue   # 该视野列缺失(更旧格式): 该线无历史, 不对齐掩码
                v = pd.to_numeric(sub[f"+{h}min"], errors="coerce")
                ok = v.notna() & t0.notna()
                pts = sorted({(int(a), round(float(b), 3))
                              for a, b in zip(t0[ok] + h, v[ok])})
                t["preds"][h].extend(pts[-2400:])
                # 区间历史(2026-09-07: 画P90包络; 旧文件无该列时静默无历史)
                for pre, key in (("P10", "p10s"), ("P90", "p90s")):
                    c = f"{pre}({h}min)"
                    if c not in sub.columns:
                        continue
                    vq = pd.to_numeric(sub[c], errors="coerce")
                    okq = vq.notna() & t0.notna()
                    qpts = sorted({(int(a), round(float(b), 3))
                                   for a, b in zip(t0[okq] + h, vq[okq])})
                    t[key][h].extend(qpts[-INT_MAXLEN:])


STATE = UiState()
TRAY = None       # --tray 模式下的托盘实例(main里赋值; 引擎线程死亡时发气泡)


def _engine_error_balloon(msg):
    """引擎转error时托盘气泡一次(红图标+ui.log之外的可感知通道, 只发一次)."""
    if TRAY is not None:
        try:
            TRAY.balloon("预测引擎异常", msg[:200])
        except Exception:
            pass


def update_state(res, wide, cfg):
    """引擎每轮调用: 更新实测/预测序列."""
    name2tag = {t["name"]: t["tag"] for t in cfg["targets"].values()}
    with STATE.lock:
        STATE.rounds += 1
        STATE.last_ts = epoch_min(wide.index.max())
        STATE.stale = None    # 本轮健康, 清除停滞标记
        tail = wide.iloc[-240:]
        for name, tag in name2tag.items():
            t = STATE.targets.setdefault(name, _new_target())
            if tag in wide.columns:
                s = tail[tag].dropna()
                got = {(epoch_min(k), round(float(v), 3)) for k, v in s.items()}
                t["actual"].extend(sorted(got - set(t["actual"])))
                t["actual"] = deque(sorted(set(t["actual"]))[-2400:], maxlen=2400)
        # 主汽压设定线
        if U(cfg, "MPSP") in wide.columns and "主汽压" in STATE.targets:
            sp = tail[U(cfg, "MPSP")].dropna()
            got = {(epoch_min(k), round(float(v), 3)) for k, v in sp.items()}
            d = STATE.targets["主汽压"]["setpoint"]
            d.extend(sorted(got - set(d)))
            STATE.targets["主汽压"]["setpoint"] = deque(sorted(set(d))[-2400:], maxlen=2400)
        # 本轮预测
        prec_seen = ""
        seen = set()
        for _, r in res.iterrows():
            name = r["目标"]
            if name not in name2tag:
                continue
            seen.add(name)
            if not prec_seen and "工况征兆" in r and pd.notna(r.get("工况征兆")):
                prec_seen = str(r["工况征兆"])   # 单元级, 各行同值, 取首个
            # 越线概率(2026-09-18, 提示级): 分类器概率随行透出(无则清空, 缺测
            # 不残留上一轮的旧概率)
            STATE.cls_now[name] = (round(float(r["越线概率"]), 3)
                                   if "越线概率" in r and pd.notna(r.get("越线概率"))
                                   else None)
            t = STATE.targets[name]
            t0 = epoch_min(pd.Timestamp(r["时间"]))
            if not t["actual"] or t0 > t["actual"][-1][0]:
                cur = float(r["当前值"])
                t["actual"].append((t0, round(cur, 3)))
            for h in HORIZONS:
                v = r.get(f"+{h}min")
                if pd.notna(v):
                    t["preds"][h] = _upsert(t["preds"][h], (t0 + h, round(float(v), 3)))
                # 区间序列(2026-09-07): P90包络画图用, 与预测线同口径对齐到期时刻
                q10, q90 = r.get(f"P10({h}min)"), r.get(f"P90({h}min)")
                if pd.notna(q10):
                    t["p10s"][h] = _upsert(t["p10s"][h], (t0 + h, round(float(q10), 3)))
                if pd.notna(q90):
                    t["p90s"][h] = _upsert(t["p90s"][h], (t0 + h, round(float(q90), 3)))
            STATE.alarm_now[name] = str(r.get("报警", "") or "")
            STATE.risk_now[name] = str(r.get("考核风险", "") or "")
            STATE.note_now[name] = str(r.get("预警提示", "") or "")
            ints = {}
            for h in HORIZONS:
                p10, p90 = r.get(f"P10({h}min)"), r.get(f"P90({h}min)")
                if pd.notna(p10) and pd.notna(p90):
                    ints[str(h)] = [round(float(p10), 2), round(float(p90), 2)]
            STATE.int_now[name] = ints
        # 本轮缺席的目标(坏点清洗/缺数致predict跳过该目标): 清残留的报警/提示/
        # 越线概率/考核风险/区间文本, 否则横幅无限期显示旧报警(横幅显示条件含
        # risk, 三个字段漏一个都会残留; 2026-09-24二轮审查+三轮补全)
        for name in list(STATE.alarm_now):
            if name not in seen:
                STATE.alarm_now[name] = ""
                STATE.note_now[name] = ""
                STATE.cls_now[name] = None
                STATE.risk_now[name] = ""
                STATE.int_now[name] = {}
        if prec_seen:
            STATE.prec_now = prec_seen


def _upsert(deq, item):
    d = {t: v for t, v in deq}
    d[item[0]] = item[1]
    # 继承源队列maxlen: 区间序列(720)与预测线(2400)共用本函数, 硬编码会撑爆JSON载荷
    n = deq.maxlen or 2400
    return deque(sorted(d.items())[-n:], maxlen=n)


# ------------------------------------------------------------------ 引擎线程
def engine_loop(cfg, args, pred_holder):
    try:
        pred = pl.LivePredictor(cfg)
        pred_holder["pred"] = pred
        # 有序清单(而非set): rolling.csv按列追加, 列序必须跨进程稳定
        tagset = list(dict.fromkeys(pred.taglist["tag"].astype(str)))
        source = make_source(cfg, tagset, realtime=args.realtime, speed=args.speed)
        STATE.mode = cfg["pi"].get("mode", "?")
        interval = args.interval if args.interval else cfg["pi"].get("poll_sec", 60)
        write_every = max(1, int(round(60.0 / max(interval, 0.05))))  # 约每"模拟1小时"落盘一次
        # rolling落档步长必须小于取数窗口: 快速回放(--interval 0.2)时write_every//2=150轮
        # 已超过120行窗口, 两次落档之间的行会被窗口甩掉, rolling.csv留周期性永久空洞
        hist_win = int(cfg["features"]["hist_window_min"]) + 30
        append_every = max(1, min(write_every // 2, max(1, hist_win // 2)))
        STATE.engine_status = "running"
        print(f"[ui] 引擎启动 mode={STATE.mode} interval={interval:.2f}s "
              f"(输出落盘每{write_every}轮, rolling落档每{append_every}轮)")
        # 事件触发重算(2026-09-09 B/C): 侧线程命中阀位阶跃/AUTO跳变时set唤醒,
        # 引擎sleep改为wake.wait, 反应从"下一次常规轮"提前到触发后~poll_sec秒
        wake = threading.Event()
        pl.start_trigger_thread(cfg, pred, wake=wake)
        i = 0
        err_streak = 0
        while True:
            try:
                out = pl.run_once(pred, source, cfg,
                                  append_hist=(i % append_every == 0),
                                  write_out=(i % write_every == 0),
                                  quiet=(interval < 5))
                err_streak = 0
                if out is None:
                    with STATE.lock:
                        STATE.stale = getattr(pred, "_stale", None)
                    wake.wait(timeout=max(interval, 1.0))
                    wake.clear()
                    continue
                res, wide = out
                update_state(res, wide, cfg)
            except StopIteration as e:
                STATE.engine_status, STATE.engine_msg = "finished", str(e)
                print(f"[ui] {e}")
                try:
                    pred._save_state()
                except Exception:
                    pass
                return
            except Exception as e:
                # 连续多轮失败必须反映到状态灯: 否则predictions.csv损坏等持续故障
                # 下界面仍显示"运行中", 现场无从察觉(单轮抖动不置错).
                # FileNotFoundError同样走此路径(excel工作簿被另存/自动保存时的
                # 毫秒级重命名窗口), 引擎线程不能因此死亡
                err_streak += 1
                STATE.engine_msg = f"{type(e).__name__}: {e}"
                if err_streak >= 5:
                    if STATE.engine_status != "error":
                        STATE.engine_status = "error"
                        _engine_error_balloon(STATE.engine_msg)  # 只在转error那一次发
                print(f"[ui][error] ({err_streak}连续) {STATE.engine_msg}")
            i += 1
            wake.wait(timeout=max(interval, 0.05))
            wake.clear()
    except Exception as e:
        STATE.engine_status, STATE.engine_msg = "error", str(e)
        _engine_error_balloon(str(e))
        print(f"[ui][fatal] {e}")


# ------------------------------------------------------------------ 自动重训线程
def retrain_loop(retrainer, pred_holder):
    """轮询AutoRetrainer(周期+精度触发; 30s粒度让"立即重训"按钮响应快)."""
    while True:
        try:
            retrainer.maybe_retrain(pred_holder.get("pred"))
        except Exception as e:
            print(f"[ui][retrain] 异常: {e}")
        time.sleep(30)


# ------------------------------------------------------------------ HTTP服务
def build_state_json(cfg):
    with STATE.lock:
        out = {"ok": True, "status": STATE.engine_status, "msg": STATE.engine_msg,
               "mode": STATE.mode, "rounds": STATE.rounds,
               "now": STATE.last_ts, "stale": STATE.stale, "targets": [],
               "precursor": STATE.prec_now}
        # 越线分类器(2026-09-18): 卡片chip用; 阈值随模型热加载而变, 从引擎实例取
        _p = ENGINE.get("pred")
        _oc = getattr(_p, "overcls", None) if _p is not None else None
        out["over_cls"] = {
            "enabled": bool(_oc and _oc.enabled),
            "thr": (_oc.thr if _oc else {}),
            "h": int((cfg.get("over_cls") or {}).get("horizon_min", 15))}
        # 自动重训状态(设置面板+横幅用); acc_on=精度触发(与周期days解耦, 2026-09-07)
        r = RETRAINER
        out["retrain"] = {
            "enabled": bool(r and r.days > 0), "days": r.days if r else 0,
            "at": r.at_str if r else "",
            "acc_on": bool(r and r.acc_on),
            "status": r.status if r else "off", "msg": r.msg if r else "",
            "last_run": str(r.last_run)[:19] if (r and r.last_run is not None) else ""}
        name2cfg = {t["name"]: t for t in cfg["targets"].values()}
        # 卡片隐藏(2026-09-13): 只滤UI展示, 引擎照常预测/落档/日报/重训 ——
        # 汽包压力默认不显示卡片(用户决定; 无报警无考核, 卡片信息量低)
        hide = set((cfg.get("ui") or {}).get("hide_cards") or [])
        name2key_ = {tc["name"]: k for k, tc in cfg["targets"].items()}
        for name, t in STATE.targets.items():
            if name2key_.get(name) in hide:
                continue
            tc = name2cfg.get(name, {})
            item = {"name": name, "unit": tc.get("unit", ""),
                    "alarm_hi": tc.get("alarm_hi"),
                    "alarm": STATE.alarm_now.get(name, ""),
                    "risk": STATE.risk_now.get(name, ""),
                    "note": STATE.note_now.get(name, ""),
                    "cls_prob": STATE.cls_now.get(name),
                    "int_now": STATE.int_now.get(name, {})}
            # 该目标的分类器阈值(机侧考核目标与炉侧标签通道都映射; 非汽温为None)
            _t2c = tag2cls_map(cfg)
            item["cls_thr"] = (_oc.thr.get(_t2c.get(tc.get("tag")))
                               if _oc and _oc.enabled else None)
            actual = list(t["actual"])
            item["actual"] = actual
            item["now"] = actual[-1][1] if actual else None
            item["preds"] = {str(h): list(t["preds"][h]) for h in HORIZONS}
            item["p10s"] = {str(h): list(t["p10s"][h]) for h in HORIZONS}
            item["p90s"] = {str(h): list(t["p90s"][h]) for h in HORIZONS}
            # 实测越线分钟计数(2026-09-07专篇): 中位预测曲线收缩峰值"看起来从没超",
            # 越线事实必须独立于预测曲线直读展示(近24h: 越线分钟数/事件数)
            hi = tc.get("alarm_hi")
            if hi is not None and actual and STATE.last_ts:
                cut = STATE.last_ts - 24 * 60
                flags = [v > hi for tt, v in actual if tt >= cut]
                if flags:
                    item["over"] = {
                        "min": int(sum(flags)),
                        "evt": int(sum(1 for i, x in enumerate(flags)
                                       if x and (i == 0 or not flags[i - 1])))}
            # 最新预测落点(每条预测线的末尾即当前时刻作出的预测)
            item["pred_now"] = {}
            for h in HORIZONS:
                s = t["preds"][h]
                now_h = STATE.last_ts + h if STATE.last_ts else None
                if s and now_h and s[-1][0] == now_h:
                    item["pred_now"][str(h)] = s[-1][1]
            if name == "主汽压":
                item["setpoint"] = list(t["setpoint"])
            out["targets"].append(item)
        # 滚动准确率自评(近24h到期核验指标), 由引擎的评分记忆计算
        acc = {}
        pred = ENGINE.get("pred")
        # 操作建议(advisor: 超温/低温对策, 引擎每轮更新)
        adv = getattr(pred, "last_advice", None) if pred is not None else None
        out["advice"] = adv if isinstance(adv, dict) else {}
        if pred is not None:
            try:
                acc = pred.rolling_metrics(24)
            except Exception:
                acc = {}
        name2key = {tc["name"]: key for key, tc in cfg["targets"].items()}
        acfg = cfg.get("assessment", {})
        optimal = acfg.get("optimal_band", [541.0, 545.0])
        for item in out["targets"]:
            key = name2key.get(item["name"])
            item["acc"] = {}
            if key:
                for h in HORIZONS:
                    d = acc.get(f"{key}_h{h}")
                    if d:
                        item["acc"][str(h)] = d
                # 考核引擎状态(仅主/再热汽温通道)
                pred_inst = ENGINE.get("pred")
                if pred_inst is not None and key in pred_inst.risk.channels:
                    eng = pred_inst.risk
                    s = eng.st.get(key)
                    if s and s.get("last_t"):
                        pen, detail = eng._penalty(s, eng.channels[key])
                        item["assess"] = {
                            "penalty": pen, "detail": detail,
                            "cum": s["cum"],
                            "run_now": s["cur_run"] if s["cur_band"] == 0 else 0,
                            "run_max": max(s["runs"] + [s["cur_run"]]),
                            "shift_min": s["shift_min"], "shift_id": s["shift_id"],
                        }
                        item["optimal_band"] = optimal if "汽温" in item["name"] else None
        # 报警对账口径(2026-09-24 M4): 与报警通道同源的超温命中 —— alarm_log成警
        # 行到期回填"报警后verify_min(15min)窗口实测峰值>=alarm_hi"的兑现率;
        # 区别于中位预测口径(中位在峰值系统性收缩, over_alarm恒0无分母). 对账
        # 文件缺失/列名变化不阻塞界面(UI回落中位口径); 漏报沿用中位口径
        # over_miss(最长视野)作对照 —— alarm_log只记成警行, 报警口径自身无漏报数
        try:
            alf = ROOT / cfg["output"]["dir"] / "alarm_log.csv"
            if alf.exists() and alf.stat().st_size > 0:
                adf = pd.read_csv(alf, encoding="utf-8-sig",
                                  usecols=["数据时间", "目标", "状态", "越线"], dtype=str)
                done = adf[adf["状态"] == "已核"]
                if len(done):
                    ts = pd.to_datetime(done["数据时间"], format="mixed", errors="coerce")
                    ok = ts.notna()
                    if STATE.last_ts is None:
                        ok &= False   # 首轮数据未到, 无时间锚, 不出acc2(等下轮)
                    else:
                        # 近24h锚数据时间(与over计数/rolling_metrics同基准, 回放
                        # 模式数据时间在过去, 不能用墙钟)
                        cut = datetime.datetime.fromtimestamp(
                            (STATE.last_ts - 24 * 60) * 60)
                        ok &= ts >= cut
                    done = done[ok]
                for item in out["targets"]:
                    s = done[done["目标"] == item["name"]]["越线"]
                    n = int(s.notna().sum())
                    if not n:
                        continue
                    key = name2key.get(item["name"])
                    miss = int((acc.get(f"{key}_h{HORIZONS[-1]}") or {})
                               .get("over_miss") or 0)
                    hit = int((s == "是").sum())
                    item["acc2"] = {"n": n, "hit": hit, "miss": miss,
                                    "hit_pct": round(hit / n * 100, 1)}
        except Exception:
            pass
        # default=str: numpy标量/时间等不可序列化值转字符串而不是抛异常杀死整个
        # 接口(此前某类工况首次触发advice/assess新路径时json.dumps直接TypeError,
        # 页面从此一直"服务断开", 09-22)
        return json.dumps(out, ensure_ascii=False, default=str)


PAGE = r"""<!DOCTYPE html>
<html lang="zh"><head><meta charset="utf-8">
<title>锅炉汽温/汽压短时预测</title>
<style>
:root{--bg:#0e1521;--card:#16202f;--line:#243247;--txt:#dbe7f5;--dim:#7d93b0;
--acc:#7ec8ff;--p5:#ffd166;--p10:#ff9f43;--p15:#d789ff;--bad:#ff5252;--ok:#39d98a}
*{box-sizing:border-box;margin:0;padding:0}
body{background:var(--bg);color:var(--txt);font:14px/1.5 "Microsoft YaHei",system-ui,sans-serif;padding:14px}
header{display:flex;align-items:center;gap:14px;margin-bottom:10px;flex-wrap:wrap}
h1{font-size:17px;font-weight:600}
.dot{width:9px;height:9px;border-radius:50%;display:inline-block;margin-right:5px}
.st-run{background:var(--ok)}.st-err{background:var(--bad)}.st-fin{background:var(--dim)}.st-start{background:var(--p10)}
#meta{color:var(--dim);font-size:12px}
#banner{display:none;background:#3a1418;border:1px solid var(--bad);color:#ffb3b3;
padding:8px 12px;border-radius:8px;margin-bottom:10px;font-size:13px}
#precbox{display:none;border-radius:8px;padding:7px 12px;margin-bottom:10px;
font-size:13px;border:1px solid var(--line);background:#131c2b}
#precbox .pl{font-weight:600;margin-right:8px}
#precbox.warn{border-color:#ffb74d;color:#ffd9a0;background:#2b2010}
#precbox.bad{border-color:var(--bad);color:#ffb3b3;background:#3a1418}
#rbanner{display:none;background:#12283a;border:1px solid var(--acc);color:#a8d8ff;
padding:8px 12px;border-radius:8px;margin-bottom:10px;font-size:13px}
#rebox{margin-left:auto;display:flex;gap:8px;align-items:center;font-size:12.5px;color:var(--dim)}
#rebox button{background:#1d2a3d;border:1px solid var(--line);color:var(--txt);
border-radius:6px;padding:3px 10px;font-size:12px;cursor:pointer}
#rebox button:hover{border-color:var(--acc)}
#rebox select{background:#1d2a3d;border:1px solid var(--line);color:var(--txt);
border-radius:6px;padding:2px 4px;font-size:12px}
#rebox input[type=time]{background:#1d2a3d;border:1px solid var(--line);color:var(--txt);
border-radius:6px;padding:2px 4px;font-size:12px;width:74px}
#reAtLbl{display:flex;align-items:center;gap:4px}
#reStat{font-size:11.5px;max-width:340px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(430px,1fr));gap:12px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px}
.chead{display:flex;align-items:baseline;gap:10px;margin-bottom:2px}
.tname{font-weight:600;font-size:15px}
.cval{font-size:26px;font-weight:700;color:var(--acc);font-variant-numeric:tabular-nums}
.cunit{color:var(--dim);font-size:12px}
.chips{display:flex;gap:8px;margin:4px 0 6px;flex-wrap:wrap}
.chip{background:#1d2a3d;border-radius:7px;padding:3px 9px;font-size:12.5px;font-variant-numeric:tabular-nums}
.chip b{font-weight:600}
.chip .d{margin-left:5px;font-size:11.5px}
.up{color:var(--bad)}.dn{color:var(--ok)}
.metrics{font-size:11.5px;color:var(--dim);margin:0 0 2px;font-variant-numeric:tabular-nums;min-height:15px}
.metrics b{color:var(--txt);font-weight:600}
.assess{font-size:11.5px;margin:0 0 8px;min-height:15px;font-variant-numeric:tabular-nums}
.assess .ok{color:var(--ok)}.assess .warn{color:#ffb74d}.assess .bad{color:var(--bad)}
canvas{width:100%;height:250px;display:block}
.legend{display:flex;gap:14px;color:var(--dim);font-size:11.5px;margin-top:5px}
.legend i{display:inline-block;width:16px;height:3px;border-radius:2px;margin-right:4px;vertical-align:middle}
#advicePanel{background:var(--card);border:1px solid var(--line);border-radius:10px;
padding:12px 14px;margin-top:12px;display:none}
.ahead{font-weight:600;font-size:15px;margin-bottom:2px}
.asub{color:var(--dim);font-size:11.5px;font-weight:400;margin-left:10px}
.asec{background:#131c2b;border-radius:8px;padding:8px 12px;margin-top:8px;font-size:13px}
.asec.over{border-left:3px solid var(--bad)}
.asec.under{border-left:3px solid var(--acc)}
.asec.ok{border-left:3px solid var(--ok)}
.arow{margin:2px 0}
.abadge{font-size:11px;border-radius:5px;padding:1px 7px;margin:0 6px;white-space:nowrap}
.abadge.over{background:#3a1418;color:#ffb3b3;border:1px solid var(--bad)}
.abadge.under{background:#12283a;color:#a8d8ff;border:1px solid var(--acc)}
.atrig{color:#ffb74d;font-size:12px}
.atab{border-collapse:collapse;margin:6px 0;width:100%;font-variant-numeric:tabular-nums}
.atab th,.atab td{border:1px solid var(--line);padding:4px 8px;text-align:left;font-size:12.5px}
.atab th{color:var(--dim);font-weight:500;background:#1a2536;white-space:nowrap}
.anote{color:var(--dim);font-size:12px;margin:2px 0}
.actx{color:var(--dim);font-size:11.5px;margin-top:5px;border-top:1px dashed var(--line);
padding-top:5px;font-variant-numeric:tabular-nums}
.ah{color:var(--p10)}
.ap9{color:var(--dim);font-size:11px}
.agood{color:var(--ok)}.abad2{color:var(--bad)}
.amax{color:#ffb74d;font-size:11px}
</style></head><body>
<header><h1>锅炉汽温/汽压 短时预测（__HLIST__分钟）</h1>
<span><span class="dot" id="stdot"></span><span id="sttxt">连接中…</span></span>
<span id="meta"></span>
<span id="rebox">
<label><input type="checkbox" id="reOn">自动重训</label>
<select id="reDays"><option value="1">每天</option><option value="2">每2天</option>
<option value="3">每3天</option><option value="7">每周</option></select>
<label id="reAtLbl" title="定时到点触发: 每天该时刻检查周期(如04:00=每天凌晨四点重训),&#10;错过不白天补跑; 清空=距上次重训满周期即触发">于<input type="time" id="reAt"></label>
<button id="reNow">立即重训</button><span id="reStat"></span></span></header>
<div id="banner"></div>
<div id="precbox"></div>
<div id="rbanner"></div>
<div class="grid" id="grid"></div>
<div id="advicePanel"></div>
<script>
const H=__HORIZONS__, HC=__HC__;
let cache={targets:[]};
function fmtT(m){const d=new Date(m*60000);return String(d.getHours()).padStart(2,"0")+":"+String(d.getMinutes()).padStart(2,"0")}
async function tick(){
  try{
    const r=await fetch("/api/state"); const j=await r.json();
    if(j.ok===false){
      // 服务端/api/state异常(09-22): 保留画面, 横幅显示确切原因, 详情在
      // output/ui_error.log —— 区别于catch分支(真连不上=进程死/网络断)
      const d=document.getElementById("stdot"),t=document.getElementById("sttxt");
      d.className="dot st-err"; t.textContent="接口异常"; t.title=j.msg||"";
      const b=document.getElementById("banner");
      b.style.display="block"; b.textContent="⛔ 数据接口异常: "+(j.msg||"?")+"（已停止刷新; 详情见服务器 output/ui_error.log）";
      return;
    }
    cache=j; render();
  }catch(e){document.getElementById("sttxt").textContent="服务断开";}
}
setInterval(tick,5000); tick();
function reMsg(s){
  const r=s.retrain; if(!r) return "";
  const st={off:"关",idle:"待命",running:"重训中…",done:"完成",failed:"失败"}[r.status]||r.status;
  let t="自动重训: "+((r.enabled?("每"+r.days+"天"+(r.at?(" "+r.at+"定时"):"")):"周期关")
    +(r.acc_on?" · 精度触发开(短窗+偏置)":" · 精度触发关"))+" · "+st;
  if(r.last_run) t+=" · 上次 "+r.last_run.slice(5,16);
  if(r.msg&&r.status!=="running") t+=" · "+r.msg;
  return t;
}
function render(){
  const s=cache;
  const dot=document.getElementById("stdot"), txt=document.getElementById("sttxt");
  const cls={running:"st-run",error:"st-err",finished:"st-fin",starting:"st-start"}[s.status]||"st-fin";
  dot.className="dot "+cls;
  txt.textContent={running:"运行中",finished:"回放结束",error:"引擎错误",starting:"启动中"}[s.status]||s.status;
  if(s.msg&&s.status==="error") txt.title=s.msg;
  document.getElementById("meta").textContent=
    (s.now?("数据时间 "+fmtT(s.now)+"  ·  "):"")+"取数模式 "+(s.mode||"-")+"  ·  第"+(s.rounds||0)+"轮";
  const rb=document.getElementById("rbanner");
  if(s.retrain&&s.retrain.status==="running"){
    rb.style.display="block";
    rb.textContent="🔄 自动重训进行中"+(s.retrain.msg?("（"+s.retrain.msg+"）"):"")+
      " —— 子进程读rolling快照训练，完成后自动热加载新模型，预测不停机";
  } else rb.style.display="none";
  const rs=document.getElementById("reStat");
  if(rs) rs.textContent=reMsg(s);
  const reOn=document.getElementById("reOn"), reD=document.getElementById("reDays"),
        reA=document.getElementById("reAt");
  if(reOn&&document.activeElement!==reOn) reOn.checked=!!(s.retrain&&s.retrain.enabled);
  if(reD&&document.activeElement!==reD&&s.retrain&&s.retrain.days>0) reD.value=String(s.retrain.days);
  if(reA&&document.activeElement!==reA&&s.retrain) reA.value=s.retrain.at||"";
  const banners=[];
  if(s.stale&&s.stale.problems&&s.stale.problems.length)
    banners.push("⛔ 数据停滞守卫: "+s.stale.problems.join("；")+
      "（数据时间 "+(s.stale.asof||"-")+"，已暂停预测与落档，等待数据恢复）");
  const alarms=(s.targets||[]).filter(t=>t.alarm||t.risk||t.note);
  if(alarms.length)
    banners.push("⚠ "+alarms.map(t=>"【"+t.name+"】"+[t.alarm,t.risk,t.note].filter(x=>x).join("；")).join("　"));
  const b=document.getElementById("banner");
  if(banners.length){b.style.display="block";b.innerHTML=banners.join("<br>");}
  else b.style.display="none";
  // 工况征兆状态条(2026-09-15阶段1): 提示级chip, "高危/注意"措辞区别于报警横幅;
  // 纯追加元素, 不挪现有卡片布局
  const pb=document.getElementById("precbox");
  if(pb){
    const pc=s.precursor||"";
    const lv=pc.startsWith("高危")?"bad":pc.startsWith("注意")?"warn":"";
    if(lv){
      pb.className=lv; pb.style.display="block";
      pb.innerHTML=`<span class="pl">⚙ 工况征兆·${pc.split("(")[0]}</span>`+
        (pc.includes("(")?`<span>${pc.slice(pc.indexOf("(")+1,-1)}</span>`+
        `<span style="opacity:.65">（提示级, 非报警; 升负荷叠加工况, 高危=命中≥2条）</span>`:"");
    } else pb.style.display="none";
  }
  const grid=document.getElementById("grid");
  if(!grid.dataset.keys||grid.dataset.keys!==((s.targets||[]).map(t=>t.name).join(","))){
    grid.innerHTML=""; grid.dataset.keys=(s.targets||[]).map(t=>t.name).join(",");
    (s.targets||[]).forEach(t=>{
      const c=document.createElement("div"); c.className="card"; c.id="card_"+t.name;
      c.innerHTML=`<div class="chead"><span class="tname">${t.name}</span>
        <span class="cval" id="v_${t.name}">--</span><span class="cunit">${t.unit||""}</span></div>
        <div class="chips" id="ch_${t.name}"></div>
        <div class="metrics" id="iv_${t.name}"></div>
        <div class="metrics" id="ov_${t.name}"></div>
        <div class="metrics" id="m_${t.name}"></div>
        <div class="assess" id="as_${t.name}"></div>
        <canvas id="cv_${t.name}"></canvas>
        <div class="legend"><span><i style="background:#7ec8ff"></i>实测</span>`+
        H.map(h=>`<span><i style="background:${HC[h]}"></i>+${h}min预测</span>`).join("")+
        `<span><i style="background:#44546c;opacity:.55"></i>P10~P90区间(在线再校准)</span>`+
        (t.name==="主汽压"?`<span><i style="background:#8a97a8"></i>设定</span>`:"")+
        `<span><i style="background:transparent;border-top:2px dashed #ff5252;height:0"></i>报警线</span></div>`;
      grid.appendChild(c);
    });
  }
  (s.targets||[]).forEach(t=>{t._oc=s.over_cls;updateCard(t,s.now);});
  renderAdvice(s);
}
function renderAdvice(s){
  const box=document.getElementById("advicePanel");
  if(!box) return;
  const a=s.advice||{}, names=Object.keys(a);
  if(!names.length){box.style.display="none";return;}
  let html=`<div class="ahead">🛠 操作建议`+
    `<span class="asub">模型反演: 假设调整即刻执行并保持, 与不调整的各视野(3/5min)预测之差=预期收益; `+
    `最小调整量优先, 执行后观察5~10min预测响应再追加</span></div>`;
  names.forEach(n=>{
    const d=a[n];
    const meta={over:["超温对策","over"],under:["提温对策","under"]}[d.level]||["","ok"];
    html+=`<div class="asec ${meta[1]}">`;
    if(d.level==="ok"){
      const b=d.base||{}, vs=Object.values(b);
      const rg=vs.length?Math.min(...vs).toFixed(1)+"~"+Math.max(...vs).toFixed(1):"--";
      html+=`<div class="arow"><b>${n}</b> 预测${rg}℃ 在受控范围, 无定量调整建议</div>`;
      // 工况征兆联动(2026-09-15阶段2): ok级也渲染notes —— 高危工况的预控建议
      // 恰恰出现在预测还没过线的时候(提前量13~14min的意义所在)
      (d.notes||[]).forEach(x=>html+=`<div class="anote">· ${x}</div>`);
    }else{
      html+=`<div class="arow"><b>${n}</b><span class="abadge ${meta[1]}">${meta[0]}</span>`+
            `<span class="atrig">${d.trigger||""}</span></div>`;
      if((d.levers||[]).length){
        html+=`<table class="atab"><tr><th>调整手段</th><th>当前</th><th>建议值</th>`+
              `<th>调整量</th><th>预期效果(预测/P90)</th></tr>`;
        d.levers.forEach(l=>{
          const eff=Object.keys(l.cf||{}).map(h=>{
            const b=(d.base||{})[h], v=l.cf[h], e=(l.effect||{})[h];
            const down=d.level==="over";
            const good=(down&&v<b)||(!down&&v>b);
            const p9=(l.cf_p90||{})[h]!=null?` <span class="ap9">(P90 ${l.cf_p90[h]})</span>`:"";
            return `<span class="ah">+${h}min</span> ${b}→<b>${v}</b> `+
              `<span class="${good?"agood":"abad2"}">${down?"↓":"↑"}${e}</span>${p9}`;
          }).join(" · ");
          const src=l.source==="empirical"?"经验估算":"模型反演";
          html+=`<tr><td>${l.name} <span class="ap9">[${src}]</span></td><td>${l.current}</td>`+
                `<td><b>${l.suggest}</b> ${l.unit}</td>`+
                `<td>${l.delta>0?"+":""}${l.delta}</td>`+
                `<td>${eff}${l.reached?"":' <span class="amax">未达标,需叠加</span>'}</td></tr>`;
        });
        html+=`</table>`;
      }
      (d.notes||[]).forEach(x=>html+=`<div class="anote">· ${x}</div>`);
    }
    const c=d.context||{};
    const cs=Object.keys(c).map(k=>`${k} ${c[k]!=null?c[k]:"--"}`).join("　");
    if(cs) html+=`<div class="actx">工况快照: ${cs}</div>`;
    html+=`</div>`;
  });
  box.innerHTML=html; box.style.display="block";
}
document.addEventListener("DOMContentLoaded",()=>{
  const on=document.getElementById("reOn"), d=document.getElementById("reDays"),
        a=document.getElementById("reAt"), btn=document.getElementById("reNow");
  // 周期/定时一起提交当前面板快照: 三控件任一变化都POST {days, at}
  const post=()=>fetch("/api/retrain",{method:"POST",
    headers:{"Content-Type":"application/json"},
    body:JSON.stringify({days:on.checked?+d.value:0, at:a.value||""})});
  on.addEventListener("change",post);
  d.addEventListener("change",()=>{if(on.checked)post();});
  a.addEventListener("change",post);
  btn.addEventListener("click",()=>fetch("/api/retrain_now",{method:"POST"}));
});
function updateCard(t,now){
  const v=document.getElementById("v_"+t.name);
  if(v) v.textContent=(t.now!=null?t.now.toFixed(2):"--");
  const ch=document.getElementById("ch_"+t.name);
  if(ch){
    ch.innerHTML=H.map(h=>{
      const p=t.pred_now&&t.pred_now[String(h)];
      if(p==null) return `<span class="chip">+${h}min --</span>`;
      const d=t.now!=null?p-t.now:null;
      const dc=d==null?"":(d>0.001?`<span class="d up">▲${d.toFixed(2)}</span>`:d<-0.001?`<span class="d dn">▼${d.toFixed(2)}</span>`:`<span class="d">—</span>`);
      const hot=t.alarm_hi!=null&&p>=t.alarm_hi?' style="border-color:#ff5252"':"";
      return `<span class="chip"${hot}><b style="color:${HC[h]}">+${h}min</b> ${p.toFixed(2)}${dc}</span>`;
    }).join("")+
    // 越线概率chip(2026-09-18, 提示级): 分类器"15min内显著越线"概率, 过阈值红框
    // [bugfix 2026-09-22] 原文误用s.over_cls: s是render()局部变量, updateCard
    // 作用域不存在, 每张卡片渲染到此必抛ReferenceError, render后半段(曲线/自评/
    // 考核)全不画, tick的catch把异常显示成"服务断开"(09-18现场"绿灯+横幅+主汽温
    // 有值但无曲线"即此). render处已备t._oc=s.over_cls, 此处应读t._oc.
    ((t._oc&&t._oc.enabled&&t.cls_prob!=null)?
      ` <span class="chip"${(t.cls_thr!=null&&t.cls_prob>=t.cls_thr)?' style="border-color:#ffb74d;background:#2a2213"':""} title="二分类模型估计的未来${t._oc.h||15}min内显著越线概率(提示级, 非报警)"><b style="color:#ffb74d">越线${(t._oc.h||15)}min</b> ${(t.cls_prob*100).toFixed(0)}%</span>`:"");
  }
  const iv=document.getElementById("iv_"+t.name);
  if(iv){
    const a=t.int_now||{};
    const hs=H.filter(h=>a[String(h)]);
    if(hs.length){
      let html="区间·80%置信: "+hs.map(h=>{
        const q=a[String(h)];
        return `<span style="color:${HC[h]}">+${h}min</span> ${q[0].toFixed(1)}~${q[1].toFixed(1)}`;
      }).join(" · ")+" <span style='opacity:.7'>(P90≥报警线才报警, 连续2轮确认)</span>";
      const d5=(t.acc||{})["5"];
      if(d5&&d5.int_cov!=null)
        html+=` <span style='opacity:.75'>· 区间实测覆盖${d5.int_cov}%(目标80%)</span>`;
      iv.innerHTML=html;
    } else iv.innerHTML="";
    // 实测越线分钟计数(2026-09-07): 独立于预测曲线直读 —— 预测中位线收缩峰值时
    // "看起来从没超"是视觉误导, 越线事实必须显式可见
    const ov=document.getElementById("ov_"+t.name);
    if(ov){
      if(t.over){
        const bad=t.over.min>0;
        ov.innerHTML=`<span style="color:${bad?"var(--bad)":"var(--ok)"}">实测越线·近24h: `+
          `${bad?t.over.min+"min/"+t.over.evt+"次":"0"}</span>`+
          ` <span style='opacity:.6'>(考核锚点口径以日报为准)</span>`;
        ov.className="metrics";
      } else ov.innerHTML="";
    }
  }
  const mv=document.getElementById("m_"+t.name);
  if(mv){
    const a=t.acc||{};
    // [2026-09-24 M4] 超温命中主显报警对账口径(目标级, 整行只挂一次): alarm_log
    // 成警行到期回填的兑现率; 中位预测口径(中位在峰值系统性收缩, over_alarm恒0
    // 无分母)保留在accuracy_report/日报作对照, UI只在无对账数据时回落显示.
    // acc2独立于中位口径样本量门槛 —— 重启初期score未满30也照常显示(二轮审查)
    const d2=t.acc2;
    const hasA2=!!(d2&&d2.n>0);
    let av2="";
    if(hasA2){
      av2=` · <span title="成警后15min内实测峰值≥报警线为兑现(报警对账口径); 漏报数=中位口径对照(实测越线而预测未越线)">报警核实<b>${d2.hit_pct}%</b>(${d2.hit}兑现/${d2.n}成警)</span>`;
      if(d2.miss>0) av2+=` <span style="color:var(--bad)">漏报${d2.miss}条</span>`;
    }
    const hs=H.filter(h=>a[String(h)]);
    if(hs.length&&a[String(hs[0])].n>=30){
    mv.innerHTML="自评·近24h: "+hs.map(h=>{const d=a[String(h)];
        const good=d.improve_pct>=0;
        let ov="";
        if(!hasA2){
        // 超温命中(中位口径, 回落显示): 预测越过报警线(545)的样本中实测也越线的比例
        if(d.over_alarm>0) ov=` 超温命中<b>${d.over_hit}/${d.over_alarm}(${d.over_hit_pct}%)</b>`;
        else if(d.over_miss>0) ov=" 超温预警0";
        if(d.over_miss>0) ov+=` <span style="color:var(--bad)">漏报${d.over_miss}条</span>`;
        }
        return `+${h}min RMSE<b>${d.rmse}</b> 命中<b>${d.hit_pct}%</b> `+
          `<span style="color:${good?"var(--ok)":"var(--bad)"}">${good?"优于":"劣于"}基线${Math.abs(d.improve_pct)}%</span>`+ov;
      }).join(" · ")+av2+` <span style="opacity:.7">(n=${a[String(hs[0])].n})</span>`;
    }else{
      const n=a[String(H[0])]?a[String(H[0])].n:0;
      mv.innerHTML=`自评·近24h: 样本积累中(已核验${n}条, 需≥30)${av2}`;
    }
  }
  const av=document.getElementById("as_"+t.name);
  if(av){
    const a=t.assess;
    if(a){
      const cls=a.penalty>0?"bad":"ok";
      let txt=`考核·当班${a.shift_id||""}: `;
      if(a.penalty>0) txt+=`<span class="bad">拟扣${a.penalty}分</span>`;
      else txt+=`<span class="ok">无扣分</span>`;
      txt+=` · 超温累计${a.cum[0]}min(当前连续${a.run_now}/最长${a.run_max})`+
           (a.shift_min!=null?` · 最低${a.shift_min.toFixed(1)}℃`:"");
      if(a.detail&&a.detail.length) txt+=` · ${a.detail.join(";")}`;
      av.innerHTML=txt; av.className="assess "+cls;
    } else av.innerHTML="";
  }
  const cv=document.getElementById("cv_"+t.name);
  if(cv&&cv.clientWidth>0) draw(cv,t,now);
}
function draw(cv,t,now){
  const dpr=window.devicePixelRatio||1,w=cv.clientWidth,h=cv.clientHeight;
  cv.width=w*dpr;cv.height=h*dpr;
  const c=cv.getContext("2d");c.scale(dpr,dpr);c.clearRect(0,0,w,h);
  const futPad=Math.max(...H)+3;  // 横轴未来端=最长视野+3min余量(2026-10-21随[3,5]自适应, 原+18硬编码)
  const X0=(now||0)-120, X1=Math.max((now||0)+futPad, X0+130);
  let vals=[];
  const series=[["#7ec8ff",2,[],t.actual]];
  H.forEach(hh=>series.push([HC[hh],1.4,[4,3],(t.preds||{})[String(hh)]||[]]));
  if(t.setpoint) series.push(["#8a97a8",1.4,[5,4],t.setpoint]);
  // [2026-09-24 M2] 纵轴只统计可见窗口内的点(原:全部40h历史min/max, 屏幕只画
  // 最近2小时, 窗口外任何大波动/坏点持续撑轴40h); 窗口两端各留5min余量防线段端点出界
  const VX0=X0-5, VX1=X1+5;
  series.forEach(s=>{if(s[3])s[3].forEach(p=>{if(p[0]>=VX0&&p[0]<=VX1)vals.push(p[1])})});
  if(t.now!=null) vals.push(t.now);
  H.forEach(hh=>{const p=t.pred_now&&t.pred_now[String(hh)];if(p!=null)vals.push(p)});
  // [2026-09-24 M2] 离群剔除: 以可见窗口值中位数为锚, 偏离超容差的点不进纵轴
  // (兜底M1之前已进内存序列的历史坏点; 容差只拦物理不可能量级, 温度40C/压力6MPa,
  // 窗口内真实大波动(深调峰掉温)远小于容差不受影响; 被剔除的点仍画, 只不参与
  // 纵轴计算 —— 离群点画到图外是可接受的降级)
  if(vals.length>8){
    const sorted=[...vals].sort((a,b)=>a-b), med=sorted[sorted.length>>1];
    const tol=(t.unit==="MPa")?6:40;
    vals=vals.filter(v=>Math.abs(v-med)<=tol);
  }
  let ymin=Math.min(...vals),ymax=Math.max(...vals);
  if(!isFinite(ymin)){ymin=0;ymax=1}
  if(ymax-ymin<0.8){const m=(ymax+ymin)/2;ymin=m-0.5;ymax=m+0.5}
  const ob=t.optimal_band;   // 最佳运行带(541~545)纳入纵轴并画绿色带
  if(ob){ymin=Math.min(ymin,ob[0]-0.3);ymax=Math.max(ymax,ob[1]+0.3);}
  const pad=(ymax-ymin)*0.12;ymin-=pad;ymax+=pad;
  const L=46,R=12,T=10,B=22;
  const X=x=>L+(x-X0)/(X1-X0)*(w-L-R), Y=v=>T+(1-(v-ymin)/(ymax-ymin))*(h-T-B);
  c.font="11px Consolas,monospace";c.textBaseline="middle";
  for(let i=0;i<=4;i++){const v=ymin+(ymax-ymin)*i/4,y=Y(v);
    c.strokeStyle="#1e2c40";c.beginPath();c.moveTo(L,y);c.lineTo(w-R,y);c.stroke();
    c.fillStyle="#7d93b0";c.fillText(v.toFixed(1),4,y);}
  c.textAlign="center";
  for(let m=Math.ceil(X0/30)*30;m<=X1;m+=30){const x=X(m);
    c.strokeStyle="#182638";c.beginPath();c.moveTo(x,T);c.lineTo(x,h-B);c.stroke();
    c.fillStyle="#7d93b0";c.fillText(fmtT(m),x,h-10);}
  const line=(pts,col,wd,dash)=>{
    if(!pts||pts.length<2)return;
    c.strokeStyle=col;c.lineWidth=wd;if(dash)c.setLineDash(dash);else c.setLineDash([]);
    c.beginPath();let started=false;
    pts.forEach(p=>{const x=X(p[0]),y=Y(p[1]);
      if(!started){c.moveTo(x,y);started=true}else c.lineTo(x,y)});
    c.stroke();c.setLineDash([]);};
  if(t.setpoint) line(t.setpoint,"#8a97a8",1.4,[5,4]);
  if(ob){const y1=Y(ob[1]),y2=Y(ob[0]);
    c.fillStyle="rgba(57,217,138,0.10)";c.fillRect(L,y1,w-L-R,y2-y1);
    c.strokeStyle="rgba(57,217,138,0.45)";c.setLineDash([3,4]);c.lineWidth=1;
    c.beginPath();c.moveTo(L,y1);c.lineTo(w-R,y1);c.moveTo(L,y2);c.lineTo(w-R,y2);c.stroke();
    c.setLineDash([]);c.fillStyle="rgba(57,217,138,0.9)";c.textAlign="left";
    c.font="10px Consolas,monospace";c.fillText("最佳带"+ob[0]+"~"+ob[1],L+4,y1+11);
    c.font="11px Consolas,monospace";}
  // P10~P90区间包络(2026-09-07专篇): 中位预测线之外必须同时画不确定度包络,
  // 否则"预测从不过线"的视觉印象掩盖真实越线风险; 各视野10%透明度叠画
  H.forEach(hh=>{
    const lo=(t.p10s||{})[String(hh)]||[], up=(t.p90s||{})[String(hh)]||[];
    if(lo.length<2||up.length<2)return;
    c.beginPath();
    lo.forEach((p,i)=>{const x=X(p[0]),y=Y(p[1]); i?c.lineTo(x,y):c.moveTo(x,y);});
    for(let i=up.length-1;i>=0;i--){const p=up[i];c.lineTo(X(p[0]),Y(p[1]));}
    c.closePath();
    c.fillStyle=HC[hh]+"1f";
    c.fill();
  });
  H.forEach(hh=>line((t.preds||{})[String(hh)]||[],HC[hh],1.4,[4,3]));
  line(t.actual,"#7ec8ff",2,null);
  if(t.alarm_hi!=null){c.strokeStyle="#ff5252";c.setLineDash([6,4]);c.beginPath();
    c.moveTo(L,Y(t.alarm_hi));c.lineTo(w-R,Y(t.alarm_hi));c.stroke();c.setLineDash([]);
    c.fillStyle="#ff5252";c.textAlign="left";c.fillText(t.alarm_hi.toFixed(0),L+4,Y(t.alarm_hi)-8);}
  H.forEach(hh=>{const p=t.pred_now&&t.pred_now[String(hh)];
    if(p==null||now==null)return;const x=X(now+hh),y=Y(p);
    c.fillStyle=HC[hh];c.beginPath();c.arc(x,y,3.8,0,7);c.fill();
    c.strokeStyle="#0e1521";c.lineWidth=1.2;c.stroke();});
}
window.addEventListener("resize",()=>render());
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    @staticmethod
    def _page_bytes():
        """页面模板注入当前视野列表/配色/标题(2026-09-22: horizons进config后UI自适应)."""
        hc = {h: _HCOLORS.get(h, _HCOLOR_POOL[i % len(_HCOLOR_POOL)])
              for i, h in enumerate(HORIZONS)}
        page = (PAGE
                .replace("__HORIZONS__", json.dumps(HORIZONS))
                .replace("__HC__", json.dumps(hc))
                .replace("__HLIST__", "/".join(str(h) for h in HORIZONS)))
        return page.encode("utf-8")

    def do_GET(self):
        if self.path.startswith("/api/state"):
            # /api/state抛异常此前直接断连接, 页面只显示"服务断开"且无任何日志
            # 可查(09-22现场: 绿灯/横幅定格+服务断开). 现在traceback落
            # output/ui_error.log并在响应里带回错误摘要, 页面状态灯变"引擎错误",
            # 悬停可见原因 —— 任何抛点现场一眼定位.
            try:
                body = build_state_json(APP_CFG).encode("utf-8")
            except Exception as e:
                import traceback
                try:
                    logf = ROOT / "output" / "ui_error.log"
                    logf.parent.mkdir(exist_ok=True)
                    with open(logf, "a", encoding="utf-8") as f:
                        f.write(time.strftime("%Y-%m-%d %H:%M:%S ")
                               + "/api/state\n" + traceback.format_exc() + "\n")
                except Exception:
                    pass
                body = json.dumps({"ok": False, "status": "error",
                                   "msg": f"{type(e).__name__}: {e}",
                                   "targets": []}, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/favicon.ico":
            # 浏览器自动请求favicon: 无图标资源, 回204避免Console里一直报404
            self.send_response(204)
            self.send_header("Content-Length", "0")
            self.end_headers()
        elif self.path in ("/", "/index.html"):
            body = self._page_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_error(404)

    def do_POST(self):
        """重训设置面板: /api/retrain {days:N, at:"HH:MM"} 改周期/定时(0=关周期,
        at空串=清定时); /api/retrain_now 立即重训."""
        try:
            n = int(self.headers.get("Content-Length", 0) or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
            if self.path == "/api/retrain":
                # {days:N}(缺省不改), {at:"HH:MM"|""清掉定时}(缺省不改): 周期与
                # 定时可独立设置; 都持久化到retrain_ui.json(重启保留, 空串=显式关)
                if "days" in body:
                    RETRAINER.set_days(int(body.get("days", 0)))
                if "at" in body:
                    RETRAINER.set_at(str(body.get("at") or ""))
                f = ROOT / "state" / "retrain_ui.json"
                f.parent.mkdir(exist_ok=True)
                pl.write_text_atomic(f, json.dumps(
                    {"days": RETRAINER.days, "at": RETRAINER.at_str}))
                resp = {"ok": True, "days": RETRAINER.days, "at": RETRAINER.at_str}
            elif self.path == "/api/retrain_now":
                RETRAINER.request_now = True
                resp = {"ok": True}
            else:
                self.send_error(404)
                return
            body = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except Exception as e:
            body = json.dumps({"ok": False, "err": str(e)}).encode("utf-8")
            self.send_response(500)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    def log_message(self, *a):
        pass


APP_CFG = None


def main():
    global APP_CFG
    # 计划任务/服务方式stdout是管道(cp936): 个别不可编码字符不该让整轮打印崩掉
    try:
        sys.stdout.reconfigure(errors="replace")
        sys.stderr.reconfigure(errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="锅炉汽温/汽压预测 曲线界面(单进程: 引擎+网页)")
    ap.add_argument("--port", type=int, default=None,
                    help="覆盖config ui.port(缺省8050; 两号机同机双实例时2号机配8051)")
    ap.add_argument("--host", default=None,
                    help="监听地址(覆盖config ui.host; 局域网访问用0.0.0.0)")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--source", choices=["afsdk", "excel", "csv", "webapi"],
                    help="覆盖config.pi.mode(afsdk=程序直连PI, 推荐且不依赖Excel)")
    ap.add_argument("--excel-file", help="覆盖DataLink工作簿路径")
    ap.add_argument("--csv-file", action="append", help="回放CSV(可多次)")
    ap.add_argument("--realtime", action="store_true", help="CSV按墙钟回放")
    ap.add_argument("--speed", type=float, default=60.0)
    ap.add_argument("--interval", type=float, default=0.0, help="引擎轮间隔秒(默认poll_sec; 回放演示可设0.2)")
    ap.add_argument("--auto-retrain-days", type=int, default=0,
                    help="自动重训周期天数(0=关; 实测建议1=每天, 见reports/retrain_cadence.csv)")
    ap.add_argument("--auto-retrain-at", default=None, metavar="HH:MM",
                    help="周期重训定时到点(如04:00=每天凌晨四点; 不设=满days天即触发)")
    ap.add_argument("--tray", action="store_true",
                    help="托盘后台运行(误关控制台不再杀服务; 图标右下角, 右键菜单操作; "
                         "仅frozen隐藏控制台, dev保留; 日志tee到output/ui.log)")
    args = ap.parse_args()

    cfg = pl.load_cfg()
    if args.source:
        cfg["pi"]["mode"] = args.source
    if args.excel_file:
        cfg["pi"]["excel_file"] = args.excel_file
    if args.csv_file:
        cfg["pi"]["replay_files"] = args.csv_file
    APP_CFG = cfg
    # 视野列表随config(2026-09-22加3min档): HORIZONS模块常量只是缺config时的兜底
    global HORIZONS
    HORIZONS = [int(h) for h in (cfg.get("horizons") or HORIZONS)]
    # 监听地址(2026-09-22): --host > config ui.host > 127.0.0.1兜底 ——
    # 现场网页从局域网其他电脑访问, config默认0.0.0.0; 此前只认命令行参数,
    # 双击exe(不带参)回退127.0.0.1导致"升级后其他电脑看不了"(09-22现场排查)
    host = args.host or str((cfg.get("ui") or {}).get("host") or "").strip() or "127.0.0.1"
    # 端口: --port > config ui.port > 8050(两号机同机双实例时2号机配8051)
    if args.port is None:
        args.port = int((cfg.get("ui") or {}).get("port", 8050) or 8050)

    STATE.hydrate(cfg)
    threading.Thread(target=engine_loop, args=(cfg, args, ENGINE), daemon=True).start()
    # 自动重训: 优先级 --auto-retrain-days/--auto-retrain-at > 界面上次设置
    # (state/retrain_ui.json, at空串=显式关定时) > config(auto_retrain.days/at)
    global RETRAINER
    ui = {}
    f = ROOT / "state" / "retrain_ui.json"
    if f.exists():
        try:
            ui = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            ui = {}
    days = args.auto_retrain_days
    if days <= 0:
        days = int(ui.get("days", 0) or 0)
    at = args.auto_retrain_at if args.auto_retrain_at is not None else ui.get("at")
    RETRAINER = pl.AutoRetrainer(cfg, days=days, at=at)
    threading.Thread(target=retrain_loop, args=(RETRAINER, ENGINE), daemon=True).start()

    url = f"http://{'127.0.0.1' if host in ('0.0.0.0', '') else host}:{args.port}"
    print(f"[ui] 网页界面: {url}  (Ctrl+C退出)")
    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    # 先绑端口再起托盘(R2 P3-3): 端口被占时还没创建托盘图标, 恢复控制台给
    # 可读提示退出 —— 不留"hover才消失"的幽灵图标, 注释与行为一致。
    try:
        httpd = ThreadingHTTPServer((host, args.port), Handler)
    except OSError as e:
        # 重复双击exe/计划任务与手动同时启动: 端口被占给可读提示而不是裸traceback
        print(f"[ui] 无法监听 {host}:{args.port}({e}); 端口被占用?"
              f" 若界面已在另一窗口运行请直接使用该窗口")
        pred = ENGINE.get("pred")
        if pred is not None:
            try:
                pred._save_state()
            except Exception:
                pass
        sys.exit(1)
    # 托盘后台(《实现_P1深度学习与托盘后台.md》Part B): 控制台隐藏+托盘常驻+
    # 日志tee; HTTP/engine原路径不动。
    tray = None
    if args.tray:
        import tray as _tray
        console_hwnd = _tray.hide_console()
        _tray.setup_tee()
        def _state():
            with STATE.lock:
                return {"status": STATE.engine_status, "last_ts": STATE.last_ts,
                        "stale": STATE.stale}
        def _save_and_exit():
            pred = ENGINE.get("pred")
            if pred is not None:
                try:
                    pred._save_state()
                except Exception:
                    pass
        tray = _tray.TrayApp(cfg, url, _state, _save_and_exit,
                             console_hwnd=console_hwnd)
        tray.start()
        _tray.install_excepthook(tray)
        _tray.install_close_guard(tray)   # 关窗幸存: X掉重新显示的控制台不再杀服务
        global TRAY
        TRAY = tray    # 引擎线程死亡时经它发气泡(_engine_error_balloon)
        print(f"[ui] 托盘模式: 图标在右下角, 右键菜单操作; 日志= output/ui.log")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[ui] 退出")
    finally:
        # UI模式Ctrl+C也要落盘状态(predict模式有信号处理器, UI模式此前漏掉,
        # 会丢最近10轮的误差/核验记忆)
        pred = ENGINE.get("pred")
        if pred is not None:
            try:
                pred._save_state()
            except Exception:
                pass
        if tray:
            tray.stop()   # Ctrl+C退出也走干净收尾(图标NIM_DELETE)


if __name__ == "__main__":
    main()
