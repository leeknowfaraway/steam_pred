# -*- coding: utf-8 -*-
"""实时预测主程序: PI取数 -> 特征工程 -> 多视野模型预测(视野随config, 当前3/5min) -> 输出与报警.

用法:
  python predict_live.py                        # 按config.pi.mode取数, 循环运行
  python predict_live.py --once                 # 只跑一轮(适合配合外部定时器)
  python predict_live.py --source csv --csv-file <path> [--realtime --speed 60]
                                                # CSV回放演示
  python predict_live.py --source excel --excel-file <path>
                                                # 指定DataLink工作簿

核心机制:
  1. persistence自适应混合: 每个模型跟踪已到期预测的实测误差(模型 vs 持持基线),
     定期重估混合权重w, pred = w*模型 + (1-w)*当前值; 数据特性漂移时自动退向基线.
  2. 双口径记分(2026-09-07): 对外报告/日报/UI/精度触发一律用交付值(混合后)误差,
     adapt_weights继续用原始模型误差(要评估的是模型本身) —— 此前报告只给原始模型
     记分, 把实际+8~15%的改善显示成-55%, 感知与实际严重背离.
  3. P10/P90区间在线再校准(conformal, 2026-09-07): 区间与主预测同做persistence混合
     后单侧收窄(在线实测覆盖率仅36~55%), 用近期到期区间得分的分位数对称外推修正.
  4. 滚动历史存档: 每轮把新到的时间行追加到 history/rolling.csv, 供 train.py 定期重训.
  5. 报警: 温度超alarm_hi(默认545℃)报警; 压力偏离设定>alarm_dev(默认0.5MPa)仅
     展示在"预警提示"列不报警(2026-09-13定稿, alarm.dev_as_alarm可恢复旧行为).
  6. 测点取数巡检(2026-09-07): 每日一次检查rolling近24h各测点覆盖率, 取不到数的
     测点(如吹灰程控三点)写报告提醒, 不再沉默.
  7. 事件触发重算(2026-09-09): 侧线程5s轮询阀位4点+减温AUTO位4点, 阀位阶跃
     >3%(基准~60s前值, 触发后重臂)或AUTO位0<->1跳变即唤醒主循环立即重算一轮;
     冷却30s+同分钟合并防抖; 触发原因写入predictions.csv, 事件写trigger_log.csv;
     评估侧按模式(自动/手动/切换后30min)与事件轮/常规轮分层对比实效.
  8. 超温命中统计(2026-09-09): 自评报告/日报/UI增加"预测越过alarm_hi(545℃)的
     到期样本中, 实测也越线的比例"与漏报数 —— RMSE/命中率对越线段不敏感,
     报警可信度需要单独看这一口径.
  9. 定时重训(2026-09-13): auto_retrain.at(如"04:00")让周期重训定时到点触发
     —— 每天该时刻检查"距上次重训>=days天", 凌晨训练避开白天资源竞争;
     未设=满days天即触发(旧行为, 触发时刻逐日漂移).
 10. 工况征兆提示(2026-09-15): 回测定稿共享组画像(门G2 + C1喷水触顶含再热臂/
     C2低氧/C3压力亏欠/C4摆角+末再A/B热偏差, k=2)做"提示级状态条" —— 新列
     "工况征兆"(无/注意/高危+命中明细)并入"预警提示", 不进报警通道; 高危时
     advisor给条件映射的预控建议(阶段2). 占空比回测预期20~30%(阶段4观测核对).
 11. 越线分类器+报警对账(2026-09-18): ①LightGBM二分类预测"15min内显著越线"
     概率(over_cls.py, 离线门禁PASS: 再热recall0.75/提前量12min/误报4.7次/天),
     概率全轮入predictions.csv"越线概率"列, 过阈值(连续2min起段/断开30min并段)
     挂"预警提示", 不进报警通道; ②报警对账: 成警行落output/alarm_log.csv,
     +15min到期回填实测峰值判真伪(reconcile_alarms), 日报"报警核实"表引用.
"""
import argparse
import json
import os
import signal
import sys
import threading
import time
from collections import deque
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml

from advisor import Advisor
from features import build_features
from model_io import load_booster, write_text_atomic
from over_cls import ClsHintState, OverCls
from rules import RiskEngine
from units import U, tag2cls_map
from pi_source import make_source
from sanity import load_ranges, sanitize, ratio_alert

ROOT = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) \
    else Path(__file__).resolve().parent
STATE_FILE = ROOT / "state" / "live_state.json"
HIST_FILE = ROOT / "history" / "rolling.csv"
MAX_ERR_MEM = 1440          # 误差记忆长度(分钟)
MIN_SAMPLES_ADAPT = 60      # 自适应最少到期样本数
ADAPT_EVERY = 30            # 每隔多少轮重估权重


def load_cfg():
    return yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))


# ---------------- 数据停滞守卫(2026-09-04) ----------------
def stagnation_check(wide, cfg, tags=None):
    """数据停滞检测, 返回问题列表(空=健康).

    - 时间停滞: 数据最新时间戳落后墙钟超过 pi.stale_lag_min 分钟
      (PI feed断链/DataLink未刷新/时钟异常; csv回放模式时间本就是历史, 跳过此项)
    - 数值冻结(目标): 任一预测目标最近 pi.frozen_min 分钟的值完全相同
      (通讯网关挂起/测点坏 quality插值补常数的典型表现)
    - 数值冻结(特征面): 有数据的特征测点中超过 pi.frozen_feature_frac 比例冻结
      (afsdk断链/网关整体挂起时, 目标测点可能仍被某一路插值补活, 特征面先露馅;
       吹灰程控等0/1数字量长期恒0属正常, 占比小不会误触半数阈值)

    触发后本轮不预测不落档: 冻结数据若继续写入 history/rolling.csv 会污染重训,
    若继续预测则误报超温/考核扣分 —— 宁可停一轮, 等数据恢复.
    """
    problems = []
    p = cfg.get("pi", {})
    if p.get("mode", "excel") != "csv":
        lag = (pd.Timestamp.now() - wide.index.max()).total_seconds() / 60.0
        max_lag = float(p.get("stale_lag_min", 10))
        if lag > max_lag:
            problems.append(f"数据时间落后墙钟{lag:.0f}分钟(阈值{max_lag:.0f}分钟)")
        elif lag < -max_lag:
            # 超前同样异常(时钟拨错/坏时间戳成max): 不拦的话野ts会写进rolling,
            # append_history的last_ts从此=未来时间, rolling永久停更不能自愈
            problems.append(f"数据时间超前墙钟{-lag:.0f}分钟(时钟异常/坏时间戳)")
    frozen = int(p.get("frozen_min", 10))
    for key, tcfg in cfg["targets"].items():
        tag = tcfg["tag"]
        if tag in wide.columns:
            tail = wide[tag].iloc[-frozen:].dropna()
            if len(tail) >= max(3, frozen) and tail.nunique() == 1:
                problems.append(
                    f"{tcfg['name']}最近{len(tail)}分钟恒为{tail.iloc[-1]:g}(疑似冻结)")
    # 特征面冻结(2026-09-04): 半数以上特征恒定 -> 整体数据链路疑似挂起
    if tags:
        n_have = n_frozen = 0
        for t in tags:
            if t not in wide.columns:
                continue
            tail = wide[t].iloc[-frozen:].dropna()
            if len(tail) >= max(3, frozen):
                n_have += 1
                if tail.nunique() == 1:
                    n_frozen += 1
        frac_max = float(p.get("frozen_feature_frac", 0.5))
        if n_have >= 20 and n_frozen / n_have > frac_max:
            problems.append(
                f"特征面冻结: {n_frozen}/{n_have}个特征测点最近{frozen}分钟恒定"
                f"(>{frac_max:.0%}, 疑似取数链路整体挂起)")
    return problems


def log_guard(cfg, info):
    """守卫触发记录 -> output/guard_log.csv (供事后追溯停滞时段)."""
    try:
        g = ROOT / cfg["output"]["dir"] / "guard_log.csv"
        g.parent.mkdir(exist_ok=True)
        # 0字节残留文件与"不存在"同等处理(否则首行数据被当表头); 追加侧必须
        # utf-8: utf-8-sig在追加模式每次都写BOM, 第2条起"墙钟时间"被污染后
        # 日报的日期前缀过滤失配, 守卫拦截从日报里消失(BOM仅由首写携带一次)
        new = (not g.exists()) or g.stat().st_size == 0
        with open(g, "a", encoding="utf-8-sig" if new else "utf-8") as f:
            if new:
                f.write("墙钟时间,数据时间,问题\n")
            f.write(f"{info['wall']},{info['asof']},\"{'；'.join(info['problems'])}\"\n")
    except Exception as e:
        print(f"[guard] 日志写入失败: {e}")


# ---------------- 报警对账底座(2026-09-18): 成警落档 + 到期核实 ----------------
ALARM_LOG_COLS = ["数据时间", "目标", "tag", "报警内容", "当时实测", "+5min",
                  "+15min", "P90(5min)", "核实截止", "状态", "实测@核实",
                  "峰值@核实", "越线"]


def _alarm_log_file(cfg, root=None):
    root = Path(root) if root else ROOT
    return root / cfg["output"]["dir"] / "alarm_log.csv"


def log_alarms(cfg, res, root=None):
    """报警行落档 -> output/alarm_log.csv(每"数据分钟x目标"一行, 同键去重).

    背景: 此前报警只有产出侧统计(日报报警行数), 无核实侧 —— P10/P90路径成警
    但交付预测值未过线的样本不进"超温命中%"口径, 报警响了是否兑现无从统计.
    本函数只记录, 判真伪由reconcile_alarms在到期后回填(报警时刻+15min窗口内
    实测峰值是否过该目标alarm_hi); 日报"报警核实"表读本文件. 文件按天自然
    增长(报警稀少, 09-13后每日常态个位数行), 不做滚动裁剪.
    """
    if res is None or not len(res) or "报警" not in res.columns:
        return
    al = res[res["报警"].fillna("") != ""]
    if not len(al):
        return
    f = _alarm_log_file(cfg, root)
    f.parent.mkdir(exist_ok=True)
    vwin = int((cfg.get("alarm") or {}).get("verify_min", 15))
    rows = []
    for _, r in al.iterrows():
        due = pd.Timestamp(r["时间"]) + pd.Timedelta(minutes=vwin)
        rows.append({"数据时间": str(r["时间"]), "目标": r["目标"],
                     "tag": r.get("tag", ""), "报警内容": str(r["报警"])[:120],
                     "当时实测": r.get("当前值"), "+5min": r.get("+5min"),
                     "+15min": r.get("+15min"), "P90(5min)": r.get("P90(5min)"),
                     "核实截止": str(due), "状态": "待核",
                     "实测@核实": "", "峰值@核实": "", "越线": ""})
    if not f.exists() or f.stat().st_size == 0:
        pd.DataFrame(rows, columns=ALARM_LOG_COLS).to_csv(
            f, index=False, encoding="utf-8-sig")
        return
    old = pd.read_csv(f, usecols=["数据时间", "目标"], encoding="utf-8-sig",
                      dtype=str)
    have = set(zip(old["数据时间"], old["目标"]))
    rows = [r for r in rows if (r["数据时间"], str(r["目标"])) not in have]
    if rows:
        with open(f, "a", encoding="utf-8") as fo:   # 追加侧utf-8(防中段BOM)
            pd.DataFrame(rows, columns=ALARM_LOG_COLS).to_csv(
                fo, index=False, header=False)


def reconcile_alarms(cfg, wide, root=None):
    """到期报警核实: 核实截止<=数据时间的待核行回填实测/峰值/越线判定.

    判真伪口径 = 报警时刻之后(数据时间, 核实截止]窗口内实测峰值>=alarm_hi ——
    R1(实测已越线)天然为真; P10/P90/预测路径看"报警后是否真越线". wide只有
    90min滚动窗, 引擎停机超窗的行标"缺数据"(不再等), 配置变化找不到目标的
    标"无法核" —— 不让异常行永远挂在待核.
    """
    f = _alarm_log_file(cfg, root)
    if not f.exists() or f.stat().st_size == 0:
        return
    try:
        df = pd.read_csv(f, dtype={"数据时间": str, "核实截止": str,
                                   "tag": str, "状态": str, "越线": str,
                                   "实测@核实": str, "峰值@核实": str},
                         encoding="utf-8-sig")
    except Exception as e:
        print(f"[alarm_log] 读取失败(跳过核实): {e}")
        return
    pend = df.index[df["状态"] == "待核"].tolist()
    if not pend:
        return
    now = pd.Timestamp(wide.index.max())
    hi_of = {}
    for t in cfg["targets"].values():
        if t.get("alarm_hi") is not None:
            hi_of[t["tag"]] = float(t["alarm_hi"])
    changed = False
    for i in pend:
        t0 = pd.Timestamp(df.at[i, "数据时间"])
        due = pd.Timestamp(df.at[i, "核实截止"])
        if due > now:
            continue
        tag = df.at[i, "tag"]
        hi = hi_of.get(tag)
        if hi is None or tag not in wide.columns:
            df.at[i, "状态"] = "无法核"
            changed = True
            continue
        seg = wide[tag].loc[(wide.index > t0) & (wide.index <= due)].dropna()
        if not len(seg):
            if now - due > pd.Timedelta(minutes=30):
                df.at[i, "状态"] = "缺数据"   # 窗口滚过, 不会再等到数据
                changed = True
            continue
        peak = float(seg.max())
        df.at[i, "实测@核实"] = str(round(float(seg.iloc[-1]), 2))
        df.at[i, "峰值@核实"] = str(round(peak, 2))
        df.at[i, "越线"] = "是" if peak >= hi else "否"
        df.at[i, "状态"] = "已核"
        changed = True
    if changed:
        tmp = f.with_suffix(".csv.tmp")
        df.to_csv(tmp, index=False, encoding="utf-8-sig")
        # Windows下HTTP线程(UI的报警核实口径读本文件)恰在读取时os.replace会被
        # 拒(WinError 5) —— 小退避重试, 仍失败抛给调用方(run_once有兜底打印),
        # 行保持待核下轮重试(2026-09-24二轮审查)
        for i in range(3):
            try:
                os.replace(tmp, f)
                break
            except PermissionError:
                if i == 2:
                    raise
                time.sleep(0.15)


class LivePredictor:
    def __init__(self, cfg, restore_state=True):
        # restore_state=False(2026-09-24): 测试用 —— 不从state/live_state.json恢复
        # 误差记忆, 断言从零场景开始; 生产路径默认True行为不变
        self.cfg = cfg
        self.taglist = pd.read_csv(ROOT / cfg["paths"]["taglist"])
        # meta.json缺失(2号机首装/全新部署, models/为空)不致死: 引擎空转等待
        # 首训(装上从未训过会在重训调度立即触发), 首训完成reload_models热加载.
        # 此前直接FileNotFoundError, 全新部署必须先手工train一次服务才起得来
        _mf = ROOT / cfg["paths"]["models_dir"] / "meta.json"
        if _mf.exists():
            meta = json.loads(_mf.read_text(encoding="utf-8"))
        else:
            print("[predict] models/meta.json 不存在(全新部署无模型): 引擎等待首训, "
                  "先跑backfill_6m.exe取数, 或 steam_pred.exe train 手工首训")
            meta = {}
        self.meta = meta
        self.models = {}
        for key, tag in (meta.get("targets") or {}).items():
            for h in (meta.get("horizons") or []):
                name = f"{key}_h{h}"
                f = ROOT / cfg["paths"]["models_dir"] / f"{name}.txt"
                if f.exists():
                    self.models[name] = load_booster(f)
        self.qmodels = self._load_quantile_models()
        self.w = dict(meta.get("blend_weights", {}))
        # 各模型自身的训练列序(2026-09-12): 预测按booster.feature_name()逐模型对齐,
        # 不再只信meta.feature_cols —— 重训中途被杀会留下"新模型文件+旧meta"的混代
        # 目录(实测: 现场1353代模型+1333代meta), 按meta对齐会把1333列喂给1353代模型,
        # LightGBM致命错让每轮预测全停(rolling/predictions断档, 只剩触发线程还活着)
        self.model_cols = {n: b.feature_name() for n, b in self.models.items()}
        for n, b in self.qmodels.items():
            self.model_cols[n] = b.feature_name()
        self._dead_models = set()  # 运行期预测失败已停用的模型名(重载时清零)
        self._alarm_streak = {}   # (target_key, kind) -> 连续超阈轮数(报警确认用)
        self.err_mem = {name: {"m": deque(maxlen=MAX_ERR_MEM),
                               "p": deque(maxlen=MAX_ERR_MEM)} for name in self.models}
        # 滚动准确率自评记忆: (到期时刻epoch分钟, 交付值误差, 原始模型误差, 基线误差,
        #   模式, 事件轮, 交付预测值, 到期实测值)
        # 双口径(2026-09-07): 交付值误差供对外报告/日报/UI/精度触发, 原始模型误差
        # 保留给adapt_weights评估模型本身 —— 此前只有原始模型误差, 报告口径失真
        self.score_mem = {name: deque(maxlen=MAX_ERR_MEM * 2) for name in self.models}
        # 区间conformal得分记忆: (到期时刻epoch分钟, s=max(P10-实测, 实测-P90))
        self.q_mem = {name: deque(maxlen=2880) for name in self.models}
        icfg = (cfg.get("interval") or {})
        self.int_cfg = {
            "recalibrate": bool(icfg.get("recalibrate", True)),
            "min_samples": int(icfg.get("min_samples", 200)),
            "cov": float(icfg.get("nominal_cov", 0.8)),
            "max_qhat": float(icfg.get("max_qhat_c", 4.0)),
            "window": int(icfg.get("window_min", 2880)),
        }
        for name in self.q_mem:
            self.q_mem[name] = deque(maxlen=self.int_cfg["window"])
        self.pending = []    # 待到期核验的预测 [{ts, target, h, pred_model, pred_blend,
                             #   y_now, target_tag, p10, p90(交付口径区间值, 可缺省)}]
        self.risk = RiskEngine(cfg)   # 汽温考核规则引擎
        self.advisor = Advisor(cfg, self)   # 操作建议(超温/低温对策, 模型反演)
        self.last_advice = {}           # 最近一轮建议(UI取展示, 结构见advisor.advise)
        self.trigger = RecalcTrigger(cfg)   # 事件触发重算(B/C: 阀位阶跃+模式切换)
        # 越线分类器(2026-09-18, 提示级): 预测"15min内显著越线"概率, 并入预警提示.
        # 分类器标签口径=炉侧02TE92/02TE31(事件库口径); 在线目标是机侧考核口径
        # (23TE07/23TE11) —— 炉侧越线先于机侧(管道传输), 挂在机侧目标行天然带
        # 提前量; 双通道映射兼容目标切回炉侧的形态
        self.overcls = OverCls(cfg)
        _inv = tag2cls_map(cfg)
        self._cls_keys = {k: _inv.get(t.get("tag"))
                          for k, t in cfg["targets"].items()}
        ccfg = cfg.get("over_cls") or {}
        # 提示状态机阈值取OverCls合并结果(over_cls.json标定值优先于config)
        self._cls_hint = {ck: ClsHintState(
            float(self.overcls.thr.get(ck, 0.8)),
            confirm=int(ccfg.get("confirm_min", 2)),
            hyst_min=int(ccfg.get("hyst_min", 30)))
            for ck in ("main", "reheat")}
        # 并发锁(2026-09-05二轮审查): 后台重训线程热加载与HTTP线程读自评指标
        # 会与引擎线程并发访问同一批状态 —— deque/dict在迭代中被append/setdefault
        # 会抛RuntimeError(实测可复现), 模型四属性非原子换引用会有一轮错位窗口
        self._model_lock = threading.Lock()   # meta/models/qmodels/w 的读快照与换引用
        self._mem_lock = threading.Lock()     # err_mem/score_mem 的追加与快照
        self._io_lock = threading.Lock()      # _save_state(两线程可能同时写同名.tmp)
        # 同一数据分钟防重复记账: excel刷新相位/轮询偏快会让两轮wide的index.max
        # 相同 —— pending重复追加会污染误差核验与自适应权重, 报警连击
        # (confirm_rounds)会被同一分钟的数据满足而失去防抖语义
        self._pred_min = None
        self._pred_fp = None
        self._last_res = pd.DataFrame()
        self._fcol_warned = False       # 特征列不一致提示只打一次(重载后重置)
        if restore_state:
            self._load_state()

    # ---------------- 状态持久化 ----------------
    def _load_state(self):
        if STATE_FILE.exists():
            try:
                st = json.loads(STATE_FILE.read_text(encoding="utf-8"))
                for name, d in st.get("err_mem", {}).items():
                    if name in self.err_mem:
                        self.err_mem[name]["m"].extend(d.get("m", [])[-MAX_ERR_MEM:])
                        self.err_mem[name]["p"].extend(d.get("p", [])[-MAX_ERR_MEM:])
                for name, rows in st.get("score_mem", {}).items():
                    if name not in self.score_mem:
                        continue
                    conv = []
                    for r in rows[-MAX_ERR_MEM * 2:]:
                        r = list(r)
                        if len(r) == 3:
                            # 旧版(2026-09-07前)只有模型误差: 交付值按模型误差近似
                            # (重启后24h内自然滚出记忆, 精度触发的观察窗短暂保守)
                            r = [r[0], r[1], r[1], r[2]]
                        # 2026-09-09起追加(模式, 事件轮)两维, 同日晚些再追加
                        # (交付预测值, 实测值)两维: 旧状态缺维时补默认 ——
                        # 模式/事件轮按未知/常规, 预测/实测按NaN(超温命中统计
                        # 跳过NaN行, 记忆自然滚动24h后统计恢复满口径)
                        while len(r) < 8:
                            r.append("未知" if len(r) == 4 else
                                     "常规" if len(r) == 5 else float("nan"))
                        conv.append(tuple(r[:8]))
                    self.score_mem[name].extend(conv)
                for name, rows in st.get("q_mem", {}).items():
                    if name in self.q_mem:
                        self.q_mem[name].extend(
                            [tuple(r[:2]) for r in rows][-self.int_cfg["window"]:])
            except Exception as e:
                print(f"[warn] 状态文件加载失败, 从头开始: {e}")

    def _save_state(self):
        STATE_FILE.parent.mkdir(exist_ok=True)
        # 快照在_mem_lock内(重训线程reload_models会为新增模型名setdefault,
        # 锁外迭代会"dictionary changed size during iteration"被调用方吞掉,
        # 恰好丢掉这次要保存的记忆); 写盘在_io_lock内(引擎与UI主线程并发)
        with self._mem_lock:
            st = {"updated": str(pd.Timestamp.now()),
                  "err_mem": {k: {"m": list(v["m"]), "p": list(v["p"])}
                              for k, v in self.err_mem.items()},
                  "score_mem": {k: [list(x) for x in v] for k, v in self.score_mem.items()},
                  "q_mem": {k: [list(x) for x in v] for k, v in self.q_mem.items()}}
        with self._io_lock:
            # 原子写: 直写遇到断电/强杀会留下截断的json, 下次启动加载失败后误差
            # 记忆/精度触发观测窗全部归零(与models/meta.json同款防护)
            write_text_atomic(STATE_FILE, json.dumps(st, ensure_ascii=False))

    def _align_fc(self, X, fc):
        """按给定训练列序reindex(缺列NaN降级/多列丢弃), 与提示去重."""
        if not fc or list(X.columns) == fc:
            return X
        if not self._fcol_warned:
            miss = sum(1 for c in fc if c not in X.columns)
            extra = len(X.columns) - (len(fc) - miss)
            print(f"[warn] 特征列与meta训练列不一致(缺{miss}/{len(fc)}列, 多{extra}列); "
                  f"预测已按各模型自身列序对齐可正常运行, 请重训(train)刷新meta")
            self._fcol_warned = True
        return X.reindex(columns=fc)

    def align_features(self, X):
        """特征列对齐到模型训练时的meta.feature_cols(单线程场景的公共入口,
        测试/外部调用用; 引擎内部走锁内快照).

        测点清单/特征配置演进后旧模型未重训的过渡期: 列数不符会让predict每轮
        抛错停摆, 列数恰好相同(如换测点)则按位置静默喂错特征 —— 一律按训练
        列序reindex(缺失列补NaN优雅降级, 多余列丢弃), 并提示尽快重训.
        """
        return self._align_fc(X, (self.meta or {}).get("feature_cols"))

    def _mpredict(self, booster, xrow_full, mname, mcols):
        """按该booster训练时的列序对齐后预测(缺列补NaN降级; 多列丢弃).

        混代模型目录(重训被杀后新模型+旧meta共存)下, 每个模型按自己的
        feature_name取列, 列数必然匹配; 现场清单缺列(如AUTO位取不到数)时
        该列全NaN喂给LightGBM按缺失值处理, 预测降级但不停摆.
        预测异常(LightGBMError等)只停用该模型并跳过本视野, 不让单文件
        毒死整轮预测(此前一个坏文件=每轮全停).
        """
        cols = mcols.get(mname)
        if cols is None:
            try:
                cols = booster.feature_name()
            except Exception:
                cols = None
        try:
            xa = xrow_full.reindex(columns=cols) if cols is not None else xrow_full
            return float(booster.predict(xa)[0])
        except Exception as e:
            if mname not in self._dead_models:
                self._dead_models.add(mname)
                print(f"[model] {mname} 预测失败, 本进程内已停用该模型"
                      f"(其余视野照常, 重训后恢复): {type(e).__name__}: {e}")
            return None

    def _load_quantile_models(self):
        """加载P10/P90不确定性区间模型(train.py的quantiles训练产物), 没有则空."""
        qm = {}
        mdir = ROOT / self.cfg["paths"]["models_dir"]
        for name in self.models:
            for suf in ("p10", "p90"):
                f = mdir / f"{name}_{suf}.txt"
                if f.exists():
                    qm[f"{name}_{suf}"] = load_booster(f)
        return qm

    def reload_models(self):
        """重训后热加载新模型(train.py重写models/后调用, 误差记忆保留).
        全部产物在本地变量备齐后一次性换引用, 避免"新models+旧qmodels"的混用窗口."""
        mdir = ROOT / self.cfg["paths"]["models_dir"]
        meta = json.loads((mdir / "meta.json").read_text(encoding="utf-8"))
        models = {}
        for key, tag in meta["targets"].items():
            for h in meta["horizons"]:
                name = f"{key}_h{h}"
                f = mdir / f"{name}.txt"
                if f.exists():
                    models[name] = load_booster(f)
        if not models:
            print("[retrain] 未找到新模型, 保持旧模型")
            return
        qm = {}
        for name in models:
            for suf in ("p10", "p90"):
                f = mdir / f"{name}_{suf}.txt"
                if f.exists():
                    qm[f"{name}_{suf}"] = load_booster(f)
        with self._model_lock:
            self.meta = meta
            self.models = models
            self.qmodels = qm
            self.w = dict(meta.get("blend_weights", {}))
            self.model_cols = {n: b.feature_name() for n, b in models.items()}
            for n, b in qm.items():
                self.model_cols[n] = b.feature_name()
            self._dead_models = set()
            self._fcol_warned = False   # 新模型新列序: 不一致时重新提示一次
        # 新模型名补建误差/评分记忆: 某视野上轮训练失败(无文件)、本轮成功时,
        # 不补建的话reconcile的`name in self.err_mem`永不命中, 到期核验/自适应
        # /自评/区间再校准对该模型永久失效直到进程重启; 锁内补建防与迭代方竞争
        with self._mem_lock:
            for name in models:
                self.err_mem.setdefault(name, {"m": deque(maxlen=MAX_ERR_MEM),
                                               "p": deque(maxlen=MAX_ERR_MEM)})
                self.score_mem.setdefault(name, deque(maxlen=MAX_ERR_MEM * 2))
                if name not in self.q_mem:
                    self.q_mem[name] = deque(maxlen=self.int_cfg["window"])
        print(f"[retrain] 已热加载 {len(models)} 个模型"
              + (f" + {len(self.qmodels)} 个区间模型" if self.qmodels else ""))
        # 越线分类器随批热加载(2026-09-18): 重建OverCls(含over_cls.json新阈值),
        # 提示状态机保留运行状态只刷新阈值 —— 与回归模型同生命周期, 不留旧分类器
        try:
            self.overcls = OverCls(self.cfg)
            for ck, st in self._cls_hint.items():
                st.thr = self.overcls.thr.get(ck, st.thr)
            if self.overcls.enabled:
                print(f"[retrain] 越线分类器已热加载, 阈值 "
                      f"{ {k: round(v, 2) for k, v in self.overcls.thr.items()} }")
        except Exception as e:
            print(f"[retrain] 越线分类器热加载失败(保留旧实例): {e}")

    def _alarm_confirm(self, tkey, kind, cond, adv=True):
        """报警确认(2026-09-04): 连续alarm.confirm_rounds轮满足条件才返回True.

        临界值附近预测值抖动(一轮546.1一轮544.9)时, 第1轮不报, 连续第2轮才报;
        条件中断即清零. P10≥线的高置信超温不经过此函数(立即报).
        adv=False(同一数据分钟内的重算): 连击不递增 —— confirm_rounds=2的语义
        是"连续2个数据分钟", 不能被同分钟的重复读取凑满.
        """
        k = (tkey, kind)
        if cond:
            if adv:
                self._alarm_streak[k] = self._alarm_streak.get(k, 0) + 1
            n = self._alarm_streak.get(k, 0)
        else:
            self._alarm_streak.pop(k, None)
            return False
        n2 = int(self.cfg.get("alarm", {}).get("confirm_rounds", 2))
        return n >= n2

    # ---------------- 到期核验与自适应权重 ----------------
    def reconcile(self, wide, now=None):
        """用最新实测值核验到期预测, 更新误差记忆, 必要时重估混合权重."""
        now = wide.index.max() if now is None else now
        still = []
        for rec in self.pending:
            due = rec["ts"] + pd.Timedelta(minutes=rec["h"])
            if due > now:
                still.append(rec)
                continue
            # 目标列本轮缺席(测点整窗无好值): 留待下一轮, 不能让KeyError毁掉整轮
            if rec["target_tag"] not in wide.columns:
                still.append(rec)
                continue
            actual = wide[rec["target_tag"]].get(due, np.nan)
            if not np.isfinite(actual):
                still.append(rec)
                continue
            name = f"{rec['target']}_h{rec['h']}"
            eb = float(rec.get("pred_blend", rec["pred_model"]) - actual)   # 交付口径
            em = float(rec["pred_model"] - actual)                          # 原始模型
            ep = float(rec["y_now"] - actual)                               # 基线
            due_min = int(due.timestamp() // 60)
            with self._mem_lock:   # 与重训线程/HTTP线程的快照读取互斥
                if name in self.err_mem:      # adapt_weights仍用原始模型口径(评估模型本身)
                    self.err_mem[name]["m"].append(em)
                    self.err_mem[name]["p"].append(ep)
                if name in self.score_mem:    # 对外报告/日报/UI/精度触发用交付口径
                    # 2026-09-09起追加(模式, 事件轮)两维供分层评估(F); 预测时刻盖章.
                    # 同日再追加(交付预测值, 到期实测值)两维: 超温命中统计需要的是
                    # 绝对值而非误差 —— 误差无法还原"预测与实测是否分居545线两侧"
                    self.score_mem[name].append(
                        (due_min, eb, em, ep,
                         rec.get("mode", "未知"), rec.get("evrel", "常规"),
                         float(rec.get("pred_blend", rec["pred_model"])),
                         float(actual)))
                # 区间conformal得分: s>0=实测落在区间外, 近期得分的分位数=区间欠宽量
                p10, p90 = rec.get("p10"), rec.get("p90")
                if p10 is not None and p90 is not None \
                        and np.isfinite(p10) and np.isfinite(p90) and name in self.q_mem:
                    self.q_mem[name].append((due_min, float(max(p10 - actual,
                                                                actual - p90))))
        self.pending = [r for r in still if now - r["ts"] <= pd.Timedelta(minutes=60)]

    def adapt_weights(self):
        """基于到期误差重估每个模型的persistence混合权重."""
        with self._mem_lock:
            mems = {n: (list(m["m"]), list(m["p"])) for n, m in self.err_mem.items()}
        for name, (m_list, p_list) in mems.items():
            if len(m_list) < MIN_SAMPLES_ADAPT:
                continue
            m = np.array(m_list); p = np.array(p_list)
            mse_m, mse_p = float(np.mean(m ** 2)), float(np.mean(p ** 2))
            if mse_m <= 1e-9:
                continue
            # 最优凸组合权重 (两预测器误差相关时的解析解, 截断到[0.2, 1])
            cov = float(np.mean(m * p))
            denom = mse_m + mse_p - 2 * cov
            w_opt = (mse_p - cov) / denom if denom > 1e-9 else 1.0
            self.w[name] = float(np.clip(w_opt, 0.2, 1.0))
            if mse_m > mse_p * 1.05:
                print(f"[adapt] {name}: 模型近期劣于基线(mse {mse_m:.4f}>{mse_p:.4f}), w->{self.w[name]:.2f}")

    # ---------------- 滚动准确率自评 ----------------
    def rolling_metrics(self, hours=24):
        """最近hours小时已到期预测的实测指标: 每模型 RMSE/MAE/命中率/相对基线提升.

        口径(2026-09-07): 主指标用交付值(混合后)误差 —— 这是用户拿到的预测;
        原始模型误差另记rmse_model供对照. bias=滚动平均误差(系统性漂移直读信号,
        精度触发的偏置监控用). int_cov=区间实测覆盖率(有conformal记忆的模型才有).
        超温命中(2026-09-09): over_alarm=预测越过该目标alarm_hi(主/再热=545℃)的
        到期样本数, over_hit/over_hit_pct=其中实测也越线的条数与比例(报警可信度),
        over_miss=实测越线而预测未越线的漏报数; 仅对配置了alarm_hi的目标计算.

        快照读取: 本方法会被HTTP线程(/api/state)与重训线程(精度触发)并发调用,
        deque满员append会令并发迭代抛"deque mutated during iteration"。"""
        with self._mem_lock:
            mems = {n: list(m) for n, m in self.score_mem.items()}
            qmems = {n: list(m) for n, m in self.q_mem.items()}
        out = {}
        for name, rows in mems.items():
            if not rows:
                continue
            latest = max(r[0] for r in rows)
            cutoff = latest - hours * 60
            pts = [r[1:] for r in rows if r[0] >= cutoff]
            if not pts:
                continue
            b = np.array([x[0] for x in pts])   # 交付值误差
            m = np.array([x[1] for x in pts])   # 原始模型误差
            p = np.array([x[2] for x in pts])   # persistence误差
            tol = 0.3 if "press" in name else 2.0   # 温度±2℃, 压力±0.3MPa
            rmse = float(np.sqrt(np.mean(b ** 2)))
            rmse_p = float(np.sqrt(np.mean(p ** 2)))
            out[name] = {
                "n": len(pts), "as_of": latest,
                "rmse": round(rmse, 3), "mae": round(float(np.mean(np.abs(b))), 3),
                "rmse_model": round(float(np.sqrt(np.mean(m ** 2))), 3),
                "bias": round(float(np.mean(b)), 3),
                "rmse_persistence": round(rmse_p, 3),
                "improve_pct": round((1 - rmse / rmse_p) * 100, 1) if rmse_p > 0 else 0.0,
                "hit_pct": round(float((np.abs(b) <= tol).mean()) * 100, 1),
            }
            # 超温命中统计: 越线判断需要预测/实测绝对值(score_mem后两维), 无此两维
            # 的旧行/外部注入行跳过; 预测用交付值 —— 用户界面与报警看到的就是这条曲线
            key, _h = name.rsplit("_h", 1)
            thr = (self.cfg.get("targets", {}).get(key) or {}).get("alarm_hi")
            if thr is not None:
                va = [(x[5], x[6]) for x in pts if len(x) >= 7
                      and np.isfinite(x[5]) and np.isfinite(x[6])]
                if va:
                    pv = np.array([v[0] for v in va])
                    av = np.array([v[1] for v in va])
                    over_p, over_a = pv > thr, av > thr
                    n_alarm = int(over_p.sum())
                    out[name]["over_alarm"] = n_alarm
                    if n_alarm:
                        n_hit = int((over_p & over_a).sum())
                        out[name]["over_hit"] = n_hit
                        out[name]["over_hit_pct"] = round(n_hit / n_alarm * 100, 1)
                    out[name]["over_miss"] = int((~over_p & over_a).sum())
            qs = [s for ts, s in qmems.get(name, ()) if ts >= cutoff]
            if len(qs) >= 50:
                out[name]["int_cov"] = round(
                    float((np.array(qs) <= 0).mean()) * 100, 1)
                out[name]["int_n"] = len(qs)
        return out

    def stratified_metrics(self, hours=24, min_n=20):
        """分层评估扩维(2026-09-09 F): score_mem按模式分桶+事件轮对比.

        模式桶(预测时刻AUTO位快照): 自动/手动/切换后N分钟(AUTO位无数据=未知);
        触发桶: 事件轮(阀位阶跃/模式切换唤醒的重算) vs 常规轮 —— B/C两个机制的
        实效都在这里看: 事件轮的RMSE若不劣于常规轮, 说明触发重算吸收了阶跃瞬间的
        分布漂移. 返回行列表[{目标,视野min,维度,分桶,样本数,RMSE,...}].
        """
        with self._mem_lock:
            mems = {n: list(m) for n, m in self.score_mem.items()}
        rows = []
        for name, mem in mems.items():
            if not mem:
                continue
            latest = max(r[0] for r in mem)
            cutoff = latest - hours * 60
            pts = [r for r in mem if r[0] >= cutoff]
            if len(pts) < min_n:
                continue
            key, h = name.rsplit("_h", 1)
            tc = self.cfg["targets"].get(key, {})
            tol = 0.3 if "press" in name else 2.0
            for dim, idx in (("模式", 4), ("触发", 5)):
                for bucket in dict.fromkeys(r[idx] for r in pts):
                    b = np.array([r[1] for r in pts if r[idx] == bucket])
                    p = np.array([r[3] for r in pts if r[idx] == bucket])
                    if len(b) < min_n:
                        continue
                    rmse = float(np.sqrt(np.mean(b ** 2)))
                    rmse_p = float(np.sqrt(np.mean(p ** 2)))
                    rows.append({
                        "目标": tc.get("name", key), "视野min": int(h),
                        "维度": dim, "分桶": bucket, "样本数": len(b),
                        "RMSE": round(rmse, 3),
                        "MAE": round(float(np.mean(np.abs(b))), 3),
                        "偏置": round(float(np.mean(b)), 3),
                        "优于基线%": round((1 - rmse / rmse_p) * 100, 1)
                        if rmse_p > 0 else 0.0,
                        "命中率%": round(float((np.abs(b) <= tol).mean()) * 100, 1),
                    })
        return rows

    def write_accuracy_report(self, hours=24):
        """最近hours小时自评指标 -> output/accuracy_report.csv(交付口径, 双列对照)."""
        met = self.rolling_metrics(hours)
        rows = []
        for name, d in met.items():
            key, h = name.rsplit("_h", 1)
            tc = self.cfg["targets"].get(key, {})
            row = {"目标": tc.get("name", key), "视野min": int(h),
                   "样本数": d["n"], "RMSE": d["rmse"], "MAE": d["mae"],
                   "命中率%": d["hit_pct"], "基线RMSE": d["rmse_persistence"],
                   "优于基线%": d["improve_pct"], "原始模型RMSE": d["rmse_model"],
                   "偏置": d["bias"]}
            if "int_cov" in d:
                row["区间覆盖%"] = d["int_cov"]
            # 超温命中(2026-09-09, 2026-09-24 M4加列名注记): 中位口径 —— 预警数=
            # 交付中位预测>alarm_hi的到期样本, 命中%=其中实测也越线的比例, 漏报数=
            # 实测越线而预测未越线; UI主显已改报警对账口径(alarm_log兑现率),
            # 本列降为对照保留. 无越线样本时命中%留空
            if "over_alarm" in d:
                row["超温预警数(中位口径)"] = d["over_alarm"]
                row["超温命中%(中位口径)"] = d.get("over_hit_pct")
                row["超温漏报数(中位口径)"] = d["over_miss"]
            rows.append(row)
        if not rows:
            return None
        df = pd.DataFrame(rows).sort_values(["目标", "视野min"])
        outdir = ROOT / self.cfg["output"]["dir"]
        outdir.mkdir(exist_ok=True)
        df.to_csv(outdir / "accuracy_report.csv", index=False, encoding="utf-8-sig")
        # 分层评估(2026-09-09 F): 模式分桶+事件轮对比, 与整体报告同点位同口径,
        # 日报直接引用该文件; 无分桶样本(触发未启用/AUTO位无数据)时不产出
        srows = self.stratified_metrics(hours)
        if srows:
            sdf = pd.DataFrame(srows).sort_values(["目标", "视野min", "维度", "分桶"])
            sdf.to_csv(outdir / "accuracy_stratified.csv", index=False,
                       encoding="utf-8-sig")
        return df

    # ---------------- 预测 ----------------
    def _conformal_qhat(self, name):
        """CQR在线再校准的单侧外推量(2026-09-07), None=用原始区间模型输出.

        在线实测: 名义80%区间实测覆盖率仅36~55% —— 区间与主预测同做persistence
        混合后被拉向当前值单侧收窄. 取近期已到期区间的conformal得分
        s=max(P10-实测, 实测-P90)的经验分位数(有限样本校正ceil((n+1)(1-α))/n),
        把P10/P90对称外推, 覆盖率回到名义水平; 只加宽不收窄(不给虚假置信).
        max_qhat封顶防极端时期区间爆宽(报警P90过线判定失去分辨力).
        """
        if not self.int_cfg["recalibrate"]:
            return None
        with self._mem_lock:
            vals = [s for _, s in self.q_mem.get(name, ())]
        n = len(vals)
        if n < self.int_cfg["min_samples"]:
            return None
        q = min(1.0, np.ceil((n + 1) * self.int_cfg["cov"]) / n)
        return float(min(np.quantile(vals, q), self.int_cfg["max_qhat"]))

    def predict(self, wide):
        now = wide.index.max()
        if len(wide) == 0:
            print("[warn] 数据窗口为空, 本轮跳过")
            return pd.DataFrame()
        fp = int(pd.util.hash_pandas_object(wide, index=True).sum())
        adv = self._pred_min != now    # 数据分钟是否前进(报警连击只按分钟计)
        if self._pred_min == now and self._pred_fp == fp:
            # 同一数据分钟且数据未变: 直接复用上轮结果 —— pending/报警连击/
            # 考核状态都不重复记账(数据变了则重算, 同分钟内的修正仍会被吸收)
            return self._last_res
        if self._pred_min == now:
            # 同分钟但数据被细化(webapi/afsdk尾值随新归档事件变化): 撤销该分钟
            # 旧pending防同事件双份记账(误差核验/自适应/自评被同值稀释)
            self.pending = [r for r in self.pending if r["ts"] != now]
        # 模型四属性快照(锁内一次性取齐): 后台重训线程热加载与逐轮predict并发,
        # 分散读取会拿到"新meta+旧模型"的混搭窗口(按位置错位喂特征)
        with self._model_lock:
            models, qmodels = self.models, self.qmodels
            wmap = dict(self.w)
            mcols = dict(self.model_cols)
            fc = (self.meta or {}).get("feature_cols")
        out_rows = []
        # 本轮触发原因(run_once在predict前consume并暂存): 决定本轮pending的事件轮标记;
        # 模式(自动/手动/切换后N分钟)取预测时刻的AUTO位快照, 到期核验时随误差入账
        round_evrel = "事件" if getattr(self, "_round_reasons", None) else "常规"
        # 工况征兆(2026-09-15阶段1): 单元级状态每轮算一次; 失败只跳过本轮征兆,
        # 不影响预测主流程; 存self供advisor联动(阶段2)与UI读取
        try:
            prec = precursor_status(wide, self.cfg)
        except Exception as e:
            prec = None
            print(f"[precursor] 计算失败(本轮忽略): {e}")
        self._precursor = prec
        # 越线分类器概率(2026-09-18, 提示级): 一轮算一次(两目标共用短名宽表构建);
        # 失败/未启用返回{}, 该轮无概率列 —— 概率本体每轮入predictions.csv供事后对账
        try:
            cls_p = self.overcls.prob(wide)
        except Exception as e:
            cls_p = {}
            print(f"[over_cls] 概率计算异常(本轮忽略): {e}")
        for key, tcfg in self.cfg["targets"].items():
            tag = tcfg["tag"]
            if tag not in wide.columns or not np.isfinite(wide[tag].iloc[-1]):
                continue
            X = build_features(wide, tag, self.taglist, self.cfg)
            # 混代提示(只提示): 预测不再按meta列对齐, 逐模型按自身训练列取数
            self._align_fc(X, fc)
            xrow_full = X.iloc[[-1]]
            y_now = float(wide[tag].iloc[-1])
            row = {"时间": str(now), "目标": tcfg["name"], "tag": tag,
                   "当前值": round(y_now, 2), "单位": tcfg["unit"]}
            for h in self.cfg["horizons"]:
                name = f"{key}_h{h}"
                if name not in models:
                    continue
                pm = self._mpredict(models[name], xrow_full, name, mcols)
                if pm is None:
                    continue   # 该模型本轮不可用: 本视野缺预测, 不入pending
                w = wmap.get(name, 1.0)
                pred = w * pm + (1 - w) * y_now
                row[f"+{h}min"] = round(pred, 2)
                row[f"Δ{h}min"] = round(pred - y_now, 2)
                # 不确定性区间(quantile模型存在时): 与主预测同口径做persistence混合,
                # 再做conformal在线再校准(近期到期得分分位数对称外推, 只加宽)
                q10 = qmodels.get(f"{name}_p10")
                q90 = qmodels.get(f"{name}_p90")
                p10 = self._mpredict(q10, xrow_full, f"{name}_p10", mcols) \
                    if q10 is not None else None
                p90 = self._mpredict(q90, xrow_full, f"{name}_p90", mcols) \
                    if q90 is not None else None
                if p10 is not None:
                    p10 = round(w * p10 + (1 - w) * y_now, 2)
                if p90 is not None:
                    p90 = round(w * p90 + (1 - w) * y_now, 2)
                qh = self._conformal_qhat(name)
                if qh is not None and qh > 0:
                    if p10 is not None:
                        p10 = round(p10 - qh, 2)
                    if p90 is not None:
                        p90 = round(p90 + qh, 2)
                if p10 is not None:
                    row[f"P10({h}min)"] = p10
                if p90 is not None:
                    row[f"P90({h}min)"] = p90
                self.pending.append(dict(ts=now, target=key, h=h, pred_model=pm,
                                         pred_blend=pred, y_now=y_now,
                                         target_tag=tag, p10=p10, p90=p90,
                                         mode=self.trigger.mode_of(key, now),
                                         evrel=round_evrel))
            # 报警判断(2026-09-04分级): P10≥线=高置信超温立即报; 预测/90%上界≥线
            # 需连续confirm_rounds轮确认才报(压临界抖动误报); 上界逼近但未过线=提示不报警
            # 2026-09-12漏报治理(实测09-10/09-11: 9次越线考核事件, 预测侧0~3次报警):
            # 事件全部发生在+3~5.6℃/5min快速爬升段, 模型在爬坡顶点系统性预测回落
            # (now=544.5时+5min预测538), 报警三道门(预测过线/P90过线/连续2轮)全被压住;
            # 补两条与模型无关的物理规则, 详见README"漏报治理"
            alarms, notes = [], []
            hi = tcfg.get("alarm_hi")
            acfg = self.cfg.get("alarm") or {}
            if hi is not None:
                # R1 实测已越线即时报: 考核在该分钟已经记账, 确认门槛/区间都不该再拦;
                # 连续5min即扣分, 报出来让值班员立即压喷水止损
                if acfg.get("actual_over_now", True) and y_now >= hi:
                    alarms.append(f"实测已超温 {y_now:.1f}≥{hi:.0f}{tcfg['unit']}")
                # R2 爬升率预警(物理外推, 放"预警提示"列不占报警): 5分钟抬升≥rise_c
                # 且已进入警戒带 -> 按当前速率外推越线时间; 09-10实测主汽可提前8~16min
                rcfg = acfg.get("rise") or {}
                if rcfg.get("enabled", True) and y_now < hi and len(wide[tag]) >= 6:
                    band = float(rcfg.get("band_c", 3.0))
                    rise_c = float(rcfg.get("rise_c_per_5min", 2.0))
                    y5 = wide[tag].iloc[-6]
                    if y_now >= hi - band and np.isfinite(y5):
                        r5 = y_now - float(y5)
                        if r5 >= rise_c:
                            eta = int(np.ceil((hi - y_now) / r5 * 5))
                            notes.append(f"快速爬升{r5:.1f}℃/5min, 外推约{eta}min后"
                                         f"达{hi:.0f}{tcfg['unit']}")
                # 超温判据参与的最短视野(alarm.hi_h_min, 2026-09-22): 3min档默认
                # 只画曲线不进报警 —— 报警通道(P10/P90/预计过线)行为与旧版逐字一致
                _hi_h_min = int((self.cfg.get("alarm") or {}).get("hi_h_min", 5) or 0)
                for h in self.cfg["horizons"]:
                    if h < _hi_h_min:
                        continue
                    v = row.get(f"+{h}min")
                    if v is None:
                        continue
                    p10 = row.get(f"P10({h}min)")
                    p90 = row.get(f"P90({h}min)")
                    if p10 is not None and p10 >= hi:
                        # P10已过线: 90%以上概率超温, 无需等待确认
                        alarms.append(f"{h}min后超温置信度高 P10 {p10:.1f}≥{hi:.0f}"
                                      f"{tcfg['unit']} (预计{v:.1f})")
                        if adv:
                            self._alarm_streak[(key, f"hi{h}")] = \
                                self._alarm_streak.get((key, f"hi{h}"), 0) + 1
                        continue
                    thr = p90 if p90 is not None else v   # 有区间用90%上界判界
                    if self._alarm_confirm(key, f"hi{h}", thr >= hi, adv=adv):
                        if p90 is not None:
                            alarms.append(f"{h}min后超温风险 (预计{v:.1f}, "
                                          f"90%置信上界{p90:.1f}≥{hi:.0f}{tcfg['unit']})")
                        else:
                            alarms.append(f"{h}min后预计超温 {v:.1f}≥{hi:.0f}{tcfg['unit']}")
                    elif p90 is not None and v < hi <= p90:
                        notes.append(f"{h}min区间上界{p90:.1f}逼近{hi:.0f}{tcfg['unit']}")
            dev = tcfg.get("alarm_dev")
            # 压力偏差提示仅适用于主汽压(与机前设定01:MPSP比较);
            # 汽包压力天然高于机前压力0.8~1.2MPa(过热器压降), 不做设定偏离判断
            # 2026-09-13定稿(用户决定): 偏差**仅展示不报警**——写"预警提示"列
            # (UI提示区/日报统计可见), 不进报警列/横幅/报警计数. 未来压力与滑压
            # 设定值的偏离本质是运行工况而非异常, 当报警只会制造报警疲劳
            # (09-10~11实测刷屏379行, 占报警总数99%, 淹没真超温).
            # 展示口径=实测当前偏差(预测5min会向设定回归, 挂预测判据时真偏离段
            # 几乎永不显示); 设定值爬坡期(滑压跟踪滞后是常态)不提示, 防自身刷屏;
            # alarm.dev_as_alarm: true 恢复旧报警行为(判据=预测偏离, 连续2轮确认)
            if dev is not None and tag == U(self.cfg, "MSPRS") \
                    and U(self.cfg, "MPSP") in wide.columns and np.isfinite(wide[U(self.cfg, "MPSP")].iloc[-1]):
                sp = float(wide[U(self.cfg, "MPSP")].iloc[-1])
                row["设定值"] = round(sp, 2)
                dev_h = int(acfg.get("dev_horizon_min", 5) or 0)
                sp_thr = float(acfg.get("dev_sp_stable_mpa", 0.1))
                sp5 = wide[U(self.cfg, "MPSP")].iloc[-6] if len(wide[U(self.cfg, "MPSP")]) >= 6 else np.nan
                sp_ramping = np.isfinite(sp5) and abs(sp - float(sp5)) >= sp_thr
                if bool(acfg.get("dev_as_alarm", False)):
                    for h in self.cfg["horizons"]:
                        v = row.get(f"+{h}min")
                        if v is None or (dev_h and h > dev_h) or sp_ramping:
                            continue
                        if self._alarm_confirm(key, f"dev{h}", abs(v - sp) >= dev, adv=adv):
                            alarms.append(f"{h}min后偏离设定 {v:.2f} (|Δ|≥{dev}{tcfg['unit']})")
                elif not sp_ramping and abs(y_now - sp) >= dev:
                    notes.append(f"实测偏离设定 {y_now - sp:+.2f}MPa "
                                 f"(实测{y_now:.2f}/设定{sp:.2f}, |Δ|≥{dev})")
            # 工况征兆并入预警提示(2026-09-15阶段1): 仅提示级, 不进报警列/横幅/
            # 报警计数; 只挂汽温目标行(征兆画像本就是超温前兆, 压力行不重复刷)
            if prec is not None and hi is not None and prec["level"] != "无":
                notes.append(f"工况征兆·{prec['text']}")
            # 越线分类器(2026-09-18, 提示级): 概率列全轮落盘(对账底座), 提示文本
            # 只在episode内挂(连续2min过阈值起段/断开30min并段, 与离线口径一致);
            # 不进报警列/横幅 —— 报警通道(R1/R2/P10/P90)零改动
            ck = self._cls_keys.get(key)
            if ck is not None and ck in cls_p:
                pv = cls_p[ck]
                row["越线概率"] = round(pv, 3)
                if adv:
                    on = self._cls_hint[ck].step(now, pv)
                else:
                    on = self._cls_hint[ck].on
                if on:
                    notes.append(f"15min内显著越线概率{pv:.0%}(分类器)")
            row["报警"] = "; ".join(alarms) if alarms else ""
            row["预警提示"] = "; ".join(notes) if notes else ""
            # 汽温考核规则引擎(主/再热汽温): 当班计分 + 预测前瞻风险
            preds = {h: row.get(f"+{h}min") for h in self.cfg["horizons"]}
            preds["_now"] = y_now
            try:
                info = self.risk.update(key, wide, preds, now, target_tag=tag)
                row["考核风险"] = info["summary"]
            except Exception as e:
                row["考核风险"] = f"[考核引擎异常: {e}]"
            # 工况征兆列(2026-09-15阶段1): 单元级, 各目标行同值(无/注意/高危+明细);
            # 追加在行尾不动现有列序, 日报每班统计按本列口径
            row["工况征兆"] = prec["text"] if prec is not None else "无"
            out_rows.append(row)
        self.risk.save()
        res = pd.DataFrame(out_rows)
        self._pred_min, self._pred_fp, self._last_res = now, fp, res
        return res

    # ---------------- 输出 ----------------
    def append_history(self, wide):
        """新时间行追加到滚动存档(供重训).

        - 窗口内所有新于文件尾的行都写入(不只是最后一行): 引擎卡顿/守卫拦截
          造成的缺分钟在恢复后自动回补, 不给重训数据留永久空洞.
        - 去重只读ts列(usecols), 列结构检查只读表头: 数月后文件几十万行时
          不必每轮全量解析; 仅列结构变化时才整文件重对齐.
        - 列结构变化(补测点)时整文件重对齐(列取并集, 旧行新列补NaN), 并把
          列序规范化为taglist顺序 —— 否则不同取数模式的列序差异会让每轮
          都误判"列变更"而反复全量重写.
        - 时间统一显式带秒写出: pandas原生格式会把午夜时间戳省略成纯日期,
          与带秒行混存后无法再解析(每天00:00那行必触发).
        - 整文件重写走"临时文件+os.replace"原子替换, 断电不留半截文件.
        """
        TS_FMT = "%Y-%m-%d %H:%M:%S"
        HIST_FILE.parent.mkdir(exist_ok=True)
        new = wide.copy()
        new.index = new.index.rename("ts")
        # 来料列序规范化(taglist顺序+额外列末尾): 不同取数模式列序可能不同,
        # 不规范化的话每次追加都会误判"列变更"而整文件重写
        canon = [str(t) for t in self.taglist["tag"].astype(str)
                 if t in new.columns]
        extras = sorted(c for c in new.columns if c not in canon)
        new = new[canon + extras]
        # 0字节残留文件(断电/手工清空)与"不存在"同等处理, 否则EmptyDataError每轮崩
        if not HIST_FILE.exists() or HIST_FILE.stat().st_size == 0:
            new.to_csv(HIST_FILE, encoding="utf-8-sig", date_format=TS_FMT)
            return
        # 表头(列结构)与文件尾ts各读一次, 不做全量解析
        # (读侧utf-8-sig: BOM存在则剥离, 不存在也兼容; pandas 2.x默认不剥BOM)
        header = list(pd.read_csv(HIST_FILE, nrows=0, encoding="utf-8-sig").columns)
        old_cols = ["ts"] + header[1:]      # 兼容早期无名列头/BOM
        file_ts = pd.to_datetime(pd.read_csv(HIST_FILE, usecols=[0], names=["ts"],
                                              header=0, encoding="utf-8-sig")["ts"],
                                 format="mixed")
        last_ts = file_ts.max() if len(file_ts) else None
        if old_cols[1:] == list(new.columns):
            rows = new[new.index > last_ts] if last_ts is not None else new
            if len(rows):
                # 追加侧必须用utf-8: pandas 2.x下utf-8-sig每次追加都会在文件
                # 中段写BOM, 下轮解析必崩(BOM只需文件头一次, 首写/重写已带)
                rows.to_csv(HIST_FILE, mode="a", header=False,
                            encoding="utf-8", date_format=TS_FMT)
            return
        # 列结构变化: 整文件重对齐
        old = pd.read_csv(HIST_FILE, encoding="utf-8-sig")
        old.columns = old_cols
        old["ts"] = pd.to_datetime(old["ts"], format="mixed")   # 兼容遗留日期省略行
        merged = pd.concat([old.set_index("ts"), new])
        merged = merged[~merged.index.duplicated(keep="last")].sort_index()
        merged.index.name = "ts"
        # 列序规范化: taglist顺序优先, 清单外/新增列排在末尾(排序稳定)
        canon = [str(t) for t in self.taglist["tag"].astype(str)
                 if t in merged.columns]
        extras = sorted(c for c in merged.columns if c not in canon)
        merged = merged[canon + extras]
        tmp = HIST_FILE.with_suffix(".csv.tmp")
        merged.to_csv(tmp, encoding="utf-8-sig", date_format=TS_FMT)
        os.replace(tmp, HIST_FILE)
        print(f"[rolling] 测点清单变更({len(old_cols)-1}→{len(new.columns)}列), "
              f"rolling.csv已整体重对齐({len(merged)}行, 列序已按taglist规范化)")

    def write_outputs(self, res, wide, quiet=False):
        """写预测输出. 返回本轮实际追加到predictions.csv的行数(0=同分钟被去重,
        触发原因等本轮标注未落盘, 调用方需把原因放回队列留给下一个持久化分钟)."""
        outdir = ROOT / self.cfg["output"]["dir"]
        outdir.mkdir(exist_ok=True)
        now = pd.Timestamp(wide.index.max())
        appended = 0
        # 追加历史(2026-09-04: 输出列变更(如新增P10/P90/预警提示列)时整体重对齐, 防追加错位)
        # 去重只读"时间"列, 列结构检查只读表头: 长期运行文件增大后不必每轮全量解析
        hist_csv = outdir / self.cfg["output"]["csv"]
        if not hist_csv.exists() or hist_csv.stat().st_size == 0:
            res.to_csv(hist_csv, index=False, encoding="utf-8-sig")
            appended = len(res)
        else:
            header = list(pd.read_csv(hist_csv, nrows=0, encoding="utf-8-sig").columns)
            if header == list(res.columns):
                old_times = set(pd.read_csv(hist_csv, usecols=["时间"], encoding="utf-8-sig",
                                            dtype={"时间": str})["时间"])
                res2 = res[~res["时间"].isin(old_times)]
                if len(res2):
                    # 追加侧utf-8(防pandas 2.x中段BOM), BOM由首写/重写时带上
                    res2.to_csv(hist_csv, mode="a", header=False,
                                index=False, encoding="utf-8")
                    appended = len(res2)
            else:
                old = pd.read_csv(hist_csv, dtype={"时间": str}, encoding="utf-8-sig")
                merged = pd.concat([old, res], ignore_index=True)
                merged = merged.drop_duplicates(subset=["时间", "目标"], keep="last")
                tmp = hist_csv.with_suffix(".csv.tmp")
                merged.to_csv(tmp, index=False, encoding="utf-8-sig")
                os.replace(tmp, hist_csv)
                appended = len(merged) - len(old)
                print(f"[output] 预测输出列变更({len(header)}→{len(res.columns)}列), "
                      f"predictions.csv已整体重对齐({len(merged)}行)")
        # 最新快照Excel(写入失败降级跳过: 运行人员用Excel打开查看该文件是
        # 高频动作, 被占用时不能让PermissionError中断本轮的报警打印与状态保存)
        xlsx = outdir / self.cfg["output"]["excel"]
        try:
            with pd.ExcelWriter(xlsx, engine="openpyxl") as w:
                res.to_excel(w, sheet_name="最新预测", index=False)
                hist = wide.iloc[-90:].copy()
                hist.index.name = "时间"
                hist.reset_index().to_excel(w, sheet_name="近90分钟数据", index=False)
        except Exception as e:
            print(f"[output] 预测结果.xlsx写入失败(文件被Excel占用?): {e}")
        # 控制台
        if not quiet:
            cols = ["目标", "当前值"] + [f"+{h}min" for h in self.cfg["horizons"]] + \
                ["报警", "考核风险"]
            print(f"\n===== {now} =====")
            print(res[cols].to_string(index=False))
            alarms = res[res["报警"] != ""]
            if len(alarms):
                print("[!] 报警:")
                for _, a in alarms.iterrows():
                    print(f"  [{a['目标']}] {a['报警']}")
        return appended


# ---------------- 工况征兆提示(2026-09-15 阶段1, 回测定稿共享组) ----------------
def precursor_series(wide, cfg):
    """纯工况征兆画像的向量化计算(每分钟一行, precursor_status的内核).

    口径与 backtest_profile.cond_mask 逐条对齐(1分钟网格上的位置滚动, NaN条件
    记False): C1=max(过热二级喷水A/B)当前值>=spray 或 RHW 15min增量>=rhw_rise
    (再热臂, 共享状态恒含); C2=氧量60min滚动min<=o2(min_periods=15);
    C3=(机前压力-滑压设定)15min滚动min<=pdev(min_periods=5); C4=摆角>=tilt 且
    |末再出口A-B|>=rh1_dev; 门G2=煤量15min增量>=coal_gate 或 负荷15min增量>=
    mw_gate(可配G1/G0). 返回DataFrame(gate/ncond/c1..c4/各量值), 未启用返回None.
    """
    p = cfg.get("precursor") or {}
    if not p.get("enabled", True) or len(wide) < 16:
        return None

    def s(tag):
        return wide[tag] if tag in wide.columns else \
            pd.Series(np.nan, index=wide.index)

    coal_d15 = s(U(cfg, "TOTALFUEL")) - s(U(cfg, "TOTALFUEL")).shift(15)
    mw_d15 = s(U(cfg, "GENMW")) - s(U(cfg, "GENMW")).shift(15)
    mw_d60 = s(U(cfg, "GENMW")) - s(U(cfg, "GENMW")).shift(60)
    gate_cfg = str(p.get("gate", "G2"))
    if gate_cfg == "G0":
        gate = pd.Series(True, index=wide.index)
    elif gate_cfg == "G1":
        gate = ((coal_d15 >= 5.0) | (mw_d60 >= 10.0)).fillna(False)
    else:
        gate = ((coal_d15 >= float(p.get("coal_gate", 2.0)))
                | (mw_d15 >= float(p.get("mw_gate", 3.0)))).fillna(False)

    f2 = pd.concat([s(U(cfg, "27FT78")), s(U(cfg, "27FT79"))], axis=1).max(axis=1)
    rhw_d15 = s(U(cfg, "RHSPWFLOW")) - s(U(cfg, "RHSPWFLOW")).shift(15)
    o2_min60 = s(U(cfg, "O2AVE")).rolling(60, min_periods=15).min()
    pdev = s(U(cfg, "MSPRS")) - s(U(cfg, "MPSP"))
    pdev_min15 = pdev.rolling(15, min_periods=5).min()
    tilt_cur = s(U(cfg, "BNRTDMD"))
    rh1_dev = (s(U(cfg, "RH1AENDTE")) - s(U(cfg, "RH1BENDTE"))).abs()
    c1 = (f2 >= float(p.get("spray", 50.0))).fillna(False)
    c1r = (rhw_d15 >= float(p.get("rhw_rise", 8.0))).fillna(False)
    c2 = (o2_min60 <= float(p.get("o2", 3.2))).fillna(False)
    c3 = (pdev_min15 <= float(p.get("pdev", -0.2))).fillna(False)
    c4 = ((tilt_cur >= float(p.get("tilt", 45.0)))
          & (rh1_dev >= float(p.get("rh1_dev", 10.0)))).fillna(False)
    ncond = (c1 | c1r).astype(int) + c2.astype(int) + c3.astype(int) + c4.astype(int)
    return pd.DataFrame({"gate": gate, "ncond": ncond, "c1": c1, "c1r": c1r,
                         "c2": c2, "c3": c3, "c4": c4,
                         "f2": f2, "rhw_d15": rhw_d15, "o2_min60": o2_min60,
                         "pdev_min15": pdev_min15, "tilt": tilt_cur,
                         "rh1_dev": rh1_dev, "coal_d15": coal_d15,
                         "mw_d15": mw_d15})


def precursor_status(wide, cfg):
    """工况征兆在线状态(每轮末行): {level,text,hits,gate,values}或None.

    回测结论(回测报告_预警画像.md): 纯工况画像召回好(再热0.90~0.95, 首次提示
    中位提前13~14min)但误报21~24次/天, 不能做报警层 —— 只做"提示级状态+模型
    特征". 参数=主/再热共享组(G2/喷50/氧3.2/压-0.2/k2, tband无), 占空比回测
    预期20~30%. level: 门内命中>=k高危 / ==1注意 / 其余无; text带命中明细,
    values供advisor联动(阶段2)引用当轮真实命中条件.
    """
    d = precursor_series(wide, cfg)
    if d is None:
        return None
    r = d.iloc[-1]
    p = cfg.get("precursor") or {}

    def v(x):
        return float(x) if pd.notna(x) else None

    hits, detail = [], []
    if bool(r["c1"]):
        hits.append("c1")
        detail.append(f"二级喷水高{r['f2']:.0f}t/h")
    if bool(r["c1r"]):
        hits.append("c1r")
        detail.append(f"再热喷水快升{r['rhw_d15']:+.1f}t/h/15min")
    if bool(r["c2"]):
        hits.append("c2")
        detail.append(f"低氧{r['o2_min60']:.2f}%(60min最低)")
    if bool(r["c3"]):
        hits.append("c3")
        detail.append(f"压力亏欠{r['pdev_min15']:+.2f}MPa(15min最低)")
    if bool(r["c4"]):
        hits.append("c4")
        detail.append(f"摆角{r['tilt']:.0f}%+末再偏差{r['rh1_dev']:.1f}℃")
    n = len(hits)
    k = int(p.get("k", 2))
    gate = bool(r["gate"])
    if gate and n >= k:
        level = "高危"
    elif gate and n == 1:
        level = "注意"
    else:
        level = "无"
    text = f"{level}({'+'.join(detail)})" if detail and level != "无" else level
    return {"level": level, "text": text, "hits": hits, "gate": gate,
            "values": {"f2": v(r["f2"]), "rhw_d15": v(r["rhw_d15"]),
                       "o2_min60": v(r["o2_min60"]), "pdev_min15": v(r["pdev_min15"]),
                       "tilt": v(r["tilt"]), "rh1_dev": v(r["rh1_dev"]),
                       "coal_d15": v(r["coal_d15"]), "mw_d15": v(r["mw_d15"])}}


# ---------------- 事件触发重算(2026-09-09 B/C): 阀位阶跃 + 模式切换边沿 ----------------
class RecalcTrigger:
    """阀位阶跃/自动-手动切换 -> 唤醒主循环立即重算一轮(B/C共用防抖管道).

    侧线程5s轮询8点(阀位4+AUTO位4, 负载可忽略):
      B 阀位阶跃: |当前-约60s前基准|>step_pct(3%)触发; 触发(含被防抖吸收)后该阀
        重臂 —— 基准只取重臂之后的样本, 同一次阶跃不会在60s窗口内重复命中.
      C 模式切换: AUTO位0<->1跳变立即触发(切换时刻是分布漂移最大的时刻, 比阀位
        3%更本质; 主要服务过热, 再热恒手动天然无跳变).
    防抖: 全局冷却cooldown_sec + 同墙钟分钟合并(30~60s间隔的事件也被并掉).
    侧线程仅afsdk/webapi模式(excel工作簿与csv回放是分钟级数据, 由主循环取数
    顺带喂值, 检测粒度=数据分钟). --once形态没有常驻线程, 本机制整体无效.

    事件去向: output/trigger_log.csv(全部事件含被吸收的) + predictions.csv
    "触发原因"列(实际触发的一轮) + 评估侧模式分桶(切换后switch_window_min分钟).
    """

    def __init__(self, cfg, root=None):
        t = cfg.get("trigger") or {}
        self.enabled = bool(t.get("enabled", True))
        self.poll_sec = float(t.get("poll_sec", 5))
        self.step_pct = float(t.get("step_pct", 3.0))
        self.baseline_sec = float(t.get("baseline_sec", 60))
        self.cooldown_sec = float(t.get("cooldown_sec", 30))
        self.sw_win_min = float(t.get("switch_window_min", 30))
        self.valves = {str(d["tag"]): str(d.get("name", d["tag"]))
                       for d in (t.get("valve_tags") or [])}
        self.autos = {str(d["tag"]): str(d.get("name", d["tag"]))
                      for d in (t.get("auto_tags") or [])}
        self.mode_map = {str(k): [str(x) for x in v]
                         for k, v in (t.get("mode_map") or {}).items()}
        self.tags = list(self.valves) + list(self.autos)
        self.side_thread = False    # 侧线程是否在供数(否则由主循环wide喂)
        self.on_fire = None         # 触发回调(主循环传入wake.set)
        self.root = Path(root) if root else ROOT
        od = Path(str((cfg.get("output") or {}).get("dir", "output")))
        self.outdir = od if od.is_absolute() else self.root / od   # 事件日志目录
        self._lock = threading.Lock()
        self._hist = {tag: deque(maxlen=128) for tag in self.valves}  # (ts,val)采样史
        self._arm = {}              # tag -> 重臂时刻(检测到阶跃后基准重新起算)
        self._last_auto = {}        # AUTO tag -> 上一采样值
        self._edges = deque(maxlen=1024)   # (ts, tag, to)跳变时刻(切换后N分钟分桶)
        self._auto_now = {}         # AUTO tag -> 最新值(模式快照)
        self._last_ts = None        # 最近喂入的数据时间(mode_of缺省基准)
        self.reasons = []           # [(数据ts, 原因文本)]待挂到下一持久化预测行
        self._last_fire = 0.0       # 上次实际触发的墙钟epoch(冷却锚点)
        self._fire_min = None       # 上次触发的墙钟分钟(同分钟合并, 整数分钟号)
        self._log_err = 0           # 日志连续失败计数(防刷屏)

    # ------------------------------------------------ 喂入与判定
    def feed(self, ts, values):
        """喂一批最新采样(侧线程5s或主循环每轮). ts=数据时间, values={tag:有限值}.

        返回本次实际触发的原因列表(被冷却/同分钟吸收的只写日志).
        """
        if not self.enabled:
            return []
        ts = pd.Timestamp(ts)
        with self._lock:
            self._last_ts = ts
        emitted = []
        for tag, v in sorted(values.items()):
            if not np.isfinite(v):
                continue
            if tag in self.valves:
                r = self._feed_valve(ts, float(v), tag)
            elif tag in self.autos:
                r = self._feed_auto(ts, float(v), tag)
            else:
                r = None
            if r:
                emitted.append(r)
        return emitted

    def _feed_valve(self, ts, v, tag):
        hist = self._hist[tag]
        hist.append((ts, v))
        arm = self._arm.get(tag)
        base = None
        cutoff = ts - pd.Timedelta(seconds=self.baseline_sec)
        for bts, bv in reversed(hist):    # deque仅~2分钟样本, 倒扫即可
            if bts > cutoff:
                continue
            if arm is not None and bts <= arm:
                break                      # 重臂前的样本不作基准
            base = bv
            break
        if base is None or abs(v - base) <= self.step_pct:
            return None
        self._arm[tag] = ts                # 检测到阶跃即重臂(吸收的也一样, 防同一步骤重复命中)
        reason = f"阀位阶跃 {self.valves[tag]} {base:.0f}%→{v:.0f}%"
        fired = self._try_fire(ts, reason)
        self._log(ts, "阀位阶跃", tag, self.valves[tag], f"{base:.1f}%", f"{v:.1f}%",
                  "触发重算" if fired else "被防抖吸收")
        return (ts, reason) if fired else None

    def _feed_auto(self, ts, v, tag):
        last = self._last_auto.get(tag)
        self._last_auto[tag] = v
        self._auto_now[tag] = v
        if last is None or not np.isfinite(last) or (last > 0.5) == (v > 0.5):
            return None
        with self._lock:
            self._edges.append((ts, tag, 1.0 if v > 0.5 else 0.0))
        reason = f"模式切换 {self.autos[tag]} {'投自动' if v > 0.5 else '退自动'}"
        fired = self._try_fire(ts, reason)
        self._log(ts, "模式切换", tag, self.autos[tag],
                  f"{'>0.5' if last > 0.5 else '<=0.5'}", f"{'>0.5' if v > 0.5 else '<=0.5'}",
                  "触发重算" if fired else "被防抖吸收")
        return (ts, reason) if fired else None

    def _try_fire(self, ts, reason):
        """全局防抖: 冷却内或同墙钟分钟已触发过 -> 只吸收; 通过则入队并回调唤醒."""
        wall = self._wall()
        wm = int(wall // 60)             # 墙钟分钟(同分钟合并)
        with self._lock:
            if wall - self._last_fire < self.cooldown_sec:
                return False
            if self._fire_min == wm:
                return False
            self._last_fire = wall
            self._fire_min = wm
            self.reasons.append((ts, reason))
        if self.on_fire is not None:
            try:
                self.on_fire()
            except Exception:
                pass
        return True

    @staticmethod
    def _wall():
        """墙钟(测试可注入假时钟测冷却/同分钟合并)."""
        return time.time()

    def consume(self):
        """取走待挂原因(本轮预测行将携带)."""
        with self._lock:
            rs = self.reasons
            self.reasons = []
        return rs

    def requeue(self, rs):
        """本轮行未持久化(同分钟细化被去重)时放回, 留给下一个持久化分钟."""
        if rs:
            with self._lock:
                self.reasons[0:0] = list(rs)

    # ------------------------------------------------ 模式快照(评估侧F用)
    def mode_of(self, key, ts=None):
        """目标key的模式分桶标签: 切换后N分钟 > 自动 > 手动; AUTO位无数据=未知.

        ts缺省用最近一次喂入的数据时间(而非墙钟: csv回放/数据滞后时两者不等).
        """
        tags = self.mode_map.get(key) or []
        with self._lock:
            if ts is None:
                ts = self._last_ts or pd.Timestamp.now()
            ts = pd.Timestamp(ts)
            known = [self._auto_now.get(t) for t in tags
                     if self._auto_now.get(t) is not None
                     and np.isfinite(self._auto_now[t])]
            win = pd.Timedelta(minutes=self.sw_win_min)
            switched = any(e_ts <= ts <= e_ts + win
                           for e_ts, e_tag, _ in self._edges if e_tag in tags)
        if not known:
            return "未知"
        if switched:
            return f"切换后{self.sw_win_min:.0f}min"
        return "自动" if any(v > 0.5 for v in known) else "手动"

    # ------------------------------------------------ 事件日志
    def _log(self, ts, kind, tag, name, frm, to, result):
        try:
            g = self.outdir / "trigger_log.csv"
            g.parent.mkdir(exist_ok=True)
            new = (not g.exists()) or g.stat().st_size == 0
            with open(g, "a", encoding="utf-8-sig" if new else "utf-8") as f:
                if new:
                    f.write("墙钟时间,数据时间,类型,tag,名称,从,到,结果\n")
                f.write(f"{pd.Timestamp.now():%Y-%m-%d %H:%M:%S},{ts:%Y-%m-%d %H:%M:%S},"
                        f"{kind},{tag},{name},{frm},{to},{result}\n")
        except Exception as e:
            self._log_err += 1
            if self._log_err <= 3 or self._log_err % 50 == 0:
                print(f"[trigger] 事件日志写入失败({self._log_err}次): {e}")


def start_trigger_thread(cfg, pred, wake=None, running=lambda: True):
    """启动触发侧线程(仅afsdk/webapi; 其余模式由主循环run_once顺带喂值).

    返回"side"/"fallback"/None(未启用). wake在触发命中时被set, 主循环的
    sleep改为wake.wait(timeout=poll_sec)即可被立即唤醒重算.
    """
    trig = getattr(pred, "trigger", None)
    if trig is None or not trig.enabled or not trig.tags:
        return None
    if wake is not None:
        trig.on_fire = wake.set
    mode = (cfg.get("pi") or {}).get("mode", "excel")
    if mode not in ("afsdk", "webapi"):
        print(f"[trigger] pi.mode={mode}无5s侧线程(分钟级数据源), "
              f"事件检测由主循环取数顺带完成, 反应粒度=数据分钟")
        return "fallback"

    import copy
    cfg2 = copy.deepcopy(cfg)
    cfg2["features"]["hist_window_min"] = 3   # 侧线程只要~60s基准, 窗口压小
    fail_streak = 0

    def _loop():
        nonlocal fail_streak
        src = None
        try:
            src = make_source(cfg2, trig.tags)
        except Exception as e:
            print(f"[trigger] 侧线程取数源创建失败, 事件触发降级为主循环顺带检测: {e}")
            return
        trig.side_thread = True
        print(f"[trigger] 事件触发侧线程已启动: {len(trig.tags)}点×{trig.poll_sec:.0f}s轮询 "
              f"(阶跃>{trig.step_pct:g}%/基准{trig.baseline_sec:.0f}s前值/"
              f"冷却{trig.cooldown_sec:.0f}s/同分钟合并)")
        while running():
            try:
                w = src.read()
                vals = {}
                for t in trig.tags:
                    if t in w.columns:
                        s = w[t].dropna()
                        if len(s):
                            vals[t] = float(s.iloc[-1])
                if vals:
                    trig.feed(w.index.max(), vals)
                fail_streak = 0
            except StopIteration:
                return
            except Exception as e:
                fail_streak += 1
                if fail_streak <= 3 or fail_streak % 60 == 0:
                    print(f"[trigger] 侧线程取数失败({fail_streak}连续): {e}")
            time.sleep(trig.poll_sec)

    threading.Thread(target=_loop, daemon=True, name="trigger-poll").start()
    return "side"


# ---------------- 自动重训(2026-09-04): 周期触发 + 精度触发 ----------------
RETRAIN_MARKER = ROOT / "state" / "last_auto_train.json"


class AutoRetrainer:
    """运行中自动重训(无界面predict_live与live_ui共用).

    周期触发: 滚动数据>=1天 且 距上次重训>=days天 -> 子进程train.py(读rolling快照,
    与引擎逐分钟追加互不干扰) -> reload_models热加载(误差记忆保留).
    定时到点(2026-09-13): at="HH:MM"(如"04:00")时周期触发改为每天该时刻检查
    —— 上次重训完成后+(days-1)天的第一个at时刻触发, 训练耗时不影响次日准点;
    凌晨训练避开白天与实时预测/UI的资源竞争. at后at_grace_h小时宽限, 错过
    (进程停了/被最小间隔抑制)的槽点不白天补跑, 等下一个at. at未设=旧行为
    (满days天即触发, 触发时刻逐日漂移).

    精度触发(accuracy_trigger, 与days解耦——2026-09-07): days=0只关周期重训,
    精度触发独立生效(此前days=0会连带关掉精度触发, 09-06概念漂移31h后才重训).
    三路信号(2026-09-07加速: 24h滑窗对突发漂移慢半拍, 响应从~24h+压到1~2h):
      a. 24h自评"优于基线%"持续劣化>=degrade_hours(原口径);
      b. 6h短窗(fast_window_h)劣化持续>=fast_degrade_hours;
      c. 偏置监控: 短窗滚动平均误差|bias|超阈(温度bias_temp_c/压力bias_press_mpa)
         持续>=bias_hours —— 09-06式系统性过预测(+6.3℃)的直读信号.
    两次重训不少于min_interval_h防抖.

    status: off|idle|running|done|failed, 供UI展示; request_now支持"立即重训"按钮.
    """

    CHECK_SEC = 600   # 常规检查间隔(精度触发的"持续N小时"按检查时刻采样, 粒度10min)

    def __init__(self, cfg, days=0, at=None, on_reload=None):
        a = cfg.get("auto_retrain", {}) or {}
        self.cfg = cfg
        self.days = int(days if days > 0 else a.get("days", 0))
        # 定时时刻: 参数显式传入(含空串=显式关闭) > config auto_retrain.at
        self.at, self.at_str = self._parse_at(
            at if at is not None else a.get("at", ""))
        # 只设定时未设周期: 按每天处理(at的本意就是"每天/每N天的HH:MM")
        if self.at is not None and self.days <= 0:
            self.days = 1
        self.at_grace_h = float(a.get("at_grace_h", 2))
        self.acc_on = bool(a.get("accuracy_trigger", True))
        self.acc_pct = float(a.get("degrade_improve_pct", 0))
        self.acc_hours = float(a.get("degrade_hours", 2))
        self.min_gap_h = float(a.get("min_interval_h", 6))
        self.fast_window_h = float(a.get("fast_window_h", 6))
        self.fast_degrade_hours = float(a.get("fast_degrade_hours", 1))
        self.fast_min_n = int(a.get("fast_min_n", 30))
        self.bias_temp_c = float(a.get("bias_temp_c", 1.5))
        self.bias_press_mpa = float(a.get("bias_press_mpa", 0.2))
        self.bias_hours = float(a.get("bias_hours", 1))
        self.bias_min_n = int(a.get("bias_min_n", 60))
        self.on_reload = on_reload
        self.request_now = False
        self.status = "off" if (self.days <= 0 and not self.acc_on) else "idle"
        self.msg = ""
        self.last_run = None
        self._last_check = 0.0
        self._degrade_since = {}
        self._fast_since = {}
        self._bias_since = {}
        self._load_marker()

    def _load_marker(self):
        if RETRAIN_MARKER.exists():
            try:
                self.last_run = pd.Timestamp(json.loads(
                    RETRAIN_MARKER.read_text(encoding="utf-8")).get("ts"))
            except Exception:
                pass

    @staticmethod
    def _parse_at(s):
        """'HH:MM' -> (Timedelta, 'HH:MM'); 空/非法 -> (None, '')并提示(不中断)."""
        if s is None:
            return None, ""
        s = str(s).strip()
        parts = s.split(":")
        ok = len(parts) == 2 and all(p.isdigit() for p in parts)
        if ok:
            hh, mm = int(parts[0]), int(parts[1])
            ok = 0 <= hh <= 23 and 0 <= mm <= 59
        if not ok:
            print(f"[retrain] 定时时刻无法解析({s!r}, 应为HH:MM如04:00), 按未设定时")
            return None, ""
        return pd.Timedelta(hours=hh, minutes=mm), f"{int(parts[0]):02d}:{int(parts[1]):02d}"

    def set_at(self, s):
        """UI改定时时刻(空串=清掉定时, 回到"满days天即触发"). 不改days —— 周期
        开关仍由set_days/复选框管; 启动时配置里"只有at没有days"才默认每天."""
        self.at, self.at_str = self._parse_at(s)
        if self.status != "running":
            self.status = "off" if (self.days <= 0 and not self.acc_on) else "idle"

    def set_days(self, days):
        """UI/命令行动态改周期(0=只关周期, 精度触发不受影响). 重训进行中不改status."""
        self.days = int(days)
        if self.status != "running":
            self.status = "off" if (self.days <= 0 and not self.acc_on) else "idle"

    def _periodic_due(self, since_h, now=None):
        """周期触发判定(2026-09-13定时重训).

        at未设(旧行为): 距上次重训>=days天即触发 —— 触发时刻逐日漂移(上次完成
        时刻+days天), 白天高峰期也可能全核训练.
        at已设(如04:00): 锚点=上次重训完成时刻+(days-1)天, 锚点后的第一个at时刻
        起触发(days=1即每天准点, 训练耗时不让触发时刻逐日推后). 只在每天
        [at, at+at_grace_h)窗口内触发 —— 白天永不补训(凌晨训练避开资源竞争
        的初衷), 进程停了错过槽点就顺延到下一个凌晨窗口.
        since_h=None(装上从未训过): 立即触发, 首训不等待定时(1440分钟数据门槛
        仍在maybe_retrain里拦截).
        """
        if since_h is None:
            return True
        if self.at is None:
            return since_h / 24.0 >= self.days
        now = pd.Timestamp.now() if now is None else pd.Timestamp(now)
        anchor = self.last_run + pd.Timedelta(days=max(self.days - 1, 0))
        slot = now.normalize() + self.at          # 今天最新的at时刻
        if now < slot:
            slot -= pd.Timedelta(days=1)          # 还没到 -> 用昨天的(最近一个已过槽点)
        return anchor < slot <= now < slot + pd.Timedelta(hours=self.at_grace_h)

    def maybe_retrain(self, pred, force=False):
        """由引擎循环/UI线程周期调用; 返回True表示本轮触发了重训.

        force/request_now(手动"立即重训")绕过节流/数据量门槛/最小间隔 —— 用户显式操作.
        """
        now = time.time()
        manual = force or self.request_now
        if not manual and now - self._last_check < self.CHECK_SEC:
            return False
        self._last_check = now
        if self.status == "running":
            # 已有重训在跑: 手动请求就地消化(用户意图是"确保重训一次", 正在满足)
            self.request_now = False
            return False
        rolling = ROOT / "history" / "rolling.csv"
        have = 0
        if rolling.exists():
            with rolling.open(encoding="utf-8") as f:
                have = max(0, sum(1 for _ in f) - 1)
        if not manual and have < 1440:
            self.msg = f"滚动数据积累中({have}/1440分钟)"
            return False
        since_h = ((pd.Timestamp.now() - self.last_run).total_seconds() / 3600.0
                   if self.last_run is not None else None)
        periodic_due = self.days > 0 and self._periodic_due(since_h)
        acc_due, why = self._accuracy_due(pred)
        if not (manual or periodic_due or acc_due):
            if not self.msg.startswith(("精度", "短窗", "偏置")):   # 保留观察提示
                self.msg = ""
            return False
        if (not manual and since_h is not None and since_h < self.min_gap_h):
            self.msg = f"距上次重训{since_h:.1f}h < 最小间隔{self.min_gap_h}h, 触发被抑制"
            return False
        reason = "手动" if manual else (why or "周期")
        self.request_now = False
        self._run(pred, reason)
        return True

    def _accuracy_due(self, pred):
        """三路精度触发判定(全用交付口径指标): 24h劣化 / 6h短窗劣化 / 偏置监控."""
        if not self.acc_on or pred is None:
            self._degrade_since.clear()
            self._fast_since.clear()
            self._bias_since.clear()
            return False, None
        try:
            met24 = pred.rolling_metrics(24)
            met6 = pred.rolling_metrics(self.fast_window_h)
        except Exception:
            return False, None
        now = pd.Timestamp.now()

        def _sustained(since_map, bad, hours, label):
            """坏名单持续超hours小时即触发; 名单好转清零; 未满时长给观察提示."""
            for n in list(since_map):
                if n not in bad:
                    del since_map[n]
            if not bad:
                return None, None
            for n in bad:
                since_map.setdefault(n, now)
            for n in bad:
                hrs = (now - since_map[n]).total_seconds() / 3600.0
                if hrs >= hours:
                    return (f"{label}: {n}等{len(bad)}个模型{label}已持续{hrs:.1f}h",
                            None)
            return None, f"{label}观察中({len(bad)}个模型, 需持续{hours:.0f}h)"

        bad24 = [n for n, d in met24.items()
                 if d.get("n", 0) >= 100 and d.get("improve_pct", 100.0) < self.acc_pct]
        bad6 = [n for n, d in met6.items()
                if d.get("n", 0) >= self.fast_min_n
                and d.get("improve_pct", 100.0) < self.acc_pct]

        def _bias_thr(n):
            return self.bias_press_mpa if "press" in n else self.bias_temp_c

        biasbad = [n for n, d in met6.items()
                   if d.get("n", 0) >= self.bias_min_n
                   and abs(d.get("bias", 0.0)) > _bias_thr(n)]
        trig, obs = [], []
        for since, bad, hours, label in (
                (self._degrade_since, bad24, self.acc_hours, "精度触发(24h劣化)"),
                (self._fast_since, bad6, self.fast_degrade_hours, "短窗精度触发"),
                (self._bias_since, biasbad, self.bias_hours, "偏置触发")):
            r, o = _sustained(since, bad, hours, label)
            if r:
                trig.append(r)
            elif o:
                obs.append(o)
        if trig:
            return True, " + ".join(trig)
        self.msg = "；".join(obs) if obs else ""
        return False, None

    def _run(self, pred, reason):
        import shutil
        import subprocess
        self.status, self.msg = "running", f"{reason}触发, 重训中..."
        print(f"[retrain] {self.msg}")
        t0 = time.time()
        rolling = ROOT / "history" / "rolling.csv"
        snap = ROOT / "history" / "rolling_snapshot.csv"
        try:
            if not rolling.exists():
                raise FileNotFoundError(
                    f"滚动存档不存在: {rolling}(手动重训绕过了数据量门槛, "
                    "但没有任何训练数据可用; 先让实时程序落档积累)")
            shutil.copyfile(rolling, snap)
            self._verify_snapshot(snap)
            # frozen(exe)下train.py不在磁盘上, 走launcher子命令; 开发机直接跑脚本
            cmd = ([sys.executable, "train"] if getattr(sys, "frozen", False)
                   else [sys.executable, str(ROOT / "train.py")])
            # 资源礼让(2026-09-12): 训练子进程降为below-normal优先级, 与实时预测
            # 循环/UI/值班员操作抢机器时让路 —— 此前默认优先级+全核LightGBM, 部署机
            # 上整机卡死只能强杀, 留下混代模型目录(1353代模型+1333代meta)废掉在线预测
            creationflags = 0x00004000 if os.name == "nt" else 0  # BELOW_NORMAL
            # 超时保护: train.py挂死(AV扫描锁模型文件/LightGBM死锁)时subprocess.
            # run永不返回, 无界面主循环/重训线程会永久冻结且无任何错误输出;
            # 半核限流后6个月数据全量重训可达数小时(慢机更久), 上限放宽到4h
            # (训练期间预测循环照常跑旧模型, 不阻塞任何在线功能)
            r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True,
                               timeout=14400, creationflags=creationflags,
                               env={**os.environ, "STEAM_PRED_ROLLING": str(snap)})
        except Exception as e:
            # 任何异常都必须离开running态, 否则防重入闸永久关闭, 重训静默死亡
            self.status, self.msg = "failed", f"重训异常: {type(e).__name__}: {e}"
            print(f"[retrain] {self.msg}")
            snap.unlink(missing_ok=True)
            return
        finally:
            snap.unlink(missing_ok=True)
        if r.returncode != 0:
            self.status = "failed"
            # train.py的traceback走stderr, 只看stdout会丢失失败原因
            self.msg = f"重训失败: {(r.stderr or r.stdout or '')[-300:]}"
            print(f"[retrain] {self.msg}")
            return
        if pred is not None:
            try:
                pred.reload_models()
            except Exception as e:
                self.status, self.msg = "failed", f"热加载失败: {e}"
                print(f"[retrain] {self.msg}")
                return
        if self.on_reload is not None:
            try:
                self.on_reload()
            except Exception:
                pass
        self.last_run = pd.Timestamp.now()
        RETRAIN_MARKER.parent.mkdir(exist_ok=True)
        write_text_atomic(RETRAIN_MARKER, json.dumps({"ts": str(self.last_run)}))
        self.status = "done"
        self.msg = f"{reason}重训完成({time.time()-t0:.0f}s), 已热加载"
        self._degrade_since.clear()
        print(f"[retrain] {self.msg}")

    @staticmethod
    def _verify_snapshot(snap, retries=2):
        """校验快照尾部完整性: 引擎正在追加时copyfile可能截到半行,
        train.py读到会ParserError. 不完整则重拷(至多retries次)."""
        import shutil
        for _ in range(retries):
            data = snap.read_bytes()
            lines = data.splitlines()
            if not lines:
                return
            ncol = max(len(l.split(b",")) for l in lines[:5])
            # 完整=末行以换行结束; 或(无尾换行但)末行字段数与表头一致
            if data.endswith(b"\n") or len(lines[-1].split(b",")) == ncol:
                return
            time.sleep(0.5)
            shutil.copyfile(snap.with_name("rolling.csv"), snap)
        raise RuntimeError("rolling.csv快照连续不完整(引擎写入冲突), 请重试")


# ---------------- 测点取数巡检(2026-09-07) ----------------
def tag_watch_report(cfg, root=None):
    """全清单测点近24h落档覆盖率体检 -> output/tag_watch_report.csv(每日一次).

    背景(2026-09-07诊断): 吹灰程控三点(01:SBWCKINPROG/01:SBWCCKINPROG/01:SBWAOPHRUN)
    在rolling里持续全NaN, 而它们正是低负荷段再热汽温(漂移重灾区)的最大结构性
    盲区 —— 不主动巡检的话"测点取不到数"只会沉默到下次人工翻表.
    分块读取只保留尾部(内存有界, 回填数月后的rolling每天读一次也不吃满内存).
    返回报告DataFrame(无rolling时返回None).
    """
    root = Path(root) if root else ROOT
    hist = root / "history" / "rolling.csv"
    if not hist.exists() or hist.stat().st_size == 0:
        return None
    wcfg = cfg.get("tag_watch", {}) or {}
    lookback_h = float(wcfg.get("lookback_h", 24))
    cov_min = float(wcfg.get("cov_min", 0.05))
    max_rows = int(lookback_h * 60 * 2) + 2000   # 2倍窗口冗余(去重/缺分钟)
    tail = None
    try:
        for ch in pd.read_csv(hist, chunksize=20000, encoding="utf-8-sig"):
            tail = ch if tail is None else pd.concat([tail, ch]).iloc[-max_rows:]
    except Exception as e:
        print(f"[watch] rolling读取失败, 跳过巡检: {e}")
        return None
    if tail is None or not len(tail):
        return None
    ts = pd.to_datetime(tail["ts"], format="mixed", errors="coerce")
    ok_ts = ts.notna()
    cutoff = ts[ok_ts].max() - pd.Timedelta(hours=lookback_h)
    d = tail[ok_ts & (ts >= cutoff)]
    if len(d) < 60:
        print(f"[watch] 近{lookback_h:.0f}h落档仅{len(d)}行, 样本太少跳过巡检")
        return None
    taglist = pd.read_csv(root / cfg["paths"]["taglist"])
    names = dict(zip(taglist["tag"].astype(str), taglist["name"]))
    rows = []
    for t in taglist["tag"].astype(str):
        cov = float(d[t].notna().mean()) if t in d.columns else 0.0
        st = "取不到数" if cov < cov_min else ("稀疏" if cov < 0.5 else "正常")
        rows.append({"检查时间": str(pd.Timestamp.now())[:19],
                     "tag": t, "名称": names.get(t, ""),
                     "近24h覆盖率": round(cov, 3), "状态": st})
    rep = pd.DataFrame(rows)
    outdir = root / cfg["output"]["dir"]
    outdir.mkdir(exist_ok=True)
    rep.to_csv(outdir / "tag_watch_report.csv", index=False, encoding="utf-8-sig")
    bad = rep[rep["状态"] != "正常"]
    dead = rep[rep["状态"] == "取不到数"]
    if len(dead):
        print(f"[watch] [!] {len(dead)}个测点近24h取不到数(需现场核实点名/权限/"
              f"exception压缩设置):")
        for _, r in dead.iterrows():
            print(f"  {r['tag']:<22} {r['名称']}")
    return rep


def report_daily_has_data(day, cfg=None):
    """昨日是否有预测记录(report_daily.has_data的安全包装, 供补生成日报判断)."""
    try:
        import report_daily
        return report_daily.has_data(day, cfg)
    except Exception:
        return True    # 判断失败时保守生成(幂等, 至多一份空日报)


def run_once(pred, source, cfg, append_hist=True, write_out=True, quiet=False):
    """跑一轮: 取数->停滞守卫->核验->预测->输出. 返回(res, wide), 无有效预测时返回None."""
    wide = source.read()
    # 时间戳统一取整分: webapi等模式的时间戳带当前墙钟秒数且每轮漂移, 不取整
    # 会造成rolling.csv同分钟双行/到期核验due对不上; 其余模式本身整分, 取整是无操作
    wide.index = pd.DatetimeIndex(wide.index).floor("1min")
    wide = wide[~wide.index.duplicated(keep="last")].sort_index()
    need = cfg["features"]["hist_window_min"]
    # 野时间戳防御: 坏格换算出的1899年等离群时间会把1分钟网格拉到千万行
    # (内存爆炸, 报错与根因相距十万八千里) —— 网格化前把窗口裁到最近有限范围
    if len(wide) and (wide.index.max() - wide.index.min()) > pd.Timedelta(minutes=need + 120):
        wide = wide[wide.index > wide.index.max() - pd.Timedelta(minutes=need + 120)]
    # 对齐到1分钟网格(缺分钟补NaN行): 训练端load_wide是网格化的, shift(5)等特征
    # 语义=严格5分钟; 实时端不网格化的话缺行后lag变成"往前第5个存在的行", 两端口径漂移
    if len(wide) > 1:
        grid = pd.date_range(wide.index.min(), wide.index.max(), freq="1min")
        wide = wide.reindex(grid)
    # 每轮取数快照(pi.snapshot_csv, 排障用: webapi/afsdk取数争议时有原始凭据)
    snap_csv = (cfg.get("pi") or {}).get("snapshot_csv")
    if snap_csv:
        try:
            sp = Path(snap_csv)
            if not sp.is_absolute():
                sp = ROOT / sp
            wide.to_csv(sp, index_label="ts", encoding="utf-8-sig")
        except Exception as e:
            print(f"[snap] 取数快照写入失败: {e}")
    # 量程合理性过滤(2026-09-24 M1): Good质量坏点最后防线 —— 快照是"PI原始
    # 给了什么"的排障凭据必须保留原貌, 快照写完后才洗; 放停滞守卫之前, 链路级
    # 故障轮次(守卫触发前)的坏值也先洗, 每轮数据"活着"就先过一遍量程.
    # 越界->NaN与取数层"坏质量->缺测"同语义, 下游(特征/预测/核验/rolling/考核/
    # UI)全部受益; 快照之后append_history之前, rolling.csv从此干净.
    ranges = load_ranges(cfg)   # 每轮读内存dict, config热改即生效
    tail_bad = []
    if ranges:
        # 坏值冻结检测必须在清洗前取证(2026-09-24二轮审查): 目标测点冻结在
        # 越界值上(网关挂起转0/满量程)时, 清洗置NaN会让stagnation_check的
        # dropna后长度不足而失明 —— 洗前留证据, 洗后并入守卫问题列表
        frozen = int((cfg.get("pi") or {}).get("frozen_min", 10))
        for tc in cfg["targets"].values():
            tag = tc["tag"]
            if tag not in ranges or tag not in wide.columns:
                continue
            tail = wide[tag].iloc[-frozen:]
            ok = tail.notna()
            if int(ok.sum()) >= max(3, frozen):
                vals = tail[ok]
                lo, hi = ranges[tag]
                # 恒定性判据(nunique==1, 三轮审查): 真实启停机(停机降温跌破
                # 量程下限/启动升压低于下限)是"活数据全越界", 只清不拦, 否则
                # 停机期间整轮误拦数小时致rolling断档; 网关挂起转的坏值是
                # 常数0/满量程, nunique==1仍能抓到(与冻结守卫同语义)
                if vals.nunique() == 1 \
                        and bool(((vals < lo) | (vals > hi)).all()):
                    tail_bad.append(
                        f"{tc['name']}最近{int(ok.sum())}分钟恒为{float(vals.iloc[-1]):g}"
                        f"越出量程[{lo:g},{hi:g}](疑似坏值冻结, 已置NaN)")
        detail = {}
        n_bad = sanitize(wide, ranges, detail)[0]
        if n_bad:
            print(f"[sanity] 本轮清洗越界值{n_bad}格: "
                  f"{ {k: v for k, v in sorted(detail.items(), key=lambda x: -x[1])[:5]} }")
            if ratio_alert(n_bad, wide):
                log_guard(cfg, {"wall": str(pd.Timestamp.now())[:19],
                                "asof": str(wide.index.max())[:19],
                                "problems": [f"量程清洗占比"
                                             f"{n_bad / max(int(wide.notna().sum().sum()), 1):.1%}"
                                             f"(>5%, 疑似链路级异常): {detail}"[:400]]})
    # 数据停滞守卫: 触发时本轮直接跳过(不预测/不落history/不核验), 冻结数据零污染
    problems = stagnation_check(wide, cfg, tags=set(pred.taglist["tag"].astype(str)))
    problems.extend(tail_bad)   # 清洗前的坏值冻结证据(清洗后守卫看不见)
    if problems:
        pred._stale = {"wall": str(pd.Timestamp.now())[:19],
                       "asof": str(wide.index.max())[:19], "problems": problems}
        log_guard(cfg, pred._stale)
        if not quiet:
            print(f"[guard] [!] 数据停滞, 本轮跳过: {'; '.join(problems)}"
                  f" (数据时间 {pred._stale['asof']})")
        return None
    pred._stale = None
    if len(wide) < need // 2:
        print(f"[warn] 历史窗口不足({len(wide)}<{need//2}分钟), 特征退化但继续")
    # 事件触发管道(2026-09-09): afsdk/webapi由侧线程5s喂值; excel/csv等分钟级
    # 数据源(无侧线程)由主循环取数顺带喂8点, 检测粒度=数据分钟
    trig = getattr(pred, "trigger", None)
    if trig is not None and trig.enabled and not trig.side_thread:
        vals = {}
        for t in trig.tags:
            if t in wide.columns:
                s = wide[t].dropna()
                if len(s):
                    vals[t] = float(s.iloc[-1])
        if vals:
            trig.feed(wide.index.max(), vals)
    # 本轮触发原因先取走(predict给pending盖章事件轮标记用; 列值随后挂到res)
    rs = trig.consume() if trig is not None and trig.enabled else []
    pred._round_reasons = [txt for _, txt in rs] or None
    pred.reconcile(wide)
    pred.adapt_weights()
    res = pred.predict(wide)
    if len(res) == 0:
        if not quiet:
            print("[warn] 本轮无有效预测(目标测点缺数)")
        if rs:
            trig.requeue(rs)   # 原因不能随空轮丢失
        return None
    # 每个数据日首次运行时: 写24小时准确率自评 + 生成昨日日报(HTML).
    # 必须在predict之后: 前一日16点班的换班结算是本轮predict()->risk.update()
    # 里才落盘的, 放在predict之前会让该班结算永远赶不上日报(进程重启也不补).
    # 进程重启后 _acc_day 为空: 若昨日日报尚不存在则补生成(幂等, 每天重启的
    # 部署形态也能拿到日报, 不依赖进程恰好跨过午夜)
    day = str(wide.index.max().date())
    if getattr(pred, "_acc_day", None) != day:
        prev_day = getattr(pred, "_acc_day", None)
        if prev_day is None:
            prev_day = str((wide.index.max() - pd.Timedelta(days=1)).date())
            done = (ROOT / cfg["output"]["dir"] / "daily" / f"日报_{prev_day}.html")
            # 半截文件(断电残留)不算已生成: 大小校验防"存在即完成"永久跳过
            done = done.exists() and done.stat().st_size > 200
            if done or not report_daily_has_data(prev_day, cfg):
                prev_day = None    # 已生成过或昨日无数据, 不产出空占位日报
        df = pred.write_accuracy_report()
        if df is not None:
            print(f"[acc] 近24h自评报告已写入 output/accuracy_report.csv")
        try:
            tag_watch_report(cfg)   # 测点取数巡检(吹灰三点教训: 全NaN不再沉默)
        except Exception as e:
            print(f"[watch] 测点巡检失败: {e}")
        if prev_day is not None:
            try:
                import report_daily
                p = report_daily.generate(prev_day, cfg)
                print(f"[daily] 昨日日报已生成: {p}")
            except Exception as e:
                print(f"[daily] 日报生成失败: {e}")
        pred._acc_day = day
    # 操作建议(超温/低温对策): 模型反演量化, 摘要列随predictions.csv留痕
    if pred.advisor.enabled:
        try:
            pred.last_advice = pred.advisor.advise(wide, res)
            res["操作建议"] = [(pred.last_advice.get(str(n)) or {}).get("summary", "")
                               for n in res["目标"]]
            if not quiet:
                for n, a in pred.last_advice.items():
                    if a.get("summary"):
                        print(f"  操作建议[{n}]: {a['summary']}")   # 控制台GBK: 不用emoji
        except Exception as e:
            print(f"[advisor] 建议计算失败: {e}")
    # 触发原因列(2026-09-09 B/C): 事件轮在本轮predictions.csv行上留痕,
    # 日报/accuracy按此列与score_mem的evrel标记对账
    res["触发原因"] = "; ".join(pred._round_reasons or [])
    if append_hist:
        pred.append_history(wide)
    appended = 0
    if write_out:
        appended = pred.write_outputs(res, wide, quiet=quiet)
    # 报警对账底座(2026-09-18): 到期核实每轮做(用wide历史窗); 新报警落档跟
    # predictions.csv同轮(仅持久化轮), 未持久化分钟的报警不产生孤立日志行
    try:
        reconcile_alarms(cfg, wide)
    except Exception as e:
        print(f"[alarm_log] 核实失败: {e}")
    if write_out:
        try:
            log_alarms(cfg, res)
        except Exception as e:
            print(f"[alarm_log] 落档失败: {e}")
    if rs and appended == 0:
        # 本轮行未持久化(同分钟数据细化被去重/UI未到写盘轮): 原因放回队列,
        # 挂到下一个真正落盘的分钟行, 事件不因去重而丢失
        trig.requeue(rs)
    # 状态落盘降频(每10轮): state含数万元组序列化约MB级, 每分钟全量写既慢又磨盘
    pred._round_i = getattr(pred, "_round_i", 0) + 1
    if pred._round_i % 10 == 0:
        pred._save_state()
    return res, wide


def main():
    # 计划任务/服务方式stdout是管道(cp936): 个别不可编码字符不该让整轮打印崩掉
    try:
        sys.stdout.reconfigure(errors="replace")
        sys.stderr.reconfigure(errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="锅炉汽温/汽压 5/10/15分钟实时预测")
    ap.add_argument("--once", action="store_true", help="只运行一轮")
    ap.add_argument("--source", choices=["afsdk", "excel", "csv", "webapi"],
                    help="覆盖config.pi.mode(afsdk=程序直连PI, 推荐且不依赖Excel)")
    ap.add_argument("--excel-file", help="覆盖DataLink工作簿路径")
    ap.add_argument("--csv-file", action="append", help="回放CSV(可多次)")
    ap.add_argument("--realtime", action="store_true", help="CSV按墙钟回放")
    ap.add_argument("--speed", type=float, default=60.0, help="回放倍速(分钟/秒)")
    ap.add_argument("--auto-retrain-days", type=int, default=0,
                    help="自动重训周期天数(0=关; 覆盖config auto_retrain.days; "
                         "配合Windows计划任务即可让无界面模式也享受自动重训+精度触发)")
    ap.add_argument("--auto-retrain-at", default=None, metavar="HH:MM",
                    help="周期重训定时到点(如04:00=每天凌晨四点; 覆盖config "
                         "auto_retrain.at; 不设且config也没有=满days天即触发)")
    args = ap.parse_args()

    cfg = load_cfg()
    if args.source:
        cfg["pi"]["mode"] = args.source
    if args.excel_file:
        cfg["pi"]["excel_file"] = args.excel_file
    if args.csv_file:
        cfg["pi"]["replay_files"] = args.csv_file

    pred = LivePredictor(cfg)
    # 有序清单(而非set): rolling.csv按列追加, 列序必须跨进程稳定
    tagset = list(dict.fromkeys(pred.taglist["tag"].astype(str)))
    source = make_source(cfg, tagset, realtime=args.realtime, speed=args.speed)
    retrainer = AutoRetrainer(cfg, days=args.auto_retrain_days, at=args.auto_retrain_at)
    if retrainer.days > 0 or retrainer.acc_on:
        per = "关" if retrainer.days <= 0 else f"每{retrainer.days}天"
        if retrainer.days > 0 and retrainer.at is not None:
            per += f" {retrainer.at_str}定时"
        print(f"[retrain] 自动重训已启用: 周期{per} + "
              f"精度触发({'开' if retrainer.acc_on else '关'}"
              f"{', 含6h短窗/偏置加速' if retrainer.acc_on else ''})")

    running = True

    def _stop(sig, frm):
        nonlocal running
        running = False
        print("\n收到退出信号, 保存状态...")

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    if (retrainer.days > 0 or retrainer.acc_on) and not args.once:
        # 重训放后台线程: _run的子进程训练要数分钟, 同步调用会让主循环停摆
        # (不预测/不落rolling/报警全盲), 与"预测不停机"承诺矛盾(live_ui同款)
        def _retrain_loop():
            while True:
                try:
                    retrainer.maybe_retrain(pred)
                except Exception as e:
                    print(f"[retrain] 异常: {e}")
                time.sleep(30)
        threading.Thread(target=_retrain_loop, daemon=True).start()

    # 事件触发重算(2026-09-09 B/C): 侧线程5s轮询阀位+AUTO位, 命中即set唤醒事件,
    # 主循环的sleep改为wake.wait —— 阀位阶跃/模式切换后5s内就重算, 不等下一分钟.
    # --once形态没有常驻循环, 侧线程不启动(机制无效, 见部署说明)
    wake = threading.Event()
    if not args.once:
        start_trigger_thread(cfg, pred, wake=wake, running=lambda: running)

    cycle = 0
    while running:
        try:
            run_once(pred, source, cfg)
            if args.once and (retrainer.days > 0 or retrainer.acc_on):
                # --once(外部定时器形态)进程随即退出, 后台线程会被带走: 同步触发
                retrainer.maybe_retrain(pred)
        except StopIteration as e:
            print(str(e)); break
        except FileNotFoundError as e:
            # 首轮即缺文件=配置错误, 快速失败; 运行中的瞬时缺失(excel工作簿
            # 另存/自动保存的重命名窗口被轮询命中)按下轮重试, 不杀死预测服务
            if cycle == 0:
                print(f"[error] {e}"); sys.exit(2)
            print(f"[warn] 文件暂不可读, 下轮重试: {e}")
        except Exception as e:
            print(f"[error] {type(e).__name__}: {e}")
        if args.once:
            break
        cycle += 1
        wake.wait(timeout=cfg["pi"]["poll_sec"])
        wake.clear()
    pred._save_state()


if __name__ == "__main__":
    main()
