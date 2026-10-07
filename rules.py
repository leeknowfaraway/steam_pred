# -*- coding: utf-8 -*-
"""汽温考核规则引擎: 把厂内运行部考核口径(2026-09用户提供)转成实时计分与风险预警.

- 计分口径: 汽机侧实测锚点(主汽温01:23TE07; 再热01:23TE11/53A/53B, 超温取最大/低温取最小)
- 超温545~551: 连续>5分钟的运行段每满5分钟0.5分; 当班累计>=20分钟+2分
              (不足20分钟且无连续>5分钟段: 0.5分 — 1分钟采样下"点数"与"分钟"同义, 口径可调)
- 超温551~556: +3分/班; >556: +0.5分/班并标记严重
- 低汽温分级(主:520/510/490, 再热:500/490/470): 按当班最低值取最深一档
- 30分钟内突降65.5℃: 18分/次(事件冷却30分钟防重复计)
- 前瞻: 用预测值(+5/10/15min, 2026-09-07起目标即机侧考核点, 与锚点同侧)预判将进入的考核区间与持续时间
状态: state/assessment.json; 换班(默认0/8/16点)结算并追加 output/shift_assessment.csv
"""
import json
import math
import sys
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

from model_io import write_text_atomic

# frozen(exe)下必须锚定exe目录: 用__file__会解析到_internal, 考核状态与换班
# 结算会被写进_internal\state\(用户看不到, 日报也读不到)
ROOT = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) \
    else Path(__file__).resolve().parent
STATE_FILE = ROOT / "state" / "assessment.json"
SHIFT_LOG = ROOT / "output" / "shift_assessment.csv"


class RiskEngine:
    def __init__(self, cfg):
        self.cfg = cfg.get("assessment", {})
        self.enabled = bool(self.cfg.get("enabled", True))
        self.shift_hours = self.cfg.get("shift_hours", [0, 8, 16])
        self.optimal = self.cfg.get("optimal_band", [541.0, 545.0])
        self.crash = self.cfg.get("crash", {"drop_c": 65.5, "within_min": 30, "pts": 18.0})
        # 结算输出路径: 默认模块级SHIFT_LOG(测试可改写), config output.dir
        # 显式改过则跟随(与predict_live的输出目录一致, 否则日报读不到结算)
        self.shift_log = SHIFT_LOG
        od = (cfg.get("output") or {}).get("dir")
        if od and str(od) != "output":
            self.shift_log = (ROOT / str(od)).resolve() / "shift_assessment.csv"
        # 通道: 目标key -> {anchors, low_tiers, over_bands}
        # (锚点在config对应段配置, 此处仅config缺段时的兜底; 前缀随机号)
        from units import U
        self.channels = {
            "main_steam_temp": self._ch("main_steam", [U(cfg, "23TE07")]),
            "reheat_steam_temp": self._ch("reheat_steam",
                                          [U(cfg, "23TE11"), U(cfg, "23TE53A"),
                                           U(cfg, "23TE53B")]),
        }
        self.st = {k: self._blank() for k in self.channels}
        self._load()

    def _ch(self, name, anchors):
        c = dict(self.cfg.get(name, {}))
        return {"anchors": c.get("anchor_tags", anchors),
                "low_tiers": c.get("low_tiers", []),
                "over": self.cfg.get("over_bands", [])}

    def _blank(self):
        # cum段数跟随over_bands配置长度(写死3会在配置加档时IndexError)
        return {"shift_id": "", "cum": [0] * len(self.cfg.get("over_bands", []) or [1, 2, 3]),
                "runs": [], "cur_band": -1,
                "cur_run": 0, "last_t": None, "shift_min": None, "shift_max": None,
                "crash_last": None, "crash_count": 0, "hist": []}   # hist: [(t分, v)最近30min]

    # ---------------- 持久化 ----------------
    def _load(self):
        if STATE_FILE.exists():
            try:
                d = json.loads(STATE_FILE.read_text(encoding="utf-8"))
                for k, v in d.get("channels", {}).items():
                    if k in self.st:
                        self.st[k].update({kk: vv for kk, vv in v.items()
                                           if kk in self.st[k] and kk != "hist"})
                        self.st[k]["hist"] = [tuple(x) for x in v.get("hist", [])]
            except Exception as e:
                print(f"[assess] 状态加载失败: {e}")

    def save(self):
        # 原子写: 每轮都写, 断电/强杀时截断的json会让下次启动把当班累计/连续段
        # 清零, 换班结算凭据丢失(与live_state.json同款防护)
        STATE_FILE.parent.mkdir(exist_ok=True)
        d = {"channels": {k: {**{kk: (list(vv) if isinstance(vv, tuple) else vv)
                                 for kk, vv in v.items() if kk != "hist"},
                              "hist": [list(x) for x in v["hist"]]}
                          for k, v in self.st.items()}}
        write_text_atomic(STATE_FILE, json.dumps(d, ensure_ascii=False))

    # ---------------- 班次 ----------------
    def _shift_id(self, ts):
        hours = sorted(set(int(x) for x in self.shift_hours)) or [0]
        h = ts.hour
        if h < hours[0]:
            # 班次表不以0点起(如6/14/22)时, 凌晨时段归前一日的最后一班(跨午夜)
            return f"{(ts - pd.Timedelta(days=1)).date()}_{hours[-1]:02d}"
        seg = max(i for i, b in enumerate(hours) if h >= b)
        return f"{ts.date()}_{hours[seg]:02d}"

    def _settle(self, key):
        """换班结算: 当班汇总追加 shift_assessment.csv."""
        s = self.st[key]
        pen, detail = self._penalty(s, self.channels[key])
        # 最长连续与扣分同口径: 仍在进行中的band-0连续段也计入(_penalty算了它)
        all_runs = s["runs"] + ([s["cur_run"]] if s["cur_band"] == 0 and s["cur_run"] else [])
        row = {"班次": s["shift_id"], "目标": {"main_steam_temp": "主汽温",
                                             "reheat_steam_temp": "再热汽温"}[key],
               "超温累计min(545~551)": s["cum"][0],
               "超温累计min(551~556)": s["cum"][1] if len(s["cum"]) > 1 else 0,
               "超温累计min(>556)": s["cum"][2] if len(s["cum"]) > 2 else 0,
               "最长连续min(545~551)": max(all_runs) if all_runs else 0,
               "当班最低℃": s["shift_min"], "当班最高℃": s["shift_max"],
               "拟扣分": pen, "明细": "; ".join(detail)}
        self.shift_log.parent.mkdir(exist_ok=True)
        # 0字节文件(手工建/被截断)也没有表头
        need_header = (not self.shift_log.exists()) or self.shift_log.stat().st_size == 0
        # 追加侧必须utf-8: pandas 2.x下utf-8-sig每次追加都在中段写BOM,
        # 第2次起的"班次"字段被污染后日报前缀过滤失配(BOM仅由首写携带)
        pd.DataFrame([row]).to_csv(self.shift_log, mode="a", header=need_header,
                                   index=False,
                                   encoding="utf-8-sig" if need_header else "utf-8")

    # ---------------- 计分 ----------------
    def _penalty(self, s, ch):
        """按当前计数器计算当班拟扣分与明细."""
        pen, detail = 0.0, []
        # 545~551 连续段: 每满5分钟0.5分(超过5分钟起算)
        for L in s["runs"] + ([s["cur_run"]] if s["cur_band"] == 0 else []):
            if L > 5:
                p = 0.5 * (L // 5)
                pen += p
                detail.append(f"超温545~551连续{L}分钟扣{p:.1f}")
        # 累计20分钟规则("sis取点≥20但不足20min扣0.5"分支在1分钟采样下不可区分, 按字面不启用)
        if s["cum"][0] >= 20:
            pen += 2.0
            detail.append(f"当班累计超温{s['cum'][0]}分钟扣2.0")
        if len(s["cum"]) > 1 and s["cum"][1] > 0:
            pen += 3.0
            detail.append("超温551~556扣3.0")
        if len(s["cum"]) > 2 and s["cum"][2] > 0:
            pen += 0.5
            detail.append("超温>556扣0.5(生产部考核)")
        # 低汽温: 取满足条件的最深一档(480℃同时低于500/490 → 按490档扣3分)
        if s["shift_min"] is not None:
            satisfied = [t for t in ch["low_tiers"] if s["shift_min"] < t["below"]]
            if satisfied:
                hit = min(satisfied, key=lambda x: x["below"])
                pen += hit["pts"]
                detail.append(f"最低{s['shift_min']:.1f}℃低于{hit['below']:.0f}扣{hit['pts']:.1f}")
        # 突降考核
        if s.get("crash_count"):
            cp = round(self.crash["pts"] * s["crash_count"], 1)
            pen += cp
            detail.append(f"30分钟内突降≥{self.crash['drop_c']}℃扣{cp:.1f}({s['crash_count']}次)")
        return round(pen, 1), detail

    # ---------------- 每轮更新 ----------------
    def update(self, key, wide, preds, now, target_tag=None):
        """key: 目标键; wide: 宽表(含锚点); preds: {h:预测值}; now: 数据时间.
        target_tag: 预测目标自身tag(前瞻突降提示的比较基准; 目标与锚点同为
        机侧考核点时同侧可比, 无管道温降偏移).
        返回 {"summary":..., "texts":[...], "penalty":..., "pen_detail":[...]}"""
        if not self.enabled or key not in self.channels:
            return {"summary": "", "texts": [], "penalty": 0.0, "pen_detail": []}
        ch = self.channels[key]
        s = self.st[key]
        sid = self._shift_id(now)
        if s["shift_id"] and sid != s["shift_id"]:
            if sid > s["shift_id"]:
                # 时间前进到新班才结算; 结算后重置(计入进行中段与_penalty同口径)
                self._settle(key)
                s.update(self._blank())
            else:
                # 时间回退跨班(换班边界附近的数据窗口重叠/回放重启): 不结算也
                # 不重置 —— 重置会清掉last_t让回退分钟混进旧班, 前进回来时还会
                # 凭回放尾巴对同一班重复结算+抹掉新班已计分钟. 保留当前班状态,
                # 回退分钟由下方"只处理前进分钟"挡住, 直接返回当前班摘要
                pen0, det0 = self._penalty(s, ch)
                sum0 = [f"当班拟扣{pen0}分({';'.join(det0)})"] if pen0 > 0 else []
                return {"summary": "; ".join(sum0), "texts": [],
                        "penalty": pen0, "pen_detail": det0,
                        "cum": s["cum"], "run_now": s["cur_run"],
                        "run_max": max(s["runs"] + [s["cur_run"]]),
                        "shift_min": s["shift_min"]}
        s["shift_id"] = sid or s["shift_id"]

        # 锚点取值: 超温用最大侧, 低温用最小侧
        vals = [wide[t].get(now, np.nan) for t in ch["anchors"] if t in wide.columns]
        vals = [float(v) for v in vals if np.isfinite(v)]
        t_min = int(now.timestamp() // 60)
        # 只处理前进的分钟: 回放重启/补算把旧分钟再喂一遍时, cum/cur_run/极值
        # 会被重复累计(同班拟扣分翻倍); 历史窗口过滤收紧为[0, within_min]防
        # "未来"的点永久滞留(hi30被数小时后的高点污染→虚假突降)
        if vals and (s["last_t"] is None or t_min > s["last_t"]):
            # 数据空洞超过GAP_MAX分钟: 连续段切断归档(断链期间温度未知, 不能桥接;
            # 缺GAP_MAX分钟及以内仍算连续, 与cum累计口径一致)
            GAP_MAX = 5
            if s["last_t"] is not None and t_min - s["last_t"] > GAP_MAX + 1 \
                    and s["cur_band"] == 0 and s["cur_run"] > 0:
                s["runs"].append(s["cur_run"])
                s["cur_run"] = 0
            v_hi, v_lo = max(vals), min(vals)
            band = -1
            for i, b in enumerate(ch["over"]):
                if v_hi >= b["lo"] and (b.get("hi") is None or v_hi < b["hi"]):
                    band = i
                    break
            if band != s["cur_band"]:
                if s["cur_band"] == 0 and s["cur_run"] > 0:
                    s["runs"].append(s["cur_run"])
                s["cur_band"], s["cur_run"] = band, (1 if band >= 0 else 0)
            elif band >= 0:
                # 缺分钟按连续处理(与cum累计口径一致): 1分钟采样下"连续>5分钟"
                # 的合理近似, 否则偶发丢点会漏扣(实测缺口会把run砍短)
                s["cur_run"] += 1
            if band >= 0 and band < len(s["cum"]):
                s["cum"][band] += 1
            s["shift_min"] = v_lo if s["shift_min"] is None else min(s["shift_min"], v_lo)
            s["shift_max"] = v_hi if s["shift_max"] is None else max(s["shift_max"], v_hi)
            # 突降监测: 30min滚动窗口
            s["hist"].append((t_min, v_lo))
            s["hist"] = [x for x in s["hist"] if 0 <= t_min - x[0] <= self.crash["within_min"]]
            hi30 = max(x[1] for x in s["hist"])
            cooldown = self.crash["within_min"]   # 冷却窗随配置(不再硬编码30)
            if hi30 - v_lo >= self.crash["drop_c"] and \
                    (s["crash_last"] is None or t_min - s["crash_last"] > cooldown):
                s["crash_last"] = t_min
                s["crash_count"] += 1
            s["last_t"] = t_min

        pen, detail = self._penalty(s, ch)
        texts = []
        # 前瞻风险(基于预测值)
        over = ch["over"]
        # 前瞻突降的比较基准: 用预测目标自己的近30min高点(与预测值同侧);
        # 2026-09-07起预测目标即机侧考核点(23TE07/23TE11), 与锚点hist同侧,
        # 此前"炉侧目标vs机侧锚点跨侧管道温降偏移"的问题随目标切换自然消失
        boil_hi30 = None
        if target_tag and target_tag in wide.columns:
            win = wide[target_tag].loc[now - pd.Timedelta(minutes=self.crash["within_min"]):]
            win = win.dropna()
            if len(win):
                boil_hi30 = float(win.max())
        for h, v in sorted((h, v) for h, v in preds.items() if h != "_now"):
            if v is None or not np.isfinite(v):
                continue
            for i, b in enumerate(over):
                if v >= b["lo"] and (b.get("hi") is None or v < b["hi"]):
                    band_txt = f"{b['lo']:.0f}~{over[i+1]['lo']:.0f}" if i + 1 < len(over) \
                        else f">{b['lo']:.0f}"
                    texts.append(f"+{h}min预计{v:.1f}℃进入{band_txt}℃考核区间")
                    break
            # 低汽温前瞻与结算同口径: 取满足条件的最深一档(不是最浅档)
            sat = [t for t in ch["low_tiers"] if v < t["below"]]
            if sat:
                hit = min(sat, key=lambda x: x["below"])
                texts.append(f"+{h}min预计{v:.1f}℃低于{hit['below']:.0f}℃"
                             f"(低汽温考核, 拟扣{hit['pts']:.1f})")
            if boil_hi30 is not None and boil_hi30 - v >= self.crash["drop_c"]:
                texts.append(f"+{h}min较近30min高点回落≥{self.crash['drop_c']}℃(突降考核)")
        # 突降已发生
        if s["crash_last"] is not None and s["last_t"] and \
                t_min - s["crash_last"] <= self.crash["within_min"]:
            texts.append(f"已触发突降考核({self.crash['within_min']}min内降"
                         f"≥{self.crash['drop_c']}℃, 扣{self.crash['pts']:.0f}分)")
        # 最佳运行带提示(非考核, 效率导向): 用锚点侧当前值(再热取最小侧口径;
        # 目标2026-09-07起与锚点同侧, preds['_now']与锚点不再有系统性偏差)
        if vals and over:
            now_anchor = min(vals)
            if now_anchor < self.optimal[0] and all(
                    (v is None or v < over[0]["lo"]) for h, v in preds.items() if h != "_now"):
                texts.append(f"当前{now_anchor:.1f}℃低于最佳运行带"
                             f"{self.optimal[0]:.0f}~{self.optimal[1]:.0f}℃")

        summary = []
        if pen > 0:
            summary.append(f"当班拟扣{pen}分({';'.join(detail)})")
        summary += texts
        return {"summary": "; ".join(summary), "texts": texts,
                "penalty": pen, "pen_detail": detail,
                "cum": s["cum"], "run_now": s["cur_run"],
                "run_max": max(s["runs"] + [s["cur_run"]]), "shift_min": s["shift_min"]}

    def settle_all(self):
        for k in self.st:
            if self.st[k]["shift_id"]:
                self._settle(k)
                self.st[k].update(self._blank())
