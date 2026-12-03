# -*- coding: utf-8 -*-
"""操作建议模块(2026-09-04): 预测即将超温/低温时给出可执行调整建议与预期收益.

量化方法(双通道, 自动选择):
  1) 模型反演(优先): 特征工程中喷水/煤量等操作量以滞后/差分/滚动统计进入模型.
     把"假设最近h分钟该调整已在位并保持"写入数据窗口尾部, 重建特征重算
     各视野预测(随config horizons, 当前3/5min)(与主预测同口径做persistence混合, 含P90上界), 与不调整
     基线之差 = 该调整的预期收益. 先在上限调整量处探测一次, 响应≥min_effect_c
     才启用(按step从小到大搜拉回目标线的最小调整量), 否则说明模型在该运行点
     对该手段不敏感(稳态工况下模型主要靠目标自相关), 转经验通道.
  2) 经验系数(兜底): c_per_unit=该手段每+1单位(15min口径)的经验降温℃, 配合
     horizon_factor体现见效快慢(+5min部分生效). 初值为热力学/运行估算;
     喷水类斜率用 calibrate_gain.py 的开环事件对齐回归实证校准(再热恒手动=
     天然开环; 过热只取AUTO位=0的手动段), 结果在models/gain_calib.json,
     本模块启动时自动覆盖并标注[实测校准](含样本量与95%CI).
     预期收益=c_per_unit×|Δ|×factor(h), 与模型反演同格式输出, source标注来源.

定性参考: 摆角/SOFA等模板外测点历史全NaN(rolling积累中), 模型增益为0无法反演,
     按advisor.tilt经验系数给参考值, 数据积累重训后自动转为模型量化.

原则: 最小调整量优先, 执行后观察5~10min预测响应再追加; 反演假设其他量不变
     (不含协调控制的反向动作); 建议为辅助决策, 不替代运行规程.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from features import build_features


class Advisor:
    def __init__(self, cfg, pred):
        self.cfg = cfg
        self.pred = pred           # LivePredictor: models/w/taglist热加载后自动更新
        a = cfg.get("advisor") or {}
        self.enabled = bool(a.get("enabled", True))
        self.lead_c = float(a.get("lead_c", 2.0))
        self.margin_c = float(a.get("margin_c", 0.5))
        self.under_c = float(a.get("under_c", 538.0))
        self.min_effect_c = float(a.get("min_effect_c", 0.3))
        hf = a.get("horizon_factor") or {}
        self.hfactor = {int(k): float(v) for k, v in hf.items()}
        self.levers = a.get("levers") or {}
        self.mills_cfg = a.get("mills") or {}
        self.tilt = a.get("tilt") or {}
        self.context_tags = a.get("context_tags") or {}
        band = (cfg.get("assessment") or {}).get("optimal_band") or [541.0, 545.0]
        self.band_lo = float(band[0])
        # 实测增益校准(E, 2026-09-09): calibrate_gain.py的开环事件回归结果
        # (models/gain_calib.json)覆盖对应levers的热力学估算c_per_unit —— 经验
        # 通道的收益数字从此有实证口径, 摘要/脚注标注[实测校准]与样本量
        self.calib = {}
        root = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) \
            else Path(__file__).resolve().parent
        gf = root / "models" / "gain_calib.json"
        try:
            if gf.exists():
                self.calib = json.loads(gf.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"[advisor] 增益校准文件读取失败({gf.name}): {e}")
        for key, c in self.calib.items():
            if key in self.levers and isinstance(c, dict) and c.get("c_per_unit"):
                self.levers[key]["c_per_unit"] = float(c["c_per_unit"])
                self.levers[key]["_gain_calib"] = c

    def _factor(self, h):
        return self.hfactor.get(int(h), 1.0)

    # ------------------------------------------------ 反事实预测(模型通道)
    def _cf(self, wide, key, tcfg, mods):
        """mods={tag:增量}写入最近h分钟(每个视野窗口长度各自一次), 重算预测与P90.

        返回 {h: {"v":预测值, "p90": 上界(区间模型存在时)}}.
        喷水等操作量测点尾部掉点时NaN+增量=NaN, 调整会静默写不进去, 反演
        灵敏度被系统性低估(实测: 尾部4行NaN会把建议量从9推到上限15还标"未达标")
        —— 写入前对tail内该测点用前值填充(只动tail, 不做bfill: 整列补值会改变
        窗口头部特征, 让base(未补值口径)与cf的差值混入补值效应).
        """
        out = {}
        y_now = float(wide[tcfg["tag"]].iloc[-1])
        # 模型四属性快照(与predict同款): 反演在重训热加载的换引用窗口内
        # 分散读取会拿到"新meta+旧模型"混搭(按位置错位喂特征)
        with self.pred._model_lock:
            models, qmodels = self.pred.models, self.pred.qmodels
            wmap = dict(self.pred.w)
            mcols = dict(self.pred.model_cols)
            fc = (self.pred.meta or {}).get("feature_cols")
        for h in self.cfg["horizons"]:
            name = f"{key}_h{h}"
            if name not in models:
                continue
            w2 = wide.copy()
            tail = w2.index[-min(int(h), len(w2)):]
            for tag in mods:
                if tag in w2.columns:
                    filled = w2[tag].ffill()
                    w2.loc[tail, tag] = filled.loc[tail]
            for tag, val in mods.items():
                if tag in w2.columns:
                    w2.loc[tail, tag] = w2.loc[tail, tag] + val
            X = build_features(w2, tcfg["tag"], self.pred.taglist, self.cfg)
            # 混代对齐(2026-09-15): 反演与主预测同口径按各booster自身训练列取数
            # (_mpredict) —— 此前直接predict(xrow)按meta列序喂, 混代目录
            # (main=1353代/meta=1301)下主汽温反演每轮LightGBMError被上层吞掉,
            # 建议面板静默失去模型通道; _align_fc仅保留不一致提示职责
            self.pred._align_fc(X, fc)
            xrow = X.iloc[[-1]]
            pm = self.pred._mpredict(models[name], xrow, name, mcols)
            if pm is None:
                continue
            w = wmap.get(name, 1.0)
            item = {"v": w * pm + (1 - w) * y_now}
            q = qmodels.get(f"{name}_p90")
            if q is not None:
                qp = self.pred._mpredict(q, xrow, f"{name}_p90", mcols)
                if qp is not None:
                    item["p90"] = w * qp + (1 - w) * y_now
            out[int(h)] = item
        return out

    # ------------------------------------------------ 手段解析
    def _spray_lever(self, key):
        for lv in self.levers.values():
            if lv.get("kind") == "spray" and key in (lv.get("targets") or []):
                return lv
        return None

    def _lever_now(self, wide, lever):
        """手段当前值: split(A/B两侧分流量取和) / each(双表计测同一流量取均值)."""
        vals = [float(wide[t].iloc[-1]) for t in lever.get("tags", [])
                if t in wide.columns and np.isfinite(wide[t].iloc[-1])]
        if not vals:
            return None
        if lever.get("share", "split") == "split":
            return float(sum(vals))
        return float(np.mean(vals))

    def _mods_for(self, wide, lever, delta):
        """调整量分配到手段测点. split(A/B两侧分流量)只对"窗口内有数据"的测点
        分摊: 一侧测点整窗无数据时(如再热A侧变送器冻结的先例)ffill也补不出值,
        NaN+per=NaN调整写不进去, 按全部分摊会让实际注入只有Δ/2、反演灵敏度被
        系统性低估, 搜索出的建议量偏大约一倍."""
        tags = list(lever.get("tags", []))
        if not tags:
            return {}
        if lever.get("share", "split") == "split":
            alive = [t for t in tags
                     if t in wide.columns and np.isfinite(wide[t].ffill().iloc[-1])]
            if not alive:
                return {}
            per = delta / len(alive)
            mods = {t: per for t in alive}
        else:
            mods = {t: delta for t in tags}
        for t, f in (lever.get("with_tags") or {}).items():
            mods[t] = delta * float(f)
        return mods

    def _dead_split_tags(self, wide, lever):
        """split手段中窗口内无数据的侧(建议按在用侧口径给出时留痕)."""
        if lever.get("share", "split") != "split":
            return []
        return [t for t in lever.get("tags", [])
                if t not in wide.columns or not np.isfinite(wide[t].ffill().iloc[-1])]

    def _avail_delta(self, wide, lever, direction):
        """该方向上可用的最大|Δ|(受当前值约束, 如减喷水不能减到负)."""
        max_d = float(lever.get("max_delta", 10.0))
        if direction < 0:
            cur = self._lever_now(wide, lever)
            if cur is not None:
                max_d = min(max_d, max(0.0, cur))
        return max_d

    # ------------------------------------------------ 模型通道: 探测+搜索
    def _probe(self, wide, key, tcfg, lever, direction, h_star):
        """在上限调整量处探测一次模型响应, 返回(base-cf)即降温量(欠方向为升温量)."""
        max_d = self._avail_delta(wide, lever, direction)
        step = float(lever.get("step", 1.0))
        if max_d < step:
            return None, None
        d = math.floor(max_d / step) * step * direction
        cf = self._cf(wide, key, tcfg, self._mods_for(wide, lever, d))
        v = cf.get(h_star, {}).get("v")
        return (None, None) if v is None else (d, cf)

    def _search_model(self, wide, key, tcfg, lever, direction, target_v, h_star):
        """模型通道已确认敏感后, 按step从小到大搜最小|Δ|使h_star过target_v."""
        step = float(lever.get("step", 1.0))
        max_d = self._avail_delta(wide, lever, direction)
        last = (0.0, {}, False)
        for k in range(1, int(round(max_d / step)) + 1):
            d = round(k * step, 3) * direction
            cf = self._cf(wide, key, tcfg, self._mods_for(wide, lever, d))
            v = cf.get(h_star, {}).get("v")
            if v is None:
                continue
            last = (d, cf, False)
            if (direction > 0 and v <= target_v) or (direction < 0 and v >= target_v):
                return d, cf, True
        return last

    # ------------------------------------------------ 经验通道: 闭式求解
    def _empirical(self, lever, direction, base, p90, target_v, h_star, over, max_d=None):
        """按经验斜率求最小调整量. 返回(delta, cf字典, reached)或None(无斜率配置)."""
        slope = float(lever.get("c_per_unit", 0.0))
        step = float(lever.get("step", 1.0))
        cap = float(max_d if max_d is not None else lever.get("max_delta", 10.0))
        if slope <= 0 or cap < step:
            return None
        need = (base[h_star] - target_v) if over else (target_v - base[h_star])
        if need <= 0:
            return None
        d_mag = min(cap, math.ceil(need / (slope * self._factor(h_star) * step)) * step)
        effect = {h: slope * d_mag * self._factor(h) for h in base}
        if over:
            cf = {h: base[h] - e for h, e in effect.items()}
            cf90 = {h: p90[h] - e for h, e in effect.items() if h in p90}
        else:
            cf = {h: base[h] + e for h, e in effect.items()}
            cf90 = {h: p90[h] + e for h, e in effect.items() if h in p90}
        reached = effect[h_star] >= need - 1e-6
        out = {h: {"v": cf[h]} for h in cf}
        for h in cf90:
            out[h]["p90"] = cf90[h]
        return round(d_mag * direction, 3), out, bool(reached)

    # ------------------------------------------------ 主入口
    def advise(self, wide, res):
        """每轮预测后调用. 返回 {目标名: {level/trigger/levers/notes/context/summary}}."""
        out = {}
        if not self.enabled:
            return out
        rows = {str(r["目标"]): r for _, r in res.iterrows()} if len(res) else {}
        for key, tcfg in self.cfg["targets"].items():
            if tcfg.get("alarm_hi") is None:
                continue    # 压力目标由协调控制自动调节, 不在建议范围
            r = rows.get(tcfg["name"])
            if r is None:
                continue
            tag = tcfg["tag"]
            if tag not in wide.columns or not np.isfinite(wide[tag].iloc[-1]):
                continue
            hi = float(tcfg["alarm_hi"])
            base, p90 = {}, {}
            for h in self.cfg["horizons"]:
                v, q = r.get(f"+{h}min"), r.get(f"P90({h}min)")
                if v is not None and pd.notna(v):
                    base[int(h)] = float(v)
                if q is not None and pd.notna(q):
                    p90[int(h)] = float(q)
            if not base:
                continue
            item = {"level": "ok", "trigger": "", "lvname": "",
                    "unit": tcfg.get("unit", ""), "hi": hi,
                    "base": {str(h): round(v, 1) for h, v in base.items()},
                    "p90": {str(h): round(v, 1) for h, v in p90.items()},
                    "levers": [], "notes": [], "context": self._context(wide)}
            over_pt = max(base.values())
            over_bnd = max(p90.values()) if p90 else -np.inf
            under_pt = min(base.values())
            if over_pt >= hi - self.lead_c or over_bnd >= hi \
                    or "超温" in str(r.get("报警", "")):
                item["level"], item["lvname"] = "over", "超温对策"
                item["trigger"] = self._trigger_over_text(base, p90, hi)
                self._advise_over(wide, key, tcfg, base, p90, item)
            elif under_pt <= self.under_c:
                item["level"], item["lvname"] = "under", "提温对策"
                item["trigger"] = (f"预测最低{under_pt:.1f}℃≤{self.under_c:.0f}℃"
                                   f"(最佳带下沿{self.band_lo:.0f}℃)")
                self._advise_under(wide, key, tcfg, base, p90, item)
            # 工况征兆联动(2026-09-15阶段2): 状态>=高危时按命中条件给预控建议;
            # 仅高危输出(注意级不刷屏); 文本引用当轮真实命中条件与量值;
            # 预测本身未过线(level=ok)时这些建议是面板上唯一的行动信息,
            # _summary对无lever的ok项会取notes[0]作摘要, predictions.csv可见
            prec = getattr(self.pred, "_precursor", None)
            if prec is not None and prec.get("level") == "高危":
                item["notes"].extend(self._precursor_advice(prec))
            item["summary"] = self._summary(item)
            out[tcfg["name"]] = item
        return out

    @staticmethod
    def _precursor_advice(prec):
        """高危工况征兆命中条件 -> 预控建议文本(条件->建议映射, 引用当轮量值)."""
        v = prec.get("values") or {}
        hits = set(prec.get("hits") or [])
        out = []
        if "c1" in hits and v.get("f2") is not None:
            out.append(f"预控·二级喷水接近满量(当前{v['f2']:.0f}t/h), "
                       f"建议提前压摆角、控煤速")
        if "c1r" in hits and v.get("rhw_d15") is not None:
            out.append(f"预控·再热喷水快速抬升(15min{v['rhw_d15']:+.1f}t/h), "
                       f"宜以摆角为主调节、喷水快速抑制")
        if "c2" in hits and v.get("o2_min60") is not None:
            out.append(f"预控·氧量低于3.2%(60min最低{v['o2_min60']:.1f}%), 建议加风")
        if "c3" in hits and v.get("pdev_min15") is not None:
            out.append(f"预控·机前压力亏欠(15min最低{v['pdev_min15']:+.2f}MPa), "
                       f"燃料追赶段注意汽温抬升")
        if "c4" in hits and v.get("rh1_dev") is not None:
            out.append(f"预控·再热A/B热偏差大(|A-B|={v['rh1_dev']:.0f}℃), "
                       f"检查燃烧配风/吹灰")
        return out

    # ------------------------------------------------ 量化主流程(两通道择一)
    def _quantify(self, wide, key, tcfg, lever, base, p90, target_v, h_star, over):
        """对单个手段出量化建议: 模型探测敏感则反演搜索, 否则经验斜率闭式求解.

        over=True为降温方向(喷水+/煤量-), False为升温方向(喷水-).
        返回(delta, cf, reached, source)或None(手段不可用).
        """
        if lever is None:
            return None
        cur = self._lever_now(wide, lever)
        if cur is None:
            return None
        direction = +1 if (over == ("spray" == lever.get("kind"))) else -1
        # 模型通道: 上限处探测一次
        d, cf_probe = self._probe(wide, key, tcfg, lever, direction, h_star)
        if d is not None and cf_probe.get(h_star):
            eff = (base[h_star] - cf_probe[h_star]["v"]) if over \
                else (cf_probe[h_star]["v"] - base[h_star])
            need = abs(base[h_star] - target_v)
            if eff >= self.min_effect_c and eff >= 0.5 * need:
                d2, cf, ok = self._search_model(
                    wide, key, tcfg, lever, direction, target_v, h_star)
                if cf.get(h_star):
                    return d2, cf, ok, "model"
            elif eff >= self.min_effect_c:
                # 上限仍明显不足(响应<需求一半): 直接按上限给叠加建议, 不做全量扫描
                return d, cf_probe, False, "model"
        # 经验通道
        emp = self._empirical(lever, direction, base, p90, target_v, h_star, over,
                              max_d=self._avail_delta(wide, lever, direction))
        if emp is not None:
            d3, cf3, ok3 = emp
            return d3, cf3, ok3, "empirical"
        return None

    # ------------------------------------------------ 超温对策
    def _advise_over(self, wide, key, tcfg, base, p90, item):
        target_v = item["hi"] - self.margin_c
        h_star = max(base, key=base.get)
        lv = self._spray_lever(key)
        if base[h_star] <= target_v:
            item["notes"].append("点预测未过报警线(区间上界预警), 暂不需定量调整, "
                                 "建议预置喷水裕度并加强监视")
        elif lv is None:
            item["notes"].append("config advisor.levers未配置该目标的喷水手段")
        else:
            q = self._quantify(wide, key, tcfg, lv, base, p90, target_v, h_star, over=True)
            if q is None:
                item["notes"].append("喷水流量测点当前无数据, 无法量化, 请按规程手动增量喷水")
            else:
                d, cf, ok, src = q
                cur = self._lever_now(wide, lv)
                self._push_lever(wide, item, lv, cur, d, cf, base, ok, src)
                if not ok:
                    item["notes"].append(
                        f"{lv.get('name')}开至上限仍不足, 建议叠加火焰中心手段:")
                    self._add_coal(wide, key, tcfg, base, p90, item, target_v, h_star)
        self._add_tilt_note(key, item, down=True)
        if key == "reheat_steam_temp":
            item["notes"].append("再热喷水影响机组热耗(经济性): 宜以摆角为主调节, 喷水作快速抑制手段")

    # ------------------------------------------------ 提温对策
    def _advise_under(self, wide, key, tcfg, base, p90, item):
        target_v = self.band_lo - self.margin_c
        h_star = min(base, key=base.get)
        lv = self._spray_lever(key)
        if lv is not None:
            q = self._quantify(wide, key, tcfg, lv, base, p90, target_v, h_star, over=False)
            if q is not None:
                d, cf, ok, src = q
                cur = self._lever_now(wide, lv)
                self._push_lever(wide, item, lv, cur, d, cf, base, ok, src)
                if not ok:
                    item["notes"].append("喷水全关仍不足, 建议叠加火焰中心手段:")
            else:
                cur = self._lever_now(wide, lv)
                if cur is not None and cur < float(lv.get("step", 1.0)):
                    item["notes"].append("喷水已接近全关, 降喷水无裕度")
                else:
                    item["notes"].append("喷水流量测点当前无数据, 无法量化")
        self._add_tilt_note(key, item, down=False)

    # ------------------------------------------------ 上层磨(火焰中心)量化建议
    def _add_coal(self, wide, key, tcfg, base, p90, item, target_v, h_star):
        lv = self.levers.get("upper_coal")
        if not lv or key not in (lv.get("targets") or []):
            return
        q = self._quantify(wide, key, tcfg, lv, base, p90, target_v, h_star, over=True)
        if q is None:
            return
        d, cf, ok, src = q
        cur = self._lever_now(wide, lv)
        if cur is None:
            return
        self._push_lever(wide, item, lv, cur, d, cf, base, ok, src)
        item["notes"].append("降上层磨=火焰中心下移; 注意总燃料量下降对负荷/汽压的影响, "
                             "必要时下层磨(A/B)等量补偿")

    # ------------------------------------------------ 摆角(经验参考, 模型暂无数据)
    def _add_tilt_note(self, key, item, down):
        slopes = self.tilt.get("down_c_per_pct") or {}
        c = float(slopes.get(key, 0.0))
        pct = float(self.tilt.get("suggest_pct", 3.0))
        verb = "下摆" if down else "上摆"
        txt = f"火焰中心: 摆动燃烧器{verb}约{pct:.0f}%"
        if c > 0:
            txt += f"(经验参考≈{'降' if down else '升'}温{c * pct:.1f}℃, 以本炉试验值为准)"
        txt += "; 摆角测点数据积累重训后, 此项将转为模型量化"
        item["notes"].append(txt)

    def _push_lever(self, wide, item, lv, cur, d, cf, base, ok, src="model"):
        dead = self._dead_split_tags(wide, lv)
        if dead:
            item["notes"].append(
                f"{lv.get('name')}: 测点{'、'.join(dead)}窗口内无数据, "
                f"建议量按在用侧口径给出")
        cal = lv.get("_gain_calib") or {}
        if cal:
            lo, hi = cal.get("ci95") or ("?", "?")
            item["notes"].append(
                f"{lv.get('name')}: 增益已实测校准({str(cal.get('calibrated', ''))[:10]}, "
                f"n={cal.get('n_events', '?')}个开环事件, 95%CI {lo}~{hi})")
        item["levers"].append({
            "name": lv.get("name", "?"), "unit": lv.get("unit", "t/h"),
            "current": round(cur, 1), "delta": round(d, 1),
            "suggest": round(cur + d, 1),
            "cf": {str(h): round(x["v"], 1) for h, x in cf.items()},
            "cf_p90": {str(h): round(x["p90"], 1) for h, x in cf.items() if "p90" in x},
            "effect": {str(h): round(abs(base[h] - x["v"]), 1) for h, x in cf.items()},
            "reached": bool(ok), "source": src, "calibrated": bool(cal)})

    # ------------------------------------------------ 展示辅助
    def _trigger_over_text(self, base, p90, hi):
        parts = []
        for h in sorted(base):
            b, q = base[h], p90.get(h)
            if b >= hi:
                parts.append(f"+{h}min预计{b:.1f}℃过线{hi:.0f}℃")
            elif q is not None and q >= hi:
                parts.append(f"+{h}min 90%上界{q:.1f}℃过线")
            elif b >= hi - self.lead_c:
                parts.append(f"+{h}min预计{b:.1f}℃逼近{hi:.0f}℃")
        return "；".join(parts) if parts else "预测超温"

    def _summary(self, item):
        if item["level"] == "ok":
            return ""
        b = item["base"]
        h_star = max(b, key=b.get) if item["level"] == "over" else min(b, key=b.get)
        if not item["levers"]:
            return item["notes"][0] if item["notes"] else item["trigger"]
        lv = item["levers"][0]
        e = lv["effect"].get(h_star)
        s = (f"{item['lvname']}: {lv['name']} {lv['current']}→{lv['suggest']}"
             f"{lv['unit']}({lv['delta']:+.1f}), 预计+{h_star}min "
             f"{b[h_star]}→{lv['cf'][h_star]}℃")
        if e is not None:
            s += f"({'↓' if item['level'] == 'over' else '↑'}{abs(e):.1f}℃)"
        if lv.get("source") == "empirical":
            s += " [实测校准]" if lv.get("calibrated") else " [经验估算]"
        else:
            s += " [模型反演]"
        return s

    def _context(self, wide):
        ctx = {}
        for label, tag in self.context_tags.items():
            v = None
            if tag in wide.columns and np.isfinite(wide[tag].iloc[-1]):
                v = round(float(wide[tag].iloc[-1]), 1)
            ctx[label] = v
        mills = self._mills_line(wide)
        if mills:
            ctx["磨煤机煤量t/h"] = mills
        return ctx

    def _mills_line(self, wide):
        tagmap = self.mills_cfg.get("tags") or {}
        parts = []
        for m in self.mills_cfg.get("order") or []:
            ts = [t for t in tagmap.get(m, []) if t in wide.columns]
            vs = [float(wide[t].iloc[-1]) for t in ts if np.isfinite(wide[t].iloc[-1])]
            if vs:
                parts.append(f"{m}{np.mean(vs):.1f}")
        return " ".join(parts)
