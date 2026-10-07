# -*- coding: utf-8 -*-
"""2026-09-09 B/C/E/F改动回归测试: 事件触发重算(阀位阶跃/模式切换/防抖四件套/
predictions触发原因列), 喷水增益开环校准(calibrate_gain+advisor接入),
分层评估扩维(score_mem扩维/stratified_metrics/日报新板块).

用法: python test_trigger.py
"""
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

import predict_live as pl

TMP = Path(tempfile.mkdtemp(prefix="sp_trig_"))
CFG = pl.load_cfg()


def check(name, cond):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}")
    if not cond:
        raise AssertionError(name)


def section(t):
    print(f"\n===== {t} =====")


def make_trig(root=None):
    t = pl.RecalcTrigger(CFG, root=root or TMP)
    t._log = lambda *a, **k: None      # 测试不写日志文件
    return t


def ts(minute, sec=0):
    return pd.Timestamp("2026-09-09 10:00") + pd.Timedelta(minutes=minute, seconds=sec)


# ---------------------------------------------------------------- B 阀位阶跃
def test_valve_step():
    section("B 阀位阶跃: 60s前基准/3%阈值/重臂/冷却/同分钟合并")
    t = make_trig()
    t.cooldown_sec = 0.0               # 单独测同分钟合并, 冷却另测
    V = "01:27TCV32I"
    # 前2分钟平稳40%(喂够60s基准)
    for k in range(13):
        r = t.feed(ts(0, 5 * k), {V: 40.0})
    check("平稳段不触发", r == [])
    # 阶跃+5%(40->45): 相对60s前基准40超3%阈值
    fired = t.feed(ts(2, 0), {V: 45.0})
    check("阶跃>3%触发", len(fired) == 1 and "阀位阶跃" in fired[0][1]
          and "过热二级喷水阀" in fired[0][1])
    # 同分钟后续采样(45%保持): 同分钟合并 + 重臂(基准已换成45)
    r = t.feed(ts(2, 5), {V: 45.0})
    check("同分钟后续采样被合并", r == [])
    # 触发原因入队, consume取走
    rs = t.consume()
    check("consume取到原因", len(rs) == 1 and "45%" in rs[0][1])
    check("consume后队列清空", t.consume() == [])
    # 下一分钟: 45%对重臂后基准(45)无阶跃 -> 不触发
    r = t.feed(ts(3, 30), {V: 45.0})
    check("重臂后同值不再触发", r == [])
    # 缓变不触发: 每分钟+1.5%, 60s基准差1.5%<3%
    t2 = make_trig()
    t2.cooldown_sec = 0.0
    fired_any = []
    for m in range(25):
        fired_any += t2.feed(ts(m), {V: 40.0 + 1.5 * m})
    check("缓变1.5%/min不触发(只抓阶跃)", fired_any == [])
    # 冷却/同分钟(注入假墙钟): 单阀由重臂自防60s, 冷却主要防跨阀/AUTO连击
    t3 = make_trig()
    VA, VB = "01:27TCV32I", "01:27TCV30AI"
    t3._wall = lambda: 1000.0
    for k in range(13):
        t3.feed(ts(0, 5 * k), {VA: 30.0, VB: 30.0})
    f1 = t3.feed(ts(2, 0), {VA: 36.0, VB: 30.0})   # A阶跃+6%: 触发
    check("首阶跃触发", len(f1) == 1 and "阀位阶跃" in f1[0][1])
    f2 = t3.feed(ts(2, 10), {VA: 36.0, VB: 38.0})  # 10s后B阶跃+8%: 冷却内被吸收
    check("冷却30s内的跨阀阶跃被吸收(但仍重臂+记日志)", f2 == [])
    t3.feed(ts(2, 20), {VA: 36.0, VB: 38.0})       # B重臂后的中继采样(建基准)
    t3._wall = lambda: 1045.0                      # 45s后: 冷却已过, 墙钟分钟已翻页
    f3 = t3.feed(ts(3, 30), {VA: 36.0, VB: 44.0})  # B对2:20基准38再阶跃+6%
    check("冷却外的新阶跃可触发", len(f3) == 1 and "再热喷水阀A" in f3[0][1])
    # 同分钟合并: 冷却置0时, 同墙钟分钟的第二个可检测事件(AUTO边沿)仍被合并
    t4 = make_trig()
    t4.cooldown_sec = 0.0
    S2, S1 = "01:SH2VAUTO", "01:SH1VAUTO"
    t4._wall = lambda: 2000.0
    t4.feed(ts(0), {S2: 0.0, S1: 0.0})
    a = t4.feed(ts(5), {S2: 1.0, S1: 0.0})
    b = t4.feed(ts(6), {S2: 1.0, S1: 1.0})         # 另一AUTO位跳变: 同墙钟分钟
    check("同分钟第二个独立事件被合并", len(a) == 1 and b == [])
    t4._wall = lambda: 2061.0
    c = t4.feed(ts(7), {S2: 0.0, S1: 1.0})         # 分钟翻页后可再触发
    check("墙钟分钟翻页后解除合并", len(c) == 1 and "退自动" in c[0][1])


# ---------------------------------------------------------------- C 模式切换
def test_auto_edge():
    section("C 模式切换: AUTO位0<->1立即触发, mode_of分桶")
    t = make_trig()
    t.cooldown_sec = 0.0
    W = [2000.0]
    t._wall = lambda: W[0]            # 注入墙钟: 数据时间跳几十分钟, 墙钟只走毫秒
    A = "01:SH2VAUTO"
    check("无AUTO数据时模式=未知", t.mode_of("main_steam_temp") == "未知")
    t.feed(ts(0), {A: 0.0})
    check("已知手动位 -> 手动", t.mode_of("main_steam_temp") == "手动")
    fired = t.feed(ts(5), {A: 1.0})
    check("0->1跳变立即触发", len(fired) == 1 and "投自动" in fired[0][1])
    check("切换后落入切换后分桶", t.mode_of("main_steam_temp") == "切换后30min")
    check("切换时刻算切换后", t.mode_of("main_steam_temp", ts(5)) == "切换后30min")
    check("30min后回到自动", t.mode_of("main_steam_temp", ts(36)) == "自动")
    W[0] += 61                          # 墙钟翻分钟+过冷却
    fired = t.feed(ts(40), {A: 0.0})
    check("1->0跳变触发(退自动)", len(fired) == 1 and "退自动" in fired[0][1])
    check("退自动后30min内仍是切换后桶", t.mode_of("main_steam_temp", ts(50)) == "切换后30min")
    check("退自动30min后回手动", t.mode_of("main_steam_temp", ts(80)) == "手动")
    W[0] += 61
    # 抖动不触发: 0->0.4->0(阈值为0.5二值化)
    r = t.feed(ts(90), {A: 0.4})
    check("0.4不过0.5阈值不触发", r == [])
    # 再热AUTO位独立分桶
    R = "01:RH1AAUTO"
    W[0] += 61
    t.feed(ts(100), {R: 0.0})
    check("再热目标独立判手动", t.mode_of("reheat_steam_temp") == "手动")


# ---------------------------------------------------------------- run_once集成
def test_run_once_integration():
    section("run_once: 触发原因列/事件轮盖章/未持久化放回/excel形态主循环喂值")
    import yaml
    cfg = json.loads(json.dumps(CFG, ensure_ascii=False))   # deep copy
    cfg["pi"]["mode"] = "csv"
    # 只监视合成阶跃的27TCV32I, 清掉其余阀位与AUTO位: 回放数据里31I/30BI的
    # 天然分钟级抖动(>3%/min)会在全速回放中抢占冷却/同墙钟分钟槽, 把合成阶跃
    # "被防抖吸收" —— 事件机制本身由上面单元级用例覆盖, 这里只测"主循环喂值
    # ->触发->原因落predictions.csv"链路, 需要确定性
    cfg["trigger"]["valve_tags"] = [CFG["trigger"]["valve_tags"][0]]
    cfg["trigger"]["auto_tags"] = []
    cfg["output"]["dir"] = str(TMP / "out_int")
    outdir = TMP / "out_int"
    outdir.mkdir(parents=True, exist_ok=True)
    hist = TMP / "hist_int"
    hist.mkdir(exist_ok=True)
    src_csv = hist / "replay.csv"

    # 构造回放CSV: 200分钟, 阀位平稳40% -> 第140分钟阶跃到48%.
    # 2026-09-15: 行数从130加到200 —— hist_window_min 60→90后回放窗口=120,
    # CsvReplaySource起点pos=window, 旧夹具的阶跃行(100)已在首窗内, 跳变
    # 从未被逐轮喂给触发器(生产窗口逐分钟滑动无此问题, 纯回放几何问题)
    df = pd.read_csv(pl.ROOT / "../data/data_raw/unit1/u1_xlsx_20260808-20260814.csv",
                     parse_dates=["ts"]).set_index("ts").sort_index()
    wide0 = df.iloc[:200].copy()
    n = len(wide0)
    wide0["01:27TCV32I"] = np.where(np.arange(n) < 140, 40.0, 48.0)
    wide0.index = pd.date_range("2026-09-09 08:00", periods=n, freq="1min")
    wide0.index.name = "ts"
    wide0.to_csv(src_csv, encoding="utf-8-sig")
    cfg["pi"]["replay_files"] = [str(src_csv)]

    old_hist, old_state = pl.HIST_FILE, pl.STATE_FILE
    pl.HIST_FILE = hist / "rolling.csv"
    pl.STATE_FILE = hist / "live_state.json"
    try:
        pred = pl.LivePredictor(cfg)
        pred.risk.save = lambda: None
        pred._save_state = lambda: None
        from pi_source import make_source
        tagset = list(dict.fromkeys(pred.taglist["tag"].astype(str)))
        source = make_source(cfg, tagset)
        check("csv回放形态无侧线程(主循环喂值)", pred.trigger.side_thread is False)
        # 第1轮: 常规轮
        out = pl.run_once(pred, source, cfg, quiet=True)
        check("常规轮跑通且有触发原因列(空)", out is not None
              and "触发原因" in out[0].columns and (out[0]["触发原因"] == "").all())
        reasons_seen = []
        for _ in range(n):     # 跑完回放(StopIteration结束)
            try:
                out = pl.run_once(pred, source, cfg, quiet=True)
                if out is not None and (out[0]["触发原因"].fillna("") != "").any():
                    reasons_seen.append(out[0]["触发原因"].iloc[0])
            except StopIteration:
                break
        check("阀位40->48阶跃被主循环喂值捕获, 原因落predictions.csv",
              any("阀位阶跃" in r and "48%" in r for r in reasons_seen))
        pcsv = pd.read_csv(outdir / "predictions.csv", dtype=str, encoding="utf-8-sig")
        ev = pcsv[pcsv["触发原因"].fillna("") != ""]
        check("predictions.csv触发原因列留痕", len(ev) > 0
              and ev["触发原因"].str.contains("阀位阶跃").all())
        # 事件轮的pending已盖章: score_mem里应有evrel=事件的到期样本
        has_ev = any(r[5] == "事件" for m in pred.score_mem.values() for r in m)
        check("score_mem含事件轮标记", has_ev)
        check("trigger_log.csv已写事件", (outdir / "trigger_log.csv").exists())
    finally:
        pl.HIST_FILE, pl.STATE_FILE = old_hist, old_state


# ---------------------------------------------------------------- F 分层评估
def test_stratified():
    section("F 分层评估: score_mem扩维/stratified_metrics分桶/报告落盘")
    # restore_state=False: 开发机真实state残留会污染分桶断言(2026-09-24)
    pred = pl.LivePredictor(CFG, restore_state=False)
    pred.risk.save = lambda: None
    pred._save_state = lambda: None
    now = pd.Timestamp("2026-09-09 10:00")
    name = "main_steam_temp_h5"
    for i, (mode, evrel) in enumerate([("自动", "常规")] * 12 +
                                      [("手动", "常规")] * 12 +
                                      [("切换后30min", "事件")] * 12 +
                                      [("自动", "事件")] * 12):
        due = now + pd.Timedelta(minutes=i)
        pred.score_mem[name].append(
            (int(due.timestamp() // 60), 1.0 if i % 2 else -1.0, 2.0, 1.0,
             mode, evrel))
    rows = pred.stratified_metrics(24, min_n=10)
    check("分层行含模式与触发两个维度",
          {r["维度"] for r in rows} == {"模式", "触发"})
    modes = {r["分桶"]: r for r in rows if r["维度"] == "模式"}
    check("模式分桶=自动/手动/切换后30min",
          set(modes) == {"自动", "手动", "切换后30min"} and
          modes["自动"]["样本数"] == 24 and modes["手动"]["样本数"] == 12
          and modes["切换后30min"]["样本数"] == 12)
    evr = {r["分桶"]: r for r in rows if r["维度"] == "触发"}
    check("触发分桶=事件/常规, 事件轮12+12样本",
          set(evr) == {"事件", "常规"} and evr["事件"]["样本数"] == 24
          and evr["常规"]["样本数"] == 24)
    # 落盘
    import json as _j
    cfg = _j.loads(_j.dumps(CFG))
    cfg["output"]["dir"] = str(TMP / "out_strat")
    pred.cfg = cfg
    pred.write_accuracy_report()
    f = TMP / "out_strat" / "accuracy_stratified.csv"
    check("accuracy_stratified.csv落盘", f.exists())
    d = pd.read_csv(f, encoding="utf-8-sig")
    check("分层文件维度/分桶/样本数列齐全",
          {"维度", "分桶", "样本数", "RMSE", "优于基线%"} <= set(d.columns))


# ---------------------------------------------------------------- E 校准
def test_calibrate():
    section("E 喷水增益校准: 合成数据事件对齐回归 + advisor标注")
    import calibrate_gain as cg
    rng = np.random.default_rng(7)
    n = 12 * 360                      # 12小时, 事件间隔1h
    idx = pd.date_range("2026-01-01", periods=n, freq="1min")
    true_c = 0.45
    t0s = [k * 360 + 120 for k in range(11)]
    dlevels = [rng.uniform(3.0, 6.0) * (1 if j % 2 == 0 else -1)
               for j in range(len(t0s))]
    flow = np.empty(n)
    temp = np.empty(n)
    bounds = [0] + t0s + [n]
    Lf = [2.0]
    Lt = [537.0]
    for d in dlevels:
        Lf.append(Lf[-1] + d)
        Lt.append(Lt[-1] - true_c * d)
    for j, (s, e) in enumerate(zip(bounds[:-1], bounds[1:])):
        flow[s:e] = Lf[j]
        temp[s:e] = Lt[j]
        if j >= 1:                     # 段首=事件时刻: 流量3min过渡, 温度2~8min响应
            d = dlevels[j - 1]
            for i in range(s, min(s + 3, e)):
                flow[i] = Lf[j - 1] + d * (i - s + 1) / 3.0
            for i in range(s + 2, min(s + 8, e)):
                temp[i] = Lt[j - 1] - true_c * d * min(1.0, (i - s - 1) / 6.0)
    flow += rng.normal(0, 0.05, n)
    temp += rng.normal(0, 0.03, n)
    df = pd.DataFrame({"01:27FT44B": flow, "01:23TE11": temp,
                       "01:GENMW": 200.0 + rng.normal(0, 0.5, n)}, index=idx)
    df.index.name = "ts"
    events = cg.detect_events(pd.Series(flow, index=idx), min_step=2.0)
    check(f"合成阶跃被检出(>=9/11): n={len(events)}", len(events) >= 9)
    rows, dropped = cg.event_response(df, events, "01:23TE11", auto_tags=None)
    check(f"干净样本充足(>=8): n={0 if rows is None else len(rows)}",
          rows is not None and len(rows) >= 8)
    fit = cg.fit_gain(rows, min_events=8)
    check("拟合出正增益", fit is not None and fit[0] > 0)
    c, lo, hi, n_ev, ols = fit
    check(f"增益接近真值0.45(得{c:.3f})", abs(c - true_c) < 0.02)
    check("置信区间窄且贴近真值", hi - lo < 0.05 and hi >= true_c - 0.02)

    # advisor标注: 校准信息入notes/lever标记/摘要[实测校准]
    from advisor import Advisor
    adv = Advisor(CFG, None)
    lv = dict(adv.levers["reheat_spray"])
    lv["_gain_calib"] = {"c_per_unit": 0.42, "ci95": [0.31, 0.56], "n_events": 37,
                         "calibrated": "2026-09-09 12:00"}
    item = {"level": "over", "lvname": "超温对策",
            "trigger": "测试", "notes": [], "levers": [],
            "base": {"5": 546.0, "10": 546.5, "15": 547.0}}
    base = {5: 546.0, 10: 546.5, 15: 547.0}
    cf = {h: {"v": base[h] - 0.42 * 5, "p90": base[h]} for h in base}
    adv._push_lever(pd.DataFrame(), item, lv, cur=4.0, d=5.0, cf=cf,
                    base=base, ok=True, src="empirical")
    check("校准信息入notes(样本量/CI)", any("实测校准" in str(x) and "n=37" in str(x)
                                        for x in item["notes"]))
    check("lever带calibrated标记", item["levers"][0]["calibrated"] is True)
    s = adv._summary({"level": "over", "lvname": "超温对策",
                      "base": {"15": 547.0}, "levers": item["levers"],
                      "notes": []})
    check("摘要标注[实测校准]", "[实测校准]" in s)
    s2 = adv._summary({"level": "over", "lvname": "超温对策",
                       "base": {"15": 547.0},
                       "levers": [dict(item["levers"][0], calibrated=False)],
                       "notes": []})
    check("未校准仍标[经验估算]", "[经验估算]" in s2)


# ---------------------------------------------------------------- 日报
def test_daily_report():
    section("日报: 分层精度/事件触发板块")
    import report_daily as rd
    outdir = TMP / "out_daily"
    outdir.mkdir(parents=True, exist_ok=True)
    cfg = {"output": {"dir": str(outdir)}}
    pd.DataFrame([{"目标": "主汽温", "视野min": 15, "维度": "模式", "分桶": "自动",
                   "样本数": 88, "RMSE": 1.2, "MAE": 0.9, "偏置": 0.1,
                   "优于基线%": 12.0, "命中率%": 91.0}]).to_csv(
        outdir / "accuracy_stratified.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([{"墙钟时间": "2026-09-09 10:02:00", "数据时间": "2026-09-09 10:02:00",
                   "类型": "阀位阶跃", "tag": "01:27TCV32I", "名称": "过热二级喷水阀",
                   "从": "40.0%", "到": "48.0%", "结果": "触发重算"},
                  {"墙钟时间": "2026-09-09 10:02:20", "数据时间": "2026-09-09 10:02:20",
                   "类型": "模式切换", "tag": "01:SH2VAUTO", "名称": "过热二级减温",
                   "从": "<=0.5", "到": ">0.5", "结果": "被防抖吸收"}]).to_csv(
        outdir / "trigger_log.csv", index=False, encoding="utf-8-sig")
    # _outdir走ROOT/output兜底, 传cfg显式dir
    old_root = rd.ROOT
    try:
        rd.ROOT = TMP
        p = rd.generate("2026-09-09", cfg)
        html = p.read_text(encoding="utf-8")
        check("日报含分层精度板块", "分层精度" in html and "切换后30min" in html)
        check("日报含事件触发板块与吸收事件", "事件触发记录" in html
              and "被防抖吸收" in html and "事件触发重算" in html)
    finally:
        rd.ROOT = old_root


if __name__ == "__main__":
    try:
        test_valve_step()
        test_auto_edge()
        test_run_once_integration()
        test_stratified()
        test_calibrate()
        test_daily_report()
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    print("\n全部通过.")
