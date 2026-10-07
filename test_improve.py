# -*- coding: utf-8 -*-
"""2026-09-07在线精度诊断改进的回归测试: 双口径记分/conformal区间再校准/
精度触发解耦与加速(短窗+偏置)/随包历史数据/负荷分层评估/测点巡检/
recorded训练回填. 全部在临时目录进行, 不污染真实output/history/state.

用法: python test_improve.py
"""
import json
import shutil
import sys
import tempfile
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

import predict_live as pl

TMP = Path(tempfile.mkdtemp(prefix="sp_imp_"))
CFG = pl.load_cfg()


def check(name, cond):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}")
    if not cond:
        raise AssertionError(name)


def section(t):
    print(f"\n===== {t} =====")


# ---------------------------------------------------------------- P0-1 双口径记分
def test_dual_scoring():
    section("记分口径: reconcile记交付/模型双套误差, 报告用交付值")
    pred = pl.LivePredictor(CFG, restore_state=False)
    pred.risk.save = lambda: None
    pred._save_state = lambda: None
    now = pd.Timestamp("2026-09-07 10:00")
    # 交付值541(混合后), 原始模型538, 当前值540, 实测540:
    # 交付误差+1.0 / 模型误差-2.0 / 基线误差0 —— 此前报告只记-2.0(口径缺陷)
    pred.pending = [dict(ts=now - pd.Timedelta(minutes=5), target="main_steam_temp",
                         h=5, pred_model=538.0, pred_blend=541.0, y_now=540.0,
                         target_tag="01:02TE92", p10=539.0, p90=543.0)]
    wide = pd.DataFrame({"01:02TE92": [540.0]}, index=pd.DatetimeIndex([now]))
    pred.reconcile(wide, now=now)
    row = pred.score_mem["main_steam_temp_h5"][-1]
    check("score_mem记8元组(误差3口径+模式/事件轮+预测/实测绝对值, 2026-09-09)",
          len(row) == 8 and
          abs(row[1] - 1.0) < 1e-9 and abs(row[2] + 2.0) < 1e-9
          and abs(row[3]) < 1e-9 and row[4] == "未知" and row[5] == "常规"
          and abs(row[6] - 541.0) < 1e-9 and abs(row[7] - 540.0) < 1e-9)
    check("err_mem(adapt_weights口径)仍用原始模型误差",
          list(pred.err_mem["main_steam_temp_h5"]["m"]) == [-2.0])
    qs = pred.q_mem["main_steam_temp_h5"][-1]
    check("区间conformal得分=实测在区间内为负(max(P10-实测,实测-P90)=-1)",
          abs(qs[1] + 1.0) < 1e-9)
    met = pred.rolling_metrics(24)["main_steam_temp_h5"]
    check("主指标rmse=交付口径1.0", abs(met["rmse"] - 1.0) < 1e-9)
    check("rmse_model=原始模型口径2.0", abs(met["rmse_model"] - 2.0) < 1e-9)
    check("bias=滚动平均交付误差1.0", abs(met["bias"] - 1.0) < 1e-9)
    check("双方均未越545线: 预警数0/漏报0, 无命中%",
          met.get("over_alarm") == 0 and "over_hit_pct" not in met
          and met.get("over_miss") == 0)
    # 自评报告落盘含新列
    cfg = json.loads(json.dumps(CFG))
    cfg["output"]["dir"] = str(TMP / "out_dual")
    pred.cfg = cfg
    df = pred.write_accuracy_report()
    check("accuracy_report含'原始模型RMSE'与'偏置'列",
          {"原始模型RMSE", "偏置"} <= set(df.columns))
    # 2026-09-24 M4: UI主显改报警对账口径, 本三列降为对照并加"(中位口径)"注记
    check("accuracy_report含'超温预警数/超温命中%/超温漏报数(中位口径)'列",
          {"超温预警数(中位口径)", "超温命中%(中位口径)",
           "超温漏报数(中位口径)"} <= set(df.columns))
    r = df[(df["目标"] == "主汽温") & (df["视野min"] == 5)].iloc[0]
    check("报告行RMSE=交付值口径", abs(r["RMSE"] - 1.0) < 1e-9
          and abs(r["原始模型RMSE"] - 2.0) < 1e-9)
    # 实测落区间外: 得分>0(欠宽证据)
    pred.pending = [dict(ts=now - pd.Timedelta(minutes=5), target="main_steam_temp",
                         h=5, pred_model=538.0, pred_blend=541.0, y_now=540.0,
                         target_tag="01:02TE92", p10=539.0, p90=541.0)]
    wide2 = pd.DataFrame({"01:02TE92": [543.0]}, index=pd.DatetimeIndex([now]))
    pred.reconcile(wide2, now=now)
    check("实测超P90 -> 得分+2.0(区间欠宽)",
          abs(pred.q_mem["main_steam_temp_h5"][-1][1] - 2.0) < 1e-9)


def test_legacy_state_conversion():
    section("状态文件: 旧版3元组score_mem自动转6元组(2026-09-09扩维)")
    pred = pl.LivePredictor(CFG, restore_state=False)
    old = pl.STATE_FILE
    pl.STATE_FILE = TMP / "state_legacy" / "live_state.json"
    try:
        pl.STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        due = int(pd.Timestamp("2026-09-07 10:00").timestamp() // 60)
        st = {"updated": "x", "err_mem": {},
              "score_mem": {"main_steam_temp_h5": [[due, -2.0, 0.0],
                                                   [due + 1, -1.0, 0.5]]},
              "q_mem": {"main_steam_temp_h5": [[due, 1.0]]}}
        pl.STATE_FILE.write_text(json.dumps(st), encoding="utf-8")
        pred._load_state()
        rows = list(pred.score_mem["main_steam_temp_h5"])
        check("3元组按模型误差近似交付口径转8元组(模式/事件轮补默认, 预测/实测NaN)",
              all(len(r) == 8 for r in rows) and abs(rows[0][1] + 2.0) < 1e-9
              and rows[0][4] == "未知" and rows[0][5] == "常规"
              and np.isnan(rows[0][6]) and np.isnan(rows[0][7]))
        check("q_mem可恢复", len(pred.q_mem["main_steam_temp_h5"]) == 1)
        met = pred.rolling_metrics(24).get("main_steam_temp_h5", {})
        check("旧状态NaN行不产生超温统计(自然滚动24h后恢复满口径)",
              "over_alarm" not in met)
    finally:
        pl.STATE_FILE = old


# ---------------------------------------------------------------- 超温命中统计
def test_over_alarm_stats():
    section("超温命中: 预测>545的到期样本中实测也>545的比例 + 漏报数")
    pred = pl.LivePredictor(CFG, restore_state=False)
    pred.risk.save = lambda: None
    pred._save_state = lambda: None
    now = pd.Timestamp("2026-09-09 10:00")
    tag = "01:23TE07"   # 机侧主汽温(alarm_hi=545)
    idx = pd.date_range(now - pd.Timedelta(minutes=3), now, freq="1min")
    preds = [546.0, 547.0, 546.5, 544.0]    # 前3条预测越过545, 第4条未越
    actuals = [546.0, 545.5, 544.0, 546.0]  # 第3条误报(实测未越), 第4条漏报
    pred.pending = [dict(ts=t - pd.Timedelta(minutes=5), target="main_steam_temp",
                         h=5, pred_model=p, pred_blend=p, y_now=p,
                         target_tag=tag)
                    for t, p in zip(idx, preds)]
    wide = pd.DataFrame({tag: actuals}, index=idx)
    pred.reconcile(wide, now=now)
    met = pred.rolling_metrics(24)["main_steam_temp_h5"]
    check("预警3条(预测>545的到期样本)", met["over_alarm"] == 3)
    check("命中2条且命中率66.7%(实测也>545)",
          met["over_hit"] == 2 and abs(met["over_hit_pct"] - 66.7) < 0.05)
    check("漏报1条(实测>545而预测未越)", met["over_miss"] == 1)
    # 压力目标(alarm_dev口径, 无alarm_hi)不产出超温统计
    met_p = pred.rolling_metrics(24).get("main_steam_press_h5")
    if met_p:
        check("压力目标无超温字段", "over_alarm" not in met_p)
    # 报告落盘: 新列数值与rolling口径一致
    cfg = json.loads(json.dumps(CFG))
    cfg["output"]["dir"] = str(TMP / "out_over")
    pred.cfg = cfg
    df = pred.write_accuracy_report()
    r = df[(df["目标"] == "主汽温") & (df["视野min"] == 5)].iloc[0]
    check("报告行超温: 预警3/命中66.7%/漏报1(中位口径列)",
          r["超温预警数(中位口径)"] == 3
          and abs(r["超温命中%(中位口径)"] - 66.7) < 0.05
          and r["超温漏报数(中位口径)"] == 1)


# ---------------------------------------------------------------- P2-7 conformal再校准
def test_conformal_widening():
    section("P10/P90: conformal外推只加宽, 样本不足不外推")
    pred = pl.LivePredictor(CFG, restore_state=False)
    pred.risk.save = lambda: None
    pred._save_state = lambda: None
    df = pd.read_csv(pl.ROOT / "../data/data_raw/unit1/u1_xlsx_20260808-20260814.csv",
                     parse_dates=["ts"]).set_index("ts").sort_index()
    wide = df.iloc[-90:]
    r1 = pred.predict(wide)
    name = "main_steam_temp_h5"
    check("基线含区间列", f"P10(5min)" in r1.columns)
    p10_0 = float(r1.loc[r1["目标"] == "主汽温", "P10(5min)"].iloc[0])
    p90_0 = float(r1.loc[r1["目标"] == "主汽温", "P90(5min)"].iloc[0])
    # 样本不足: 不外推
    pred.q_mem[name].extend((i, 1.0) for i in range(100))   # < min_samples=200
    check("样本不足返回None", pred._conformal_qhat(name) is None)
    # 足量得分(全为1.0) -> 单侧外推1.0
    pred.q_mem[name].extend((i, 1.0) for i in range(100, 300))
    qh = pred._conformal_qhat(name)
    check("300个得分全1.0 -> qhat=1.0", qh is not None and abs(qh - 1.0) < 1e-9)
    pred._pred_min = None   # 清缓存, 同一窗口强制重算
    r2 = pred.predict(wide)
    p10_1 = float(r2.loc[r2["目标"] == "主汽温", "P10(5min)"].iloc[0])
    p90_1 = float(r2.loc[r2["目标"] == "主汽温", "P90(5min)"].iloc[0])
    check("P10对称下移1.0/P90上移1.0(只加宽)",
          abs(p10_1 - (p10_0 - 1.0)) < 0.011 and abs(p90_1 - (p90_0 + 1.0)) < 0.011)
    # pending记录的是外推后的交付区间(供到期核验算conformal得分)
    pend = [r for r in pred.pending if r["target"] == "main_steam_temp" and r["h"] == 5]
    check("pending的p10/p90=交付区间值",
          abs(pend[-1]["p90"] - p90_1) < 1e-9 and abs(pend[-1]["p10"] - p10_1) < 1e-9)
    # 配置关闭时不外推
    pred.int_cfg["recalibrate"] = False
    check("recalibrate=False返回None", pred._conformal_qhat(name) is None)
    pred.int_cfg["recalibrate"] = True
    # max_qhat封顶
    pred.q_mem[name].clear()
    pred.q_mem[name].extend((i, 99.0) for i in range(300))
    qh2 = pred._conformal_qhat(name)
    check("外推量被max_qhat封顶", qh2 is not None and abs(qh2 - pred.int_cfg["max_qhat"]) < 1e-9)


# ---------------------------------------------------------------- P0-2 触发解耦
def test_retrainer_decoupled():
    section("AutoRetrainer: 精度触发与days解耦")
    cfg = {"auto_retrain": {"accuracy_trigger": True, "days": 0}}
    r = pl.AutoRetrainer(cfg, days=0)
    check("days=0时精度触发仍开", r.acc_on is True)
    check("days=0+精度触发开 -> status=idle(非off)", r.status == "idle")
    r.set_days(0)
    check("set_days(0)不关精度触发", r.acc_on is True and r.status == "idle")
    r.set_days(2)
    check("set_days(2)周期生效", r.days == 2 and r.status == "idle")
    cfg2 = {"auto_retrain": {"accuracy_trigger": False, "days": 3}}
    r2 = pl.AutoRetrainer(cfg2)
    check("配置显式关精度触发 -> 尊重配置", r2.acc_on is False and r2.status == "idle")
    cfg3 = {"auto_retrain": {"accuracy_trigger": False, "days": 0}}
    r3 = pl.AutoRetrainer(cfg3)
    check("周期关+精度关 -> off", r3.status == "off")
    r4 = pl.AutoRetrainer({"auto_retrain": {"accuracy_trigger": True, "days": 5}},
                          days=1)
    check("命令行days参数优先于config", r4.days == 1)


# ---------------------------------------------------------------- P1-6 短窗+偏置
class _StubPred:
    """rolling_metrics桩: 24h窗尚可, 6h短窗劣化+大偏置(09-06漂移形态)."""

    def __init__(self, bad):
        self.bad = bad

    def rolling_metrics(self, hours):
        if hours == 24:
            return {"main_steam_temp_h15":
                    {"n": 300, "improve_pct": 5.0 if not self.bad else -3.0,
                     "bias": 0.2 if not self.bad else 0.9}}
        return {"main_steam_temp_h15":
                {"n": 200, "improve_pct": -20.0 if self.bad else 8.0,
                 "bias": 2.5 if self.bad else 0.1},
                "main_steam_press_h10":
                {"n": 200, "improve_pct": 6.0, "bias": 0.32 if self.bad else 0.05}}


def test_fast_bias_trigger():
    section("精度触发加速: 6h短窗劣化 + 偏置监控(温度/压力分阈)")
    cfg = {"auto_retrain": {"accuracy_trigger": True, "fast_degrade_hours": 1,
                            "bias_hours": 1, "bias_temp_c": 1.5,
                            "bias_press_mpa": 0.2}}
    r = pl.AutoRetrainer(cfg, days=0)
    # 持续起点预置为2h前: 满足"持续1h"立即触发
    ago = pd.Timestamp.now() - pd.Timedelta(hours=2)
    r._fast_since["main_steam_temp_h15"] = ago
    r._bias_since["main_steam_temp_h15"] = ago
    r._bias_since["main_steam_press_h10"] = ago
    due, why = r._accuracy_due(_StubPred(bad=True))
    check("短窗+偏置双路触发", due and "短窗精度触发" in why and "偏置触发" in why)
    check("偏置触发覆盖温度与压力模型(计数=2)",
          "main_steam_temp_h15" in why and "2个模型" in why)
    # 好转后since清零且不触发
    due2, why2 = r._accuracy_due(_StubPred(bad=False))
    check("指标好转不触发且观察态清零",
          (not due2) and not r._fast_since and not r._bias_since)
    # 未满持续时长 -> 只给观察提示
    r2 = pl.AutoRetrainer(cfg, days=0)
    r2._accuracy_due(_StubPred(bad=True))
    check("未满时长进入观察提示",
          r2.msg.startswith("精度触发(24h劣化)观察中") or "观察中" in r2.msg)
    # acc_on=False全部清零
    r3 = pl.AutoRetrainer({"auto_retrain": {"accuracy_trigger": False}}, days=0)
    r3._fast_since["x"] = ago
    r3._accuracy_due(_StubPred(bad=True))
    check("精度触发关闭时不判定", not r3._fast_since)


# ---------------------------------------------------------------- P1-4 随包历史
def test_discover_data_archives():
    section("train.py: data/目录历史CSV自动纳入")
    import train as tr
    d = TMP / "pkg" / "data"
    d.mkdir(parents=True)
    for f in ("u1_20260101-20260201.csv", "recorded_01_x-y.csv", "other.csv"):
        (d / f).write_text("ts,a\n2026-01-01 00:00:00,1\n", encoding="utf-8")
    got = tr.discover_data_archives(TMP / "pkg")
    names = [Path(p).name for p in got]
    check("只纳入u1_*/recorded_*且排序稳定",
          names == ["u1_20260101-20260201.csv", "recorded_01_x-y.csv"])
    check("无data/目录返回空", tr.discover_data_archives(TMP / "nope") == [])
    check("默认ROOT(开发机, 无data/)返回空", tr.discover_data_archives() == [])


# ---------------------------------------------------------------- P2-9 负荷分层
def test_stratified_metrics():
    section("train.py: GENMW负荷段分层评估")
    import train as tr
    n = 600
    idx = pd.date_range("2026-09-07", periods=n, freq="1min")
    load = np.where(np.arange(n) < 200, 150.0,
                    np.where(np.arange(n) < 400, 200.0, 280.0))
    y = np.full(n, 540.0)
    ypred = np.where(load < 170, 546.0, 540.1)   # 低负荷段系统性过预测6℃
    rows = tr.stratified_metrics(idx, y, ypred, np.full(n, 540.0), load, "m1")
    segs = {r["负荷段"]: r for r in rows}
    check("低负荷/中负荷/高负荷三段(220~260空段跳过)",
          set(segs) == {"0~170MW", "170~220MW", ">260MW"})
    check("低负荷段rmse=6.0(暴露翻车)", abs(segs["0~170MW"]["seg_rmse"] - 6.0) < 1e-9)
    check("中负荷段rmse=0.1(整体均值会掩盖低负荷问题)",
          abs(segs["170~220MW"]["seg_rmse"] - 0.1) < 1e-9)
    r2 = tr.stratified_metrics(idx[:10], y[:10], ypred[:10], y[:10], load[:10], "m2")
    check("各段样本<50全部跳过", r2 == [])


# ---------------------------------------------------------------- P0-3 测点巡检
def test_tag_watch():
    section("测点取数巡检: 全NaN测点进报告(吹灰三点教训)")
    root = TMP / "watch"
    (root / "history").mkdir(parents=True)
    tl = root / CFG["paths"]["taglist"]
    shutil.copyfile(pl.ROOT / CFG["paths"]["taglist"], tl)
    # 死点清理(2026-09-12)后生产清单已无吹灰三点: 测试清单自带该行,
    # 断言不随生产清单演进而失效(巡检的对象是"清单里有但rolling全NaN"的测点)
    with open(tl, "a", encoding="utf-8") as f:
        f.write("01:SBWCKINPROG,吹灰程控(长吹在程),feature,feature,True,P1\n")
    idx = pd.date_range("2026-09-07 00:00", periods=300, freq="1min")
    data = {"01:02TE92": np.full(300, 540.0),       # 目标正常
            "01:SBWCKINPROG": np.full(300, np.nan),  # 吹灰程控: 全NaN
            "01:GENMW": np.linspace(150, 240, 300)}  # 特征正常
    pd.DataFrame(data, index=idx).rename_axis("ts").to_csv(
        root / "history" / "rolling.csv", encoding="utf-8-sig")
    cfg = json.loads(json.dumps(CFG))
    cfg["output"]["dir"] = "output"
    rep = pl.tag_watch_report(cfg, root=root)
    check("巡检报告生成", (root / "output" / "tag_watch_report.csv").exists())
    row = rep[rep["tag"] == "01:SBWCKINPROG"].iloc[0]
    check("全NaN吹灰点判'取不到数'", row["状态"] == "取不到数")
    row_ok = rep[rep["tag"] == "01:GENMW"].iloc[0]
    check("正常测点判'正常'", row_ok["状态"] == "正常")
    # 无rolling时不崩溃
    check("无rolling返回None",
          pl.tag_watch_report(cfg, root=TMP / "watch_empty") is None)


# ---------------------------------------------------------------- P1-5 recorded训练回填
def test_train_backfill():
    section("fetch_pi: --train-backfill按天分块+跨块ffill不断链")
    import fetch_pi as fp
    old_root = fp.ROOT
    fp.ROOT = TMP / "fp"
    fp.ROOT.mkdir(parents=True)
    try:
        tags = pd.DataFrame({"tag": ["A", "B"], "name": ["测点A", "测点B"]})

        def fake_read(src, tags_, start, end, quiet=False):
            """A每5分钟一个事件(密集); B每25分钟(不对齐午夜, 跨天边界靠ffill继承)."""
            out = {}
            for t in tags_:
                step = "25min" if t == "B" else "5min"
                grid = pd.date_range(pd.Timestamp(start).floor(step),
                                     pd.Timestamp(end), freq=step)
                out[t] = pd.Series(
                    [float(ts.value // 60_000_000_000) for ts in grid], index=grid)
            return out

        start, end = pd.Timestamp("2026-09-05 00:00"), pd.Timestamp("2026-09-07 00:00")
        files = fp.train_backfill({}, tags, start, end, src=object(),
                                  read=fake_read, chunk_days=1)
        check("v2按天分块: 每块独立文件落在data/",
              len(files) == 2 and files[0].parent.name == "data"
              and files[0].name == "recorded_01_20260905-20260906.csv"
              and files[1].name == "recorded_01_20260906-20260907.csv")
        df = pd.concat([pd.read_csv(f, encoding="utf-8-sig", parse_dates=["ts"])
                        for f in files])
        df = df.drop_duplicates("ts", keep="last")
        check("2天分钟网格无重复(含首尾端点2881行)",
              len(df) == 2 * 1440 + 1 and not df["ts"].duplicated().any())
        # 跨块ffill连续性: 稀疏B点(25min网格不齐午夜)在00:00行必须由预热窗ffill
        # 继承到"边界前最后一个事件"的值, 而不是NaN(每天开头出现假空洞)
        b = df.set_index("ts")["B"]
        d2000 = b.loc[pd.Timestamp("2026-09-06 00:00")]
        last_ev = b[b.index < pd.Timestamp("2026-09-06 00:00")].dropna().iloc[-1]
        check("跨天边界ffill不断链(B点00:00=边界前最后事件值)",
              not pd.isna(d2000) and abs(float(d2000) - float(last_ev)) < 1e-6)
        import train as tr
        names = [Path(p).name for p in tr.discover_data_archives(fp.ROOT)]
        check("train.py自动发现回填产物", any(n.startswith("recorded_01_") for n in names))
    finally:
        fp.ROOT = old_root


def main():
    try:
        test_dual_scoring()
        test_legacy_state_conversion()
        test_over_alarm_stats()
        test_conformal_widening()
        test_retrainer_decoupled()
        test_fast_bias_trigger()
        test_discover_data_archives()
        test_stratified_metrics()
        test_tag_watch()
        test_train_backfill()
        print("\n===== 全部改进回归测试通过 =====")
    finally:
        shutil.rmtree(TMP, ignore_errors=True)


if __name__ == "__main__":
    main()
