# -*- coding: utf-8 -*-
"""2026-09-18越线分类器+报警对账回归测试: 标签/特征/提示状态机/阈值标定/
训练-落盘-加载端到端/alarm_log落档与到期核实.

用法: python test_over_cls.py
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import predict_live as pl
import over_cls as oc

TMP = Path(tempfile.mkdtemp(prefix="sp_ocls_"))
CFG = pl.load_cfg()


def check(name, cond):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}")
    if not cond:
        raise AssertionError(name)


def section(t):
    print(f"\n===== {t} =====")


def ts(minute):
    return pd.Timestamp("2026-09-01 00:00") + pd.Timedelta(minutes=minute)


def synth_wide(minutes=400, seed=7):
    """合成短名宽表: 网格1分钟, 全部SHORT_TAGS列有值."""
    idx = pd.date_range("2026-07-01", periods=minutes, freq="1min")
    rng = np.random.default_rng(seed)
    d = pd.DataFrame(index=idx)
    d["T_main"] = 540 + rng.normal(0, 1.5, minutes)
    d["T_rh"] = 538 + rng.normal(0, 2, minutes)
    d["P"] = 15 + rng.normal(0, .1, minutes)
    d["Pset"] = 15 + rng.normal(0, .05, minutes)
    for c, lo, hi in (("MW", 150, 300), ("coal", 60, 120), ("SHW", 0, 60),
                      ("RHW", 0, 40), ("SSPW", 0, 20), ("F2A", 10, 45),
                      ("F2B", 10, 45), ("O2", 2.8, 4.5), ("FW", 400, 900),
                      ("tilt", 30, 60), ("RH1AEND", 520, 560),
                      ("RH1BEND", 520, 560), ("T_hp", 520, 545),
                      ("T_ip", 510, 540), ("TE35a", 500, 540),
                      ("TE35b", 500, 540)):
        d[c] = rng.uniform(lo, hi, minutes)
    d["FWDEV"] = rng.normal(0, 10, minutes)
    return d


# ---------------------------------------------------------------- 事件与标签
def test_events_labels():
    section("事件提取与标签: 显著判据/断口合并/前15min标记")
    y = pd.Series(540.0, index=pd.date_range("2026-07-01", periods=120, freq="1min"))
    # 事件A: 持续4min(显著, 靠持续) at t=60
    y.iloc[60:64] = 545.1
    # 事件B: 1min尖峰546(显著, 靠峰值) at t=100, 与A间隔>15min
    y.iloc[100] = 546.0
    # 事件C: 1min 545.2(不显著: 峰值<545.5且持续<3)
    y.iloc[20] = 545.2
    evs = oc.find_sig_events(y)
    check("3段越线只提取出2起显著事件", len(evs) == 2)
    lab = oc.build_labels(y, horizon_min=15)
    pos = lab.index[lab]
    base = pd.Timestamp("2026-07-01")
    check("标签只在事件起点前15min", all(
        (base + pd.Timedelta(minutes=60) - pd.Timedelta(minutes=15)) <= p
        < (base + pd.Timedelta(minutes=60)) or
        (base + pd.Timedelta(minutes=100) - pd.Timedelta(minutes=15)) <= p
        < (base + pd.Timedelta(minutes=100)) for p in pos))
    check("正样本数=15+15(两事件前窗, 不含事件内)", int(lab.sum()) == 30)
    # 断口合并: 两段越线间隔<=15min并为一事件
    y2 = pd.Series(540.0, index=y.index)
    y2.iloc[60:62] = 546.0
    y2.iloc[70:72] = 546.0     # 间隔8min -> 并入
    check("间隔8min的越线段合并为一事件", len(oc.find_sig_events(y2)) == 1)


# ---------------------------------------------------------------- 特征
def test_features():
    section("特征: 列齐/差分不跨缺口/窗口不足不抛")
    w = synth_wide(400)
    X = oc.build_cls_features(w, "reheat")
    need = {"T", "T_d5", "T_d10", "T_d15", "T_other", "O2", "O2_min60",
            "O2_d15", "O2_d60", "F2_cur", "F2_ma60", "F2_top_min", "RHW",
            "RHW_d15", "Pdev", "Pdev_min15", "MW", "MW_d15", "MW_d60",
            "coal_d15", "tilt", "RH1_dev", "hour"}
    check("特征列齐", need <= set(X.columns))
    # 精确窗口差分: 位置60的T_d15 = T[60]-T[45]
    check("T_d15精确窗口", abs(X["T_d15"].iloc[60]
          - (w["T_rh"].iloc[60] - w["T_rh"].iloc[45])) < 1e-9)
    # 索引缺口(删10行)后跨洞位置差分=NaN
    w2 = w.drop(w.index[50:60])
    X2 = oc.build_cls_features(w2, "reheat")
    check("跨缺口差分为NaN(不比45min前的值)",
          pd.isna(X2["T_d15"].iloc[60]) or
          abs(X2["T_d15"].iloc[60] - (w2["T_rh"].iloc[60]
                                      - w2["T_rh"].iloc[45])) > 1e-9)
    # 窗口不足(30行<60min滚动): 不抛, O2_min60为NaN或有限
    X3 = oc.build_cls_features(w.tail(30), "reheat")
    check("短窗口不抛", len(X3) == 30)
    # F2触顶持续: 造连续>=50段
    w4 = w.copy()
    w4.loc[w4.index[100:110], ["F2A", "F2B"]] = 55.0
    X4 = oc.build_cls_features(w4, "reheat")
    check("F2触顶持续计数", X4["F2_top_min"].iloc[109] == 10
          and X4["F2_top_min"].iloc[110] == 0)
    check("F2触顶计数封顶30", X4["F2_top_min"].max() <= 30)


# ---------------------------------------------------------------- 提示状态机
def test_hint_state():
    section("提示状态机: 连续2min起段/断开30min并段/超时熄灭")
    st = oc.ClsHintState(0.8)
    t = lambda m: ts(m)
    check("单分钟过阈值不起段", st.step(t(0), 0.9) is False)
    check("连续第2分钟起段", st.step(t(1), 0.9) is True)
    check("回落1min仍在段内(hyst)", st.step(t(2), 0.3) is True)
    check("回落第31min熄灭", st.step(t(33), 0.3) is False)
    st2 = oc.ClsHintState(0.8)
    st2.step(t(0), 0.9)
    st2.step(t(1), 0.9)
    for m in range(2, 10):
        st2.step(t(m), 0.3)
    check("段内回落后再过阈值不重起段(仍on)", st2.step(t(10), 0.9) is True)
    st3 = oc.ClsHintState(0.8)
    check("从未过阈值永远off", all(st3.step(t(m), 0.1) is False
                                    for m in range(10)))
    st4 = oc.ClsHintState(0.8)
    st4.step(t(0), None)
    check("概率缺测按未过阈值", st4.on is False)


# ---------------------------------------------------------------- 阈值标定
def test_calibrate():
    section("阈值标定: 可行解召回/占空比约束/无事件返回None")
    w = synth_wide(4000, seed=3)
    y = w["T_rh"].copy()
    # 植入10起事件(前20min抬升爬坡+过线3min), 间隔充分
    for k in range(10):
        s = 300 + k * 350
        y.iloc[s:s + 20] = np.linspace(535, 545.2, 20)
        y.iloc[s + 20:s + 23] = 545.8
    p = pd.Series(0.0, index=y.index)
    for k in range(10):
        s = 300 + k * 350
        p.iloc[s:s + 25] = np.linspace(0.3, 0.95, 25)   # 爬坡段概率抬升
    thr, st = oc.calibrate_threshold(y, p)
    check("标定出阈值", thr is not None and 0.05 <= thr <= 0.95)
    check("占空比受约束", st["duty"] <= 15.0)
    check("提前量受约束", 1 <= st["lead_med"] <= 60)
    thr0, st0 = oc.calibrate_threshold(pd.Series(540.0, index=y.index), p)
    check("无事件返回None", thr0 is None and st0 is None)


# ---------------------------------------------------------------- 端到端
def test_train_serve():
    section("训练->落盘->OverCls加载->在线prob 端到端")
    w = synth_wide(6000, seed=11)
    # 植入事件让两类都有样本(注意pandas3 CoW: 改Series副本不回写frame, 必须整列赋回)
    y = w["T_rh"].copy()
    for k in range(12):
        s = 200 + k * 450
        y.iloc[s:s + 18] = np.linspace(534, 545.3, 18)
        y.iloc[s + 18:s + 21] = 546.0
    w["T_rh"] = y
    mdir = TMP / "models"
    r = oc.train(w, "reheat", valid_start=w.index[int(len(w) * 0.8)])
    check("训练完成且验证AUC可得", "valid_auc" in r["valid_metrics"])
    oc.save_with_meta(r["booster"], mdir, "reheat", 0.66, 15,
                      r["valid_metrics"])
    check("模型+元数据落盘", (mdir / "over_cls_reheat.txt").exists()
          and "reheat" in json.loads((mdir / "over_cls.json").read_text()))
    cfg2 = {"over_cls": {"enabled": True, "horizon_min": 15,
                         "thresholds": {"reheat": 0.5}},
            "paths": {"models_dir": str(mdir)}}
    ocx = oc.OverCls(cfg2)
    check("enabled且模型加载", ocx.enabled and "reheat" in ocx.models)
    check("阈值被over_cls.json覆盖为0.66", ocx.thr["reheat"] == 0.66)
    # 在线wide用PI tag列名(短名->tag, 模拟predict_live喂进来的原始wide) -> prob
    wide = w.rename(columns=oc.SHORT_TAGS)
    probs = ocx.prob(wide)
    check("prob返回再热概率[0,1]", "reheat" in probs
          and 0.0 <= probs["reheat"] <= 1.0)
    check("主汽温无模型不返回", "main" not in probs)
    # 概率缺列(断链)容忍: 删几个特征源列仍出概率(特征NaN降级)
    wide2 = wide.drop(columns=["01:O2AVE", "01:BNRTDMD"])
    probs2 = ocx.prob(wide2)
    check("部分源列缺失仍降级出概率", "reheat" in probs2)
    cfg3 = {"over_cls": {"enabled": False}, "paths": {"models_dir": str(mdir)}}
    check("enabled=false时停用", oc.OverCls(cfg3).enabled is False)


# ---------------------------------------------------------------- 报警对账
def _mk_alarm_cfg(root):
    cfg = {"output": {"dir": "output"},
           "targets": {"reheat_steam_temp": {
               "name": "再热汽温", "tag": "01:02TE31", "alarm_hi": 545.0}}}
    import copy
    return copy.deepcopy(cfg), root


def test_alarm_log():
    section("alarm_log: 落档去重/到期核实兑现与误报/缺数据")
    root = TMP / "alarm"
    (root / "output").mkdir(parents=True)
    cfg, root = _mk_alarm_cfg(root)
    t0 = pd.Timestamp("2026-09-02 10:00")
    res = pd.DataFrame([{
        "时间": str(t0), "目标": "再热汽温", "tag": "01:02TE31",
        "报警": "5min后超温风险 (预计545.8)", "当前值": 543.2,
        "+5min": 545.8, "+15min": 544.0, "P90(5min)": 546.1}])
    pl.log_alarms(cfg, res, root=root)
    pl.log_alarms(cfg, res, root=root)          # 同分钟同目标去重
    f = root / "output" / "alarm_log.csv"
    df = pd.read_csv(f, encoding="utf-8-sig")
    check("落档1行(重复被去重)", len(df) == 1 and df.at[0, "状态"] == "待核")
    # wide: 报警后15min内实测峰值546(兑现)
    idx = pd.date_range(t0, periods=20, freq="1min")
    wide = pd.DataFrame({"01:02TE31": 543.0}, index=idx)
    wide.loc[t0 + pd.Timedelta(minutes=8), "01:02TE31"] = 546.2
    pl.reconcile_alarms(cfg, wide, root=root)
    df = pd.read_csv(f, encoding="utf-8-sig")
    check("到期核实=已核/兑现", df.at[0, "状态"] == "已核"
          and df.at[0, "越线"] == "是" and df.at[0, "峰值@核实"] == 546.2)
    # 误报路径: 另一条报警后实测始终543
    t1 = pd.Timestamp("2026-09-02 12:00")
    res2 = res.copy()
    res2["时间"] = str(t1)
    pl.log_alarms(cfg, res2, root=root)
    wide2 = pd.DataFrame({"01:02TE31": 543.0},
                         index=pd.date_range(t1, periods=20, freq="1min"))
    pl.reconcile_alarms(cfg, wide2, root=root)
    df = pd.read_csv(f, encoding="utf-8-sig")
    check("未越线行判误报", df.at[1, "越线"] == "否")
    # 未到期不动
    t2 = pd.Timestamp("2026-09-02 14:00")
    res3 = res.copy()
    res3["时间"] = str(t2)
    pl.log_alarms(cfg, res3, root=root)
    pl.reconcile_alarms(cfg, wide2, root=root)   # wide2 max=12:19 < 核实截止
    df = pd.read_csv(f, encoding="utf-8-sig")
    check("未到期保持待核", df.at[2, "状态"] == "待核")


# ---------------------------------------------------------------- 集成
def test_predict_integration():
    section("predict集成: 概率列+提示段(NEWDATA现场rolling尾段)")
    roll = pd.read_csv(r"E:\QWYCNEW\实际数据\NEWDATA\history\rolling.csv",
                       encoding="utf-8-sig")
    roll["ts"] = pd.to_datetime(roll["ts"])
    wide = roll.set_index("ts").sort_index().tail(95).copy()
    pred = pl.LivePredictor(CFG)
    check("分类器已启用", pred.overcls.enabled and pred._cls_hint != {})
    res = pred.predict(wide)
    rh = res[res["目标"] == "再热汽温"]
    check("越线概率列出现(再热)", "越线概率" in rh.columns
          and pd.notna(rh["越线概率"]).any())
    check("概率范围[0,1]", rh["越线概率"].dropna().between(0, 1).all())
    main = res[res["目标"] == "主汽温"]
    check("主汽温概率列同在", pd.notna(main["越线概率"]).any())
    # 连续喂两轮同数据: 不重复step(状态机不因同分钟细化双计)
    st_before = pred._cls_hint["reheat"].streak
    pred.predict(wide)
    check("同分钟重复predict不推进状态机",
          pred._cls_hint["reheat"].streak == st_before)


if __name__ == "__main__":
    test_events_labels()
    test_features()
    test_hint_state()
    test_calibrate()
    test_train_serve()
    test_alarm_log()
    test_predict_integration()
    print("\n全部通过 ✔  (临时目录 %s)" % TMP)
