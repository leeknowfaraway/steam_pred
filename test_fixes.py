# -*- coding: utf-8 -*-
"""2026-09-05对抗性审查修复的回归测试: rolling追加/输出对齐/考核规则/AutoRetrainer
异常恢复/取数边界. 全部在临时目录进行, 不污染真实output/history/state.

用法: python test_fixes.py
"""
import json
import shutil
import subprocess as real_subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import predict_live as pl
import rules
import report_daily

TMP = Path(tempfile.mkdtemp(prefix="sp_fix_"))
CFG = pl.load_cfg()


def check(name, cond):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}")
    if not cond:
        raise AssertionError(name)


def section(t):
    print(f"\n===== {t} =====")


# ---------------------------------------------------------------- rolling追加
def test_append_history():
    section("rolling.csv追加: 快路径/缺口回补/列变更重对齐+规范化")
    pred = pl.LivePredictor(CFG)
    hist = TMP / "rolling.csv"
    pl.HIST_FILE = hist
    tags = ["01:02TE92", "01:MSPRS", "01:GENMW"]
    idx = pd.date_range("2026-09-05 10:00", periods=10, freq="1min")
    wide = pd.DataFrame({t: np.arange(10.0) for t in tags}, index=idx)
    wide.index.name = "ts"
    pred.append_history(wide)
    check("首写10行", len(pd.read_csv(hist)) == 10)

    # 缺口回补: 文件尾10:09, 窗口重新给到10:05~10:14(中间停了4分钟)
    idx2 = pd.date_range("2026-09-05 10:05", periods=10, freq="1min")
    wide2 = pd.DataFrame({t: np.arange(10.0, 20.0) for t in tags}, index=idx2)
    wide2.index.name = "ts"
    pred.append_history(wide2)
    df = pd.read_csv(hist)
    check("缺口回补(10:10~10:14共5行新数据)", len(df) == 15)

    # 列变更: 加一列(且乱序传入) → 重对齐+列序规范化为taglist顺序
    idx3 = pd.date_range("2026-09-05 10:15", periods=3, freq="1min")
    wide3 = pd.DataFrame({"ZZ_EXTRA": [1.0] * 3, **{t: [1.0] * 3 for t in tags}},
                         index=idx3)
    wide3 = wide3[["ZZ_EXTRA"] + tags]
    wide3.index.name = "ts"
    pred.append_history(wide3)
    df = pd.read_csv(hist, nrows=0)
    cols = list(df.columns)
    canon = ["ts"] + [str(t) for t in pred.taglist["tag"].astype(str) if t in cols]
    extras = [c for c in cols if c not in canon]
    check(f"重对齐列序规范化(taglist序+额外列末尾, extras={extras})",
          cols == canon + extras and extras == ["ZZ_EXTRA"])
    # 规范化后再追加同列集(乱序传入) → 走快路径(无重对齐打印, 行数线性增长)
    import io
    import contextlib
    wide4 = pd.DataFrame({"ZZ_EXTRA": [1.0] * 3, **{t: [1.0] * 3 for t in tags}},
                         index=pd.date_range("2026-09-05 10:18", periods=3, freq="1min"))
    wide4 = wide4[["ZZ_EXTRA"] + tags]
    wide4.index.name = "ts"
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        pred.append_history(wide4)
    check("规范化后恢复快路径追加(无重对齐打印)",
          len(pd.read_csv(hist)) == 21 and "重对齐" not in buf.getvalue())
    # 时间格式: 午夜行必须显式带秒
    idx5 = pd.date_range("2026-09-06 00:00", periods=2, freq="1min")
    wide5 = pd.DataFrame({"ZZ_EXTRA": [1.0, 2.0], **{t: [1.0, 2.0] for t in tags}},
                         index=idx5)
    wide5 = wide5[["ZZ_EXTRA"] + tags]
    wide5.index.name = "ts"
    pred.append_history(wide5)
    txt = hist.read_text(encoding="utf-8-sig")
    check("午夜时间戳显式带秒", "2026-09-06 00:00:00" in txt)
    rr = pd.read_csv(hist)
    ts = pd.to_datetime(rr["ts"], format="mixed")
    check("混存格式可解析且无重复", ts.notna().all() and not ts.duplicated().any())


# ---------------------------------------------------------------- 预测输出
def test_write_outputs():
    section("predictions.csv: 快路径追加/列变更原子重对齐")
    pred = pl.LivePredictor(CFG)
    outdir = TMP / "output"
    cfg = json.loads(json.dumps(CFG))  # 深拷贝(dict-only内容)
    cfg["output"]["dir"] = str(outdir)
    cfg["output"]["csv"] = "predictions.csv"
    cfg["output"]["excel"] = "预测结果.xlsx"
    rows = []
    for m in range(3):
        t = pd.Timestamp("2026-09-05 10:00") + pd.Timedelta(minutes=m)
        rows.append({"时间": str(t), "目标": "主汽温", "tag": "01:02TE92",
                     "当前值": 540.0, "单位": "C", "+5min": 540.1, "报警": ""})
    res = pd.DataFrame(rows)
    wide = pd.DataFrame({"01:02TE92": [540.0] * 5},
                        index=pd.date_range("2026-09-05 09:56", periods=5, freq="1min"))
    pred.cfg = cfg
    pred.write_outputs(res, wide, quiet=True)
    csv = outdir / "predictions.csv"
    check("首写3行", len(pd.read_csv(csv)) == 3)
    # 同列追加(重复时间被去重)
    pred.write_outputs(res, wide, quiet=True)
    check("重复时间不重复追加", len(pd.read_csv(csv)) == 3)
    # 列变更: 加"操作建议"列 → 重对齐合并(同时间同目标去重)
    res2 = res.copy()
    res2["操作建议"] = "test"
    res2["时间"] = [str(pd.Timestamp("2026-09-05 10:03"))] * 3
    pred.write_outputs(res2, wide, quiet=True)
    df = pd.read_csv(csv)
    check("列变更重对齐(union列+新时间去重后4行)",
          len(df) == 4 and "操作建议" in df.columns)
    check("无.tmp残留", not list(outdir.glob("*.tmp")))


# ---------------------------------------------------------------- 考核规则
def make_engine():
    rules.STATE_FILE = TMP / "assessment.json"
    rules.SHIFT_LOG = TMP / "shift_assessment.csv"
    return rules.RiskEngine(CFG)


def wide_at(times, temp=540.0, anchors=("01:23TE07",)):
    df = pd.DataFrame({a: temp for a in anchors},
                      index=pd.DatetimeIndex(times))
    df["01:02TE92"] = temp
    return df


def test_rules_settle_ongoing_run():
    section("考核: 换班结算计入仍在进行的连续段")
    eng = make_engine()
    key = "main_steam_temp"
    # 07:50~07:59 连续10分钟超温, 08:00翻转 → 结算行最长连续=10(与扣分一致)
    times = pd.date_range("2026-09-05 07:50", periods=11, freq="1min")
    for i, t in enumerate(times):
        temp = 546.0 if t.hour < 8 else 540.0
        eng.update(key, wide_at([t], temp), {5: temp, "_now": temp}, t,
                   target_tag="01:02TE92")
    log = pd.read_csv(rules.SHIFT_LOG)
    check("结算行最长连续=10", log["最长连续min(545~551)"].iloc[0] == 10)
    check("连续10分钟扣1.0分", log["拟扣分"].iloc[0] == 1.0)


def test_rules_gap_continuity():
    section("考核: 超温带内缺1分钟仍算连续(与累计口径一致)")
    eng = make_engine()
    key = "main_steam_temp"
    times = list(pd.date_range("2026-09-05 10:00", periods=6, freq="1min")) \
        + list(pd.date_range("2026-09-05 10:07", periods=4, freq="1min"))
    for t in times:
        eng.update(key, wide_at([t], 546.0), {5: 546.0, "_now": 546.0}, t,
                   target_tag="01:02TE92")
    s = eng.st[key]
    check("缺1分钟run=10(不砍段不漏计)", s["cur_run"] == 10 and s["cum"][0] == 10)


def test_rules_deepest_low_tier():
    section("考核: 前瞻低汽温取最深档并带扣分")
    eng = make_engine()
    key = "main_steam_temp"
    t = pd.Timestamp("2026-09-05 10:00")
    info = eng.update(key, wide_at([t], 540.0), {5: 485.0, "_now": 540.0}, t,
                      target_tag="01:02TE92")
    check("485℃提示490档扣12分(非520档)",
          any("低于490℃(低汽温考核, 拟扣12.0)" in x for x in info["texts"]))


def test_rules_backward_no_settle():
    section("考核: 时间回退跨班不重复结算")
    eng = make_engine()
    key = "main_steam_temp"
    t = pd.Timestamp("2026-09-05 08:00")
    eng.update(key, wide_at([t]), {5: 540.0, "_now": 540.0}, t, target_tag="01:02TE92")
    n0 = len(pd.read_csv(rules.SHIFT_LOG)) if rules.SHIFT_LOG.exists() else 0
    t2 = pd.Timestamp("2026-09-05 06:00")   # 回退到更早班次
    eng.update(key, wide_at([t2]), {5: 540.0, "_now": 540.0}, t2, target_tag="01:02TE92")
    n1 = len(pd.read_csv(rules.SHIFT_LOG)) if rules.SHIFT_LOG.exists() else 0
    check("回退跨班不追加结算行", n0 == n1)


# ---------------------------------------------------------------- AutoRetrainer
def test_retrainer_failure_recovery():
    section("AutoRetrainer: rolling缺失→failed而非永久卡running")
    root2 = TMP / "deploy"
    (root2 / "state").mkdir(parents=True)
    old_root, pl.ROOT = pl.ROOT, root2
    old_marker = pl.RETRAIN_MARKER
    pl.RETRAIN_MARKER = root2 / "state" / "last_auto_train.json"
    try:
        r = pl.AutoRetrainer(CFG, days=1)
        r._run(None, "手动")          # rolling.csv不存在
        check("状态=failed", r.status == "failed")
        check("失败信息可读", "滚动存档不存在" in r.msg)
        # failed后不阻塞后续触发判断(不会因running闸永久短路)
        check("后续maybe_retrain不被running闸挡", r.status != "running")
        # 造一个rolling再跑: 走到子进程分支, 打桩subprocess.run
        hist = root2 / "history" / "rolling.csv"
        hist.parent.mkdir(parents=True)
        pd.DataFrame({"ts": ["2026-09-05 10:00:00"], "01:02TE92": [1.0]}) \
            .to_csv(hist, index=False)
        orig_run = real_subprocess.run
        calls = {}

        def fake_run(cmd, **kw):
            calls["cmd"] = cmd
            return real_subprocess.CompletedProcess(cmd, 0, "", "")

        real_subprocess.run = fake_run
        old_frozen = getattr(sys, "frozen", False)
        sys.frozen = False
        try:
            r2 = pl.AutoRetrainer(CFG, days=1)
            r2._last_check = 0
            r2._run(None, "手动")
            check("非frozen调用train.py脚本",
                  calls["cmd"][1].endswith("train.py"))
            check("训练成功状态=done", r2.status == "done")
            sys.frozen = True
            r3 = pl.AutoRetrainer(CFG, days=1)
            r3._run(None, "手动")
            check("frozen exe调用[exe, train]子命令",
                  calls["cmd"][1] == "train")
            check("训练成功状态=done", r3.status == "done")
        finally:
            real_subprocess.run = orig_run
            if not old_frozen:
                del sys.frozen
    finally:
        pl.ROOT = old_root
        pl.RETRAIN_MARKER = old_marker
    # 快照尾行校验(重拷源独立构造: 不依赖其他用例是否先写过TMP/rolling.csv)
    snapdir = TMP / "snapchk"
    snapdir.mkdir(exist_ok=True)
    (snapdir / "rolling.csv").write_bytes(b"ts,a\n2026-09-05 10:00:00,1.0\n")
    snap = snapdir / "snap.csv"
    snap.write_bytes(b"ts,a\n2026-09-05 10:00:00,1.0\n2026-09-05 10:0")
    try:
        pl.AutoRetrainer._verify_snapshot(snap, retries=1)
        check("半行快照被检出", False)
    except RuntimeError:
        check("半行快照被检出(抛RuntimeError)", True)


# ---------------------------------------------------------------- reconcile守卫
def test_reconcile_missing_col():
    section("reconcile: 目标列缺席时不抛KeyError")
    pred = pl.LivePredictor(CFG)
    now = pd.Timestamp("2026-09-05 10:20")
    pred.pending = [dict(ts=now - pd.Timedelta(minutes=10), target="main_steam_temp",
                         h=5, pred_model=540.0, y_now=540.0, target_tag="01:02TE92")]
    wide = pd.DataFrame({"01:MSPRS": [16.0]},
                        index=pd.DatetimeIndex([now]))   # 无目标列
    pred.reconcile(wide)
    check("pending保留待下轮", len(pred.pending) == 1)


# ---------------------------------------------------------------- 日报容错
def test_report_daily_missing_col():
    section("日报: 旧格式无'报警'列不崩溃")
    root3 = TMP / "daily_root"
    (root3 / "output").mkdir(parents=True)
    old_root = report_daily.ROOT
    report_daily.ROOT = root3
    try:
        pd.DataFrame({"时间": ["2026-09-04 10:00:00"], "目标": ["主汽温"],
                      "+5min": [540.0]}).to_csv(root3 / "output" / "predictions.csv",
                                                index=False, encoding="utf-8-sig")
        p = report_daily.generate("2026-09-04")
        check("无报警列日报仍生成", p.exists())
    finally:
        report_daily.ROOT = old_root


# ---------------------------------------------------------------- 取数边界
def test_pi_source_edges():
    section("pi_source: csv空清单/时区换算/bool时间单元格")
    import pi_source
    try:
        pi_source.CsvReplaySource({"pi": {}}, set())
        check("csv无回放文件给清晰错误", False)
    except RuntimeError as e:
        check(f"csv无回放文件给清晰错误({str(e)[:20]}...)", "回放模式" in str(e))
    aware = pd.Timestamp("2026-09-05T04:00:00Z")
    naive = pi_source.PiWebApiSource._to_naive_local(aware)
    import datetime as _dt
    ltz = _dt.datetime.now().astimezone().tzinfo
    expect = aware.tz_convert(ltz).tz_localize(None)
    check("UTC时间戳转naive本地墙钟", naive == expect)
    v = pi_source.ExcelDataLinkSource._parse_time_cell(True)
    check("bool单元格不按序列号换算", v != pi_source.ExcelDataLinkSource.EXCEL_EPOCH
          + pd.Timedelta(days=1))
    # Excel序列号坏格(0/1/负数)换算成1899年: 放行会让1min网格跨百年内存爆炸
    for bad in (0, 1, -5, 99999):
        check(f"坏序列号{bad}→NaT",
              pd.isna(pi_source.ExcelDataLinkSource._parse_time_cell(bad)))
    ok = pi_source.ExcelDataLinkSource._parse_time_cell(46000.0)
    check("正常序列号(2025年)可解析", not pd.isna(ok) and ok.year == 2025)


# ---------------------------------------------------------------- 第2轮审查修复(2026-09-05)
def test_predict_same_minute_dedup():
    section("predict: 同一数据分钟重复轮不重复记账")
    pred = pl.LivePredictor(CFG)
    pred.risk.save = lambda: None
    pred._save_state = lambda: None
    df = pd.read_csv(pl.ROOT / "../data/data_raw/unit1/u1_xlsx_20260808-20260814.csv",
                     parse_dates=["ts"]).set_index("ts").sort_index()
    wide = df.iloc[-90:]
    # 目标tag从config取(2026-09-07切换为机侧考核点), 不随目标演进失效
    tgt = CFG["targets"]["main_steam_temp"]["tag"]
    r1 = pred.predict(wide)
    n1 = len(pred.pending)
    r2 = pred.predict(wide)          # 同一窗口重复调用
    check("同分钟同数据返回缓存", len(r1) and len(r2) == len(r1))
    check("pending不重复追加", len(pred.pending) == n1)
    wide2 = wide.copy()
    wide2.iloc[-1, wide2.columns.get_loc(tgt)] += 0.5   # 同分钟但数据变了
    r3 = pred.predict(wide2)
    v1 = float(r1.loc[r1["目标"] == "主汽温", "当前值"].iloc[0])
    v3 = float(r3.loc[r3["目标"] == "主汽温", "当前值"].iloc[0])
    check("同分钟数据变化仍重算(当前值跟随新数据)", abs(v3 - v1 - 0.5) < 1e-6)
    check("细化取代旧pending(不双份记账)", len(pred.pending) == n1)
    wide3 = wide2.copy()
    wide3.iloc[-1, wide3.columns.get_loc(tgt)] += 0.3   # 同分钟再次细化
    pred.predict(wide3)
    check("同分钟再细化仍不双份记账", len(pred.pending) == n1)


def test_rules_gap5_still_continuous():
    section("考核: 缺5分钟仍算连续(GAP边界)")
    eng = make_engine()
    key = "main_steam_temp"
    times = [pd.Timestamp("2026-09-05 10:00") + pd.Timedelta(minutes=m)
             for m in (0, 1, 2, 3, 4, 10, 11)]   # 10:05~10:09缺5分钟
    for t in times:
        eng.update(key, wide_at([t], 546.0), {5: 546.0, "_now": 546.0}, t,
                   target_tag="01:02TE92")
    s = eng.st[key]
    check("缺5分钟run=7(桥接不断)", s["cur_run"] == 7 and s["cum"][0] == 7)
    eng2 = make_engine()
    times2 = [pd.Timestamp("2026-09-05 10:00") + pd.Timedelta(minutes=m)
              for m in (0, 1, 2, 3, 4, 11, 12)]   # 10:05~10:10缺6分钟
    for t in times2:
        eng2.update(key, wide_at([t], 546.0), {5: 546.0, "_now": 546.0}, t,
                    target_tag="01:02TE92")
    s2 = eng2.st[key]
    check("缺6分钟切断(两段run)", s2["runs"] == [5] and s2["cur_run"] == 2)


def test_shift_id_custom_hours():
    section("考核: 非零起点班次表跨午夜归属")
    eng = make_engine()
    eng.shift_hours = [6, 14, 22]
    sid = eng._shift_id(pd.Timestamp("2026-09-05 03:30"))
    check("凌晨3:30归前一日22点班", sid == "2026-09-04_22")
    check("7点属6点班", eng._shift_id(pd.Timestamp("2026-09-05 07:00")) == "2026-09-05_06")
    check("23点属22点班", eng._shift_id(pd.Timestamp("2026-09-05 23:00")) == "2026-09-05_22")
    eng2 = make_engine()
    check("默认表23点=16班", eng2._shift_id(pd.Timestamp("2026-09-05 23:00"))
          == "2026-09-05_16")


def test_settle_no_mid_bom():
    section("考核: 结算追加无中段BOM(日报前缀过滤可命中)")
    rules.STATE_FILE = TMP / "assessment_bom.json"
    rules.SHIFT_LOG = TMP / "shift_assessment_bom.csv"   # 独立文件: 不受前序用例影响
    eng = rules.RiskEngine(CFG)
    key = "main_steam_temp"
    for shift_start in ("2026-09-05 04:00", "2026-09-05 12:00"):
        t = pd.Timestamp(shift_start)
        eng.st[key]["shift_id"] = ""   # 重置以便跨班结算两次
        eng.update(key, wide_at([t], 546.0), {5: 546.0, "_now": 546.0}, t,
                   target_tag="01:02TE92")
        t2 = t + pd.Timedelta(hours=8)
        eng.update(key, wide_at([t2], 540.0), {5: 540.0, "_now": 540.0}, t2,
                   target_tag="01:02TE92")
    log = pd.read_csv(rules.SHIFT_LOG, dtype={"班次": str})
    check("两次结算均落盘", len(log) == 2)
    check("班次字段无BOM前缀", all(str(s).startswith("2026-09-0") for s in log["班次"]))
    raw = rules.SHIFT_LOG.read_bytes()
    check("BOM只在文件头一次", raw.count(b"\xef\xbb\xbf") <= 1)


def test_guard_log_no_mid_bom():
    section("守卫日志: 0字节补表头+追加无中段BOM")
    g = TMP / "output2" / "guard_log.csv"
    cfg = json.loads(json.dumps(CFG))
    cfg["output"]["dir"] = str(g.parent)
    info = {"wall": "2026-09-05 10:00:00", "asof": "2026-09-05 09:50:00",
            "problems": ["数据时间落后墙钟10分钟(阈值10分钟)"]}
    pl.log_guard(cfg, info)
    pl.log_guard(cfg, info)   # 第二次追加
    df = pd.read_csv(g, dtype=str)
    check("两行守卫记录可解析", len(df) == 2 and df.columns.tolist() == ["墙钟时间", "数据时间", "问题"])
    check("BOM只在文件头一次", g.read_bytes().count(b"\xef\xbb\xbf") == 1)
    g.write_text("", encoding="utf-8")   # 截断成0字节
    pl.log_guard(cfg, info)
    df = pd.read_csv(g, dtype=str)
    check("0字节后补写表头", len(df) == 1 and df.columns.tolist() == ["墙钟时间", "数据时间", "问题"])


def test_align_features():
    section("特征列对齐: 模型训练列序")
    pred = pl.LivePredictor(CFG)
    fc = list(pred.meta.get("feature_cols", []))
    if not fc:
        print("  SKIP  meta无feature_cols")
        return
    X = pd.DataFrame(np.zeros((1, len(fc) + 1)),
                     columns=fc[:-1] + ["__new_col", fc[-1]])   # 多一列且乱序
    Xa = pred.align_features(X)
    check("对齐后列=训练列序", list(Xa.columns) == fc)
    check("乱序列被放回原位", bool(np.isfinite(Xa.iloc[0, fc.index(fc[0])])))
    X2 = pd.DataFrame(np.zeros((1, len(fc))), columns=fc)
    check("一致时原样返回", pred.align_features(X2) is X2)


def test_state_save_atomic_loadable():
    section("状态文件: 原子写+可回读")
    pred = pl.LivePredictor(CFG)
    old = pl.STATE_FILE
    pl.STATE_FILE = TMP / "state" / "live_state.json"
    try:
        pred._save_state()
        st = json.loads(pl.STATE_FILE.read_text(encoding="utf-8"))
        check("state可解析且含记忆键", "err_mem" in st and "score_mem" in st)
        check("无.tmp残留", not list(pl.STATE_FILE.parent.glob("*.tmp")))
    finally:
        pl.STATE_FILE = old


def test_rules_backward_cross_shift():
    section("考核: 换班边界回退再前进不重复结算不丢当班分钟")
    rules.STATE_FILE = TMP / "assessment_bw.json"
    rules.SHIFT_LOG = TMP / "shift_bw.csv"
    eng = rules.RiskEngine(CFG)
    key = "main_steam_temp"
    # 23:50~23:59连续超温 -> 00:01跨班(应结算16点班并开新班)
    for m in range(10):
        t = pd.Timestamp("2026-09-05 23:50") + pd.Timedelta(minutes=m)
        eng.update(key, wide_at([t], 546.0), {5: 546.0, "_now": 546.0}, t,
                   target_tag="01:02TE92")
    t001 = pd.Timestamp("2026-09-06 00:01")
    eng.update(key, wide_at([t001], 540.0), {5: 540.0, "_now": 540.0}, t001,
               target_tag="01:02TE92")
    # 回退到23:59重放一分钟, 再前进到00:02
    t239 = pd.Timestamp("2026-09-05 23:59")
    eng.update(key, wide_at([t239], 546.0), {5: 546.0, "_now": 546.0}, t239,
               target_tag="01:02TE92")
    t002 = pd.Timestamp("2026-09-06 00:02")
    eng.update(key, wide_at([t002], 540.0), {5: 540.0, "_now": 540.0}, t002,
               target_tag="01:02TE92")
    log = pd.read_csv(rules.SHIFT_LOG, dtype={"班次": str})
    check("16点班只结算一次", len(log) == 1 and log["班次"].iloc[0] == "2026-09-05_16")
    check("结算行超温累计=10分钟", log["超温累计min(545~551)"].iloc[0] == 10)
    s = eng.st[key]
    check("新班状态未被回退清零(00:02仍被计入)",
          s["shift_id"] == "2026-09-06_00"
          and s["last_t"] == int(t002.timestamp() // 60))


def test_load_wide_multigap():
    section("load_wide: 多次停采存档按段保留(不整文件丢弃)")
    import train as tr
    idxs = []
    for start in ("2026-01-01", "2026-03-15", "2026-06-01"):
        idxs += list(pd.date_range(start, periods=10 * 1440, freq="1min"))
    df = pd.DataFrame({"a": np.arange(len(idxs), dtype=float)},
                      index=pd.DatetimeIndex(idxs))
    df.index.name = "ts"
    p = TMP / "gap.csv"
    df.reset_index().to_csv(p, index=False)
    out = tr.load_wide(CFG, [str(p)])
    # 三个密集段全部保留(段边缘各剔1行属孤立行判定副作用), 段间无全NaN桥接
    check("三段数据基本全保留", len(out) >= len(idxs) - 8)
    check("无空档NaN膨胀", len(out) < 50000)
    check("时间单调", out.index.is_monotonic_increasing)


def main():
    try:
        test_append_history()
        test_write_outputs()
        test_rules_settle_ongoing_run()
        test_rules_gap_continuity()
        test_rules_deepest_low_tier()
        test_rules_backward_no_settle()
        test_retrainer_failure_recovery()
        test_reconcile_missing_col()
        test_report_daily_missing_col()
        test_pi_source_edges()
        test_predict_same_minute_dedup()
        test_rules_gap5_still_continuous()
        test_shift_id_custom_hours()
        test_settle_no_mid_bom()
        test_guard_log_no_mid_bom()
        test_align_features()
        test_state_save_atomic_loadable()
        test_rules_backward_cross_shift()
        test_load_wide_multigap()
        print("\n===== 全部回归测试通过 =====")
    finally:
        shutil.rmtree(TMP, ignore_errors=True)


if __name__ == "__main__":
    main()
