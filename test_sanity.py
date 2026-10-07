# -*- coding: utf-8 -*-
"""2026-09-24 坏点治理与统计口径修正(M1/M2/M3)的回归测试: sanity模块量程
过滤/告警阈值/train.load_wide训练侧清洗/run_once在线接入. 全部在临时目录
进行, 不污染真实output/history/state.

用法: python test_sanity.py  (或 python -m pytest test_sanity.py)
"""
import contextlib
import io
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import predict_live as pl
import train
from sanity import load_ranges, sanitize, ratio_alert

TMP = Path(tempfile.mkdtemp(prefix="sp_san_"))


def check(name, cond):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}")
    if not cond:
        raise AssertionError(name)


def section(t):
    print(f"\n===== {t} =====")


# ------------------------------------------------ ---------- M1: sanity模块
def test_sanitize_basic():
    section("sanitize: 越界置NaN/边界值保留/表外tag不动/空表不炸")
    idx = pd.date_range("2026-09-24 10:00", periods=6, freq="1min")
    wide = pd.DataFrame({
        # 540正常 / 0坏 / 620坏 / 400=下界保留 / 600=上界保留 / NaN保留
        "01:23TE07": [540.0, 0.0, 620.0, 400.0, 600.0, np.nan],
        "untagged": [1.0, 0.0, 999.0, 2.0, 3.0, 4.0],   # 表外tag零影响
    }, index=idx)
    ranges = {"01:23TE07": (400.0, 600.0)}
    log = {}
    n, detail = sanitize(wide, ranges, log)
    check("清洗数=2(0与620越界)", n == 2)
    check("明细按tag计数(供日志/巡检)", detail.get("01:23TE07") == 2)
    s = wide["01:23TE07"]
    check("正常值540保留", abs(s.iloc[0] - 540.0) < 1e-9)
    check("越界0已置NaN", pd.isna(s.iloc[1]))
    check("越界620已置NaN", pd.isna(s.iloc[2]))
    check("下边界值400保留(只拦越界, 不拦贴边)", abs(s.iloc[3] - 400.0) < 1e-9)
    check("上边界值600保留", abs(s.iloc[4] - 600.0) < 1e-9)
    check("原NaN不动", pd.isna(s.iloc[5]))
    check("表外tag不动(0/999都不拦)",
          list(wide["untagged"]) == [1.0, 0.0, 999.0, 2.0, 3.0, 4.0])
    n0, d0 = sanitize(pd.DataFrame(), ranges)
    check("空表不炸且清洗0", n0 == 0 and d0 == {})
    n1, _ = sanitize(wide, {})
    check("空ranges无操作(机制可配置回退)", n1 == 0)
    n2, _ = sanitize(wide, {"nope": (0, 1)})
    check("ranges含wide没有的tag时跳过不炸", n2 == 0)


def test_sanitize_dtype():
    section("sanitize: float32宽表dtype保持(train侧astype(float32)后清洗)")
    idx = pd.date_range("2026-09-24 10:00", periods=3, freq="1min")
    df = pd.DataFrame({"01:23TE07": [540.0, 0.0, 541.0]},
                      index=idx).astype(np.float32)
    sanitize(df, {"01:23TE07": (400.0, 600.0)})
    check("float32列清洗后dtype不变", df["01:23TE07"].dtype == np.float32)
    check("越界0已置NaN", pd.isna(df["01:23TE07"].iloc[1]))


def test_load_ranges():
    section("load_ranges: 未配置=机制关闭 / 非法条目容错跳过")
    check("无配置段返回空dict", load_ranges({}) == {})
    check("cfg为None容错", load_ranges(None) == {})
    cfg = {"sanity_ranges": {"A": [0, 10], "B": ("bad", 10),
                             "C": [5, 5], "D": [10]}}
    r = load_ranges(cfg)
    check("非法条目(非数值/lo>=hi/结构不对)跳过, 合法条目照常",
          r == {"A": (0.0, 10.0)})
    rcfg = pl.load_cfg()
    rr = load_ranges(rcfg)
    check("真config量程表已加载(非空=机制开启)", len(rr) >= 20)
    check("主/再热考核tag在表内(防typo静默失效)",
          "01:23TE07" in rr and "01:23TE11" in rr)
    # 告警去重: 同一条目重复load只告警一次(run_once每轮调用, 不刷屏)
    import contextlib as _cl, io as _io
    b1, b2 = _io.StringIO(), _io.StringIO()
    with _cl.redirect_stdout(b1):
        load_ranges({"sanity_ranges": {"BAD": ["x", 1]}})
    with _cl.redirect_stdout(b2):
        load_ranges({"sanity_ranges": {"BAD": ["x", 1]}})
    check("非法条目告警只打一次(第二次静默)", b1.getvalue().count("BAD") == 1
          and b2.getvalue() == "")


def test_ratio_alert():
    section("ratio_alert: 5%阈值两侧(链路级异常判定)")
    wide = pd.DataFrame(np.ones((10, 10)))    # 100格有值
    check("4%不告警(零星坏点)", not ratio_alert(4, wide))
    check("5%整不告警(须严格大于)", not ratio_alert(5, wide))
    check("6%告警(链路级异常)", ratio_alert(6, wide))
    check("空表不告警(分母为0)", not ratio_alert(10, pd.DataFrame()))


# ---------------------------------------------------------------- M1在线接入
def test_run_once_integration():
    section("run_once: 量程清洗在快照后/守卫前接入(在线链路冒烟, mock预测器)")
    buf = io.StringIO()

    class _Src:
        def read(self):
            idx = pd.date_range("2026-09-24 10:00", periods=90, freq="1min")
            v = np.linspace(535.0, 545.0, 90)
            v[10] = 0.0
            v[30] = 620.0
            v[50] = 0.0
            v[70] = 620.0
            return pd.DataFrame({"01:23TE07": v, "OTHER": np.full(90, 7.0)},
                                index=idx)

    class _Pred:
        taglist = pd.read_csv(pl.ROOT / pl.load_cfg()["paths"]["taglist"])

    _Pred._stale = None
    _Pred._acc_day = None
    _Pred._round_reasons = None
    _Pred.trigger = None
    _Pred._round_i = 0
    _Pred.reconcile = lambda self, wide: None
    _Pred.adapt_weights = lambda self: None
    _Pred.predict = lambda self, wide: pd.DataFrame()   # 空结果->本轮提前返回
    _Pred._save_state = lambda self: None
    cfg = pl.load_cfg()
    cfg["output"]["dir"] = str(TMP / "out_run")   # 报警对账等输出走临时目录
    cfg["pi"]["mode"] = "csv"                     # 回放模式跳过墙钟滞后检查
    with contextlib.redirect_stdout(buf):
        r = pl.run_once(_Pred(), _Src(), cfg,
                        append_hist=False, write_out=False, quiet=True)
    check("mock预测器无有效预测, 本轮返回None", r is None)
    check("在线清洗生效([sanity]轮日志出现, 计数=4)",
          "[sanity] 本轮清洗越界值4格" in buf.getvalue())
    check("清洗占比远低于5%, 守卫告警不触发",
          "疑似链路级异常" not in buf.getvalue())


# ---------------------------------------------------------------- M3训练侧
def test_m3_load_wide():
    section("M3: train.load_wide对已落档坏值CSV同口径清洗(行数不变)")
    idx = pd.date_range("2026-09-20 00:00", periods=120, freq="1min")
    df = pd.DataFrame({
        "ts": idx.strftime("%Y-%m-%d %H:%M:%S"),
        "01:23TE07": np.full(120, 540.0),
        "OTHER": np.full(120, 7.0),
    })
    for i in range(0, 120, 30):              # 每30分钟一个坏值: 0/620交替
        df.loc[i, "01:23TE07"] = 0.0 if (i // 30) % 2 == 0 else 620.0
    f = TMP / "bad_hist.csv"
    df.to_csv(f, index=False, encoding="utf-8-sig")
    cfg = {"sanity_ranges": {"01:23TE07": [400, 600]}}
    out = train.load_wide(cfg, [str(f)])
    check("清洗后行数不变(置NaN不删行)", len(out) == 120)
    s = out["01:23TE07"]
    check("清洗后无越界残留", int((s.notna() & ((s < 400) | (s > 600))).sum()) == 0)
    check("注入的4个坏点全部置NaN", int(s.isna().sum()) == 4)
    check("正常值不误杀", abs(float(s.dropna().iloc[0]) - 540.0) < 1e-4)
    check("表外tag不受影响", bool(out["OTHER"].notna().all()))


def test_m3_no_ranges_noop():
    section("M3: 未配置sanity_ranges时训练数据零改动(机制可回退)")
    idx = pd.date_range("2026-09-20 00:00", periods=30, freq="1min")
    df = pd.DataFrame({"ts": idx.strftime("%Y-%m-%d %H:%M:%S"),
                       "01:23TE07": np.r_[np.zeros(5), np.full(25, 540.0)]})
    f = TMP / "hist_noran.csv"
    df.to_csv(f, index=False, encoding="utf-8-sig")
    out = train.load_wide({}, [str(f)])
    check("无配置=0值原样保留(机制整体关闭)",
          int((out["01:23TE07"] == 0.0).sum()) == 5)


# ---------------------------------------------------------------- M2页面代码
def test_m2_ui_code():
    section("M2: UI纵轴可见窗口化+离群剔除代码在页内(行为由回放目检覆盖)")
    import live_ui
    js = live_ui.PAGE
    check("纵轴只统计可见窗口(VX0/VX1按X0/X1各留5min)",
          "VX0=X0-5" in js and "VX1=X1+5" in js and "p[0]>=VX0&&p[0]<=VX1" in js)
    check("离群剔除: 中位锚+容差(温度40/压力6)",
          'tol=(t.unit==="MPa")?6:40' in js and "Math.abs(v-med)<=tol" in js)
    check("M4报警口径文本在页内", "报警核实" in js and "acc2" in js)
    check("M4回落: 中位口径仅在无对账数据时显示", "hasA2" in js)


def test_bad_freeze_guard():
    section("M1+守卫: 目标冻结在越界值上(网关挂起转0)时守卫仍触发(洗前取证)")
    buf = io.StringIO()

    class _Src:
        def read(self):
            idx = pd.date_range("2026-09-24 10:00", periods=90, freq="1min")
            v = np.linspace(535.0, 545.0, 90)
            v[-12:] = 0.0            # 尾部12分钟全0(>frozen_min=10, 坏值冻结)
            return pd.DataFrame({"01:23TE07": v, "OTHER": np.full(90, 7.0)},
                                index=idx)

    class _Pred:
        taglist = pd.read_csv(pl.ROOT / pl.load_cfg()["paths"]["taglist"])

    _Pred._stale = None
    _Pred._acc_day = None
    _Pred._round_reasons = None
    _Pred.trigger = None
    _Pred._round_i = 0
    _Pred.reconcile = lambda self, wide: None
    _Pred.adapt_weights = lambda self: None
    _Pred.predict = lambda self, wide: pd.DataFrame()
    _Pred._save_state = lambda self: None
    cfg = pl.load_cfg()
    cfg["output"]["dir"] = str(TMP / "out_freeze")
    cfg["pi"]["mode"] = "csv"
    with contextlib.redirect_stdout(buf):
        r = pl.run_once(_Pred(), _Src(), cfg,
                        append_hist=False, write_out=False, quiet=True)
    log = buf.getvalue()
    guard_csv = TMP / "out_freeze" / "guard_log.csv"
    gtxt = guard_csv.read_text(encoding="utf-8-sig") if guard_csv.exists() else ""
    check("坏值冻结轮被守卫拦截(本轮跳过)", r is None)
    check("守卫问题含'全部越出量程(疑似坏值冻结)'", "疑似坏值冻结" in gtxt)
    check("冻结坏值同样被清洗([sanity]计数出现)",
          "[sanity] 本轮清洗越界值" in log)
    # 对照: 尾部仅4分钟坏点(零星, <frozen_min)不触发冻结守卫
    class _Src2(_Src):
        def read(self):
            idx = pd.date_range("2026-09-24 10:00", periods=90, freq="1min")
            v = np.linspace(535.0, 545.0, 90)
            v[-4:] = 0.0            # 4分钟零星坏点
            return pd.DataFrame({"01:23TE07": v, "OTHER": np.full(90, 7.0)},
                                index=idx)
    buf2 = io.StringIO()
    with contextlib.redirect_stdout(buf2):
        r2 = pl.run_once(_Pred(), _Src2(), cfg,
                         append_hist=False, write_out=False, quiet=True)
    check("零星坏点(4min<frozen_min)不误触发冻结守卫",
          "疑似坏值冻结" not in buf2.getvalue())
    # 对照(三轮审查): 停机降温段=值在变的全越界(活数据), 只清不拦防rolling断档
    class _Src3(_Src):
        def read(self):
            idx = pd.date_range("2026-09-24 10:00", periods=90, freq="1min")
            v = np.linspace(535.0, 545.0, 90)
            v[-12:] = np.linspace(398.0, 380.0, 12)   # 持续下降低于量程下限
            return pd.DataFrame({"01:23TE07": v, "OTHER": np.full(90, 7.0)},
                                index=idx)
    buf3 = io.StringIO()
    with contextlib.redirect_stdout(buf3):
        pl.run_once(_Pred(), _Src3(), cfg,
                    append_hist=False, write_out=False, quiet=True)
    check("停机降温段(值在变的全越界)不误判坏值冻结",
          "疑似坏值冻结" not in buf3.getvalue())


def test_sanitize_dup_cols():
    section("sanitize: 重复列名(手工构造回放CSV)不炸, 取首列清洗")
    idx = pd.date_range("2026-09-24 10:00", periods=3, freq="1min")
    wide = pd.DataFrame([[0.0, 540.0], [541.0, 541.0], [542.0, 542.0]],
                        index=idx, columns=["01:23TE07", "01:23TE07"])
    n, _ = sanitize(wide, {"01:23TE07": (400.0, 600.0)})
    check("重复列名下清洗不抛TypeError且首列坏值被洗", n == 1)
    check("首列越界值已置NaN", pd.isna(wide.iloc[0, 0]))


def test_update_state_clears_absent():
    section("UI状态: 本轮缺席目标清残留报警(坏点持续期横幅不再显示旧报警)")
    import live_ui
    cfg = pl.load_cfg()
    st = live_ui.STATE
    idx = pd.date_range("2026-09-24 10:00", periods=3, freq="1min")
    wide = pd.DataFrame({"01:23TE07": [540.0, 541.0, 542.0]}, index=idx)
    res = pd.DataFrame([{"时间": idx[-1], "目标": "主汽温", "当前值": 542.0,
                         "报警": "实测已超温", "预警提示": "", "考核风险": "",
                         "越线概率": 0.9}])
    with st.lock:
        st.alarm_now["再热汽温"] = "旧报警残留"
        st.note_now["再热汽温"] = "旧提示"
        st.cls_now["再热汽温"] = 0.8
        st.risk_now["再热汽温"] = "当班拟扣2分(超温)"
        st.int_now["再热汽温"] = {"5": [540.0, 546.0]}
        st.targets.setdefault("主汽温", live_ui._new_target())
    live_ui.update_state(res, wide, cfg)
    with st.lock:
        check("出席目标报警正常更新", st.alarm_now.get("主汽温") == "实测已超温")
        check("缺席目标报警已清空", st.alarm_now.get("再热汽温") == "")
        check("缺席目标提示/越线概率已清空",
              st.note_now.get("再热汽温") == "" and st.cls_now.get("再热汽温") is None)
        # 三轮审查: 横幅显示条件含risk(t.alarm||t.risk||t.note), risk漏清=换字段残留
        check("缺席目标考核风险/区间已清空(横幅条件含risk)",
              st.risk_now.get("再热汽温") == "" and st.int_now.get("再热汽温") == {})
        # 清理测试残留, 不影响其它用例
        st.alarm_now.pop("再热汽温", None)
        st.note_now.pop("再热汽温", None)
        st.cls_now.pop("再热汽温", None)
        st.risk_now.pop("再热汽温", None)
        st.int_now.pop("再热汽温", None)
        st.alarm_now.pop("主汽温", None)
        st.targets.pop("主汽温", None)
        st.rounds = 0


if __name__ == "__main__":
    print(f"临时目录: {TMP}")
    t0 = pd.Timestamp.now()
    for fn in [test_sanitize_basic, test_sanitize_dtype, test_load_ranges,
               test_ratio_alert, test_run_once_integration, test_m3_load_wide,
               test_m3_no_ranges_noop, test_m2_ui_code, test_bad_freeze_guard,
               test_sanitize_dup_cols, test_update_state_clears_absent]:
        fn()
    print(f"\n全部通过 ({(pd.Timestamp.now() - t0).total_seconds():.1f}s)")
    sys.exit(0)
