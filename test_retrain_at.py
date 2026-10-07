# -*- coding: utf-8 -*-
"""2026-09-13定时重训回归测试: at解析/配置默认/定时判定真值表(准点不漂移/
宽限过期不补跑/周度锚点)/set_at与set_days互操作/UI页面控件存在性.

用法: python test_retrain_at.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

import predict_live as pl


def check(name, cond):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}")
    if not cond:
        raise AssertionError(name)


def section(t):
    print(f"\n===== {t} =====")


def make_r(at="04:00", days=1, **kw):
    cfg = {"auto_retrain": {"days": days, "at": at, **kw}}
    return pl.AutoRetrainer(cfg)


def t(s):
    return pd.Timestamp(s)


# ---------------------------------------------------------------- at解析
def test_parse_at():
    section("at解析: HH:MM/宽容格式/非法值不抛")
    td, s = pl.AutoRetrainer._parse_at("04:00")
    check('"04:00"->4h', td == pd.Timedelta(hours=4) and s == "04:00")
    td, s = pl.AutoRetrainer._parse_at("4:5")
    check('"4:5"规格化成"04:05"', td == pd.Timedelta(hours=4, minutes=5)
          and s == "04:05")
    td, s = pl.AutoRetrainer._parse_at("23:30")
    check('"23:30"', td == pd.Timedelta(hours=23, minutes=30))
    for bad in ("", None, "25:00", "04:60", "12", "abc", "04:00:00", "-1:30"):
        td, s = pl.AutoRetrainer._parse_at(bad)
        check(f"非法{bad!r}->(None,'')", td is None and s == "")
    td, s = pl.AutoRetrainer._parse_at(" 04:00 ")     # 前后空白
    check("前后空白容忍", td == pd.Timedelta(hours=4))


# ---------------------------------------------------------------- 配置默认
def test_config_defaults():
    section("配置: 只设定时默认每天; 参数显式空串关定时")
    r = make_r(at="04:00", days=0)
    check("at已设且days=0 -> 默认每天(days=1)", r.days == 1 and r.at_str == "04:00")
    r = pl.AutoRetrainer({"auto_retrain": {"days": 7, "at": "23:30"}})
    check("days=7+at=23:30 原样", r.days == 7 and r.at_str == "23:30")
    r = pl.AutoRetrainer({"auto_retrain": {"at": "04:00"}}, at="")
    check("参数at=''显式关掉config的at", r.at is None and r.days == 0)
    r = pl.AutoRetrainer({"auto_retrain": {"days": 2}}, at="04:00")
    check("参数at覆盖config", r.days == 2 and r.at_str == "04:00")
    r = pl.AutoRetrainer({"auto_retrain": {"days": 2, "at": "04:00"}},
                         days=1, at=None)
    check("at=None回落config", r.days == 1 and r.at_str == "04:00")
    r = pl.AutoRetrainer({"auto_retrain": {"days": 0, "at": "bad!"}})
    check("非法at按未设处理(days仍0)", r.at is None and r.days == 0)


# ---------------------------------------------------------------- 定时判定真值表
def test_periodic_due_daily():
    section("每天04:00: 准点触发/宽限过期不补跑/同日不重复")
    r = make_r(at="04:00", days=1)
    r.last_run = t("2026-09-12 04:25")       # 昨天定时重训完成(训练25分钟)
    due = lambda now: r._periodic_due(
        (pd.Timestamp(now) - r.last_run).total_seconds() / 3600.0, t(now))
    check("次日03:59:59未到点不触发", not due("2026-09-13 03:59:59"))
    check("次日04:00:00准点触发", due("2026-09-13 04:00:00"))
    check("次日04:05触发(检查粒度10min内)", due("2026-09-13 04:05"))
    check("次日05:30宽限内仍可触发", due("2026-09-13 05:30"))
    check("次日06:30宽限(2h)过期不触发", not due("2026-09-13 06:30"))
    check("白天16:00不补跑", not due("2026-09-13 16:00"))
    check("第三天04:05恢复触发", due("2026-09-14 04:05"))


def test_periodic_due_no_drift():
    section("准点不漂移: 训练耗时不推迟次日触发时刻")
    r = make_r(at="04:00", days=1)
    r.last_run = t("2026-09-12 04:40")       # 训练40分钟才完成
    since = (t("2026-09-13 04:05") - r.last_run).total_seconds() / 3600.0
    check("次日照旧04:05触发(锚=完成+(days-1)天的第一个at)",
          r._periodic_due(since, t("2026-09-13 04:05")))


def test_periodic_due_no_refire():
    section("同日已完成不重复触发")
    r = make_r(at="04:00", days=1)
    r.last_run = t("2026-09-13 04:25")       # 今天已训完
    since = (t("2026-09-13 04:35") - r.last_run).total_seconds() / 3600.0
    check("同日04:35不再触发", not r._periodic_due(since, t("2026-09-13 04:35")))


def test_periodic_due_manual_last_night():
    section("昨夜手动/精度触发后的定时行为")
    r = make_r(at="04:00", days=1)
    r.last_run = t("2026-09-12 23:50")       # 昨夜精度触发
    since = (t("2026-09-13 04:05") - r.last_run).total_seconds() / 3600.0
    check("04:05周期口径到点(maybe_retrain里min_interval再拦)",
          r._periodic_due(since, t("2026-09-13 04:05")))
    r.last_run = t("2026-09-12 23:30")       # 连续运行被抑制, 09:30间隔满足
    since = (t("2026-09-13 09:30") - r.last_run).total_seconds() / 3600.0
    check("间隔满足但槽点已过宽限 -> 不白天补训",
          not r._periodic_due(since, t("2026-09-13 09:30")))


def test_periodic_due_weekly():
    section("days=7+at=04:00: 周度锚点=上次完成+6天的第一个04:00")
    r = make_r(at="04:00", days=7)
    r.last_run = t("2026-09-07 04:30")       # 周一训完
    since = lambda now: (t(now) - r.last_run).total_seconds() / 3600.0
    check("第六天04:05未满周期不触发",
          not r._periodic_due(since("2026-09-13 04:05"), t("2026-09-13 04:05")))
    check("第七天(下周一)04:05触发",
          r._periodic_due(since("2026-09-14 04:05"), t("2026-09-14 04:05")))
    check("第七天槽点被错过(进程停了) -> 第八天凌晨窗口顺延补上",
          r._periodic_due(since("2026-09-15 04:05"), t("2026-09-15 04:05")))
    check("顺延只在凌晨窗口, 第八天白天不跑",
          not r._periodic_due(since("2026-09-15 16:00"), t("2026-09-15 16:00")))


def test_periodic_due_legacy():
    section("at未设: 旧行为(满days天即触发)不变")
    r = make_r(at="", days=1)
    check("23.9h不触发", not r._periodic_due(23.9))
    check("24.1h触发", r._periodic_due(24.1))
    check("装上从未训过(since=None)首训不等待", r._periodic_due(None))
    r2 = make_r(at="04:00", days=1)
    check("at已设时装上首训同样不等待", r2._periodic_due(None))


# ---------------------------------------------------------------- UI互操作
def test_set_at_days():
    section("set_at/set_days: 定时与周期独立, 界面空串=清定时")
    r = make_r(at="", days=1)
    r.set_at("02:30")
    check("set_at生效", r.at == pd.Timedelta(hours=2, minutes=30)
          and r.at_str == "02:30" and r.status == "idle")
    r.set_at("")
    check("空串清掉定时", r.at is None and r.at_str == "")
    r.set_at("bad:xx")
    check("非法值按未设处理", r.at is None)
    r2 = make_r(at="", days=0)               # 周期关+精度开(UI复选框未勾)
    r2.set_at("04:00")
    check("set_at不改days(周期开关归复选框)", r2.days == 0)
    r2.set_days(1)
    check("set_days(1)周期生效", r2.days == 1 and r2.status == "idle")


def test_ui_state_roundtrip():
    section("retrain_ui.json往返: 保存{days,at}重启还原")
    saved = {"days": 2, "at": "04:00"}
    r = pl.AutoRetrainer({"auto_retrain": {}},
                         days=saved["days"], at=saved["at"])
    check("新版状态文件还原", r.days == 2 and r.at_str == "04:00")
    # 旧版状态文件只有days: at回落config(UI没显式关过)
    r2 = pl.AutoRetrainer({"auto_retrain": {"at": "03:00"}},
                          days=1, at=saved.get("at") if "at" in saved else None)
    check("状态文件带at时以文件为准", r2.at_str == "04:00")
    r3 = pl.AutoRetrainer({"auto_retrain": {"at": "03:00"}},
                          days=1, at=None)   # 旧文件无at键
    check("旧文件无at键回落config", r3.at_str == "03:00")


def test_ui_page_has_time_input():
    section("UI页面: 定时时间输入控件/状态文案字段")
    import live_ui
    check("页眉有time输入reAt", 'id="reAt"' in live_ui.PAGE)
    # build_state_json依赖RETRAINER全局, 构造实例后验证字段透出
    live_ui.RETRAINER = pl.AutoRetrainer(
        {"auto_retrain": {"days": 1, "at": "04:00"}})
    s = json.loads(live_ui.build_state_json({"targets": {}}))
    check("retrain.at透出到/api/state", s["retrain"]["at"] == "04:00")
    live_ui.RETRAINER = None


if __name__ == "__main__":
    test_parse_at()
    test_config_defaults()
    test_periodic_due_daily()
    test_periodic_due_no_drift()
    test_periodic_due_no_refire()
    test_periodic_due_manual_last_night()
    test_periodic_due_weekly()
    test_periodic_due_legacy()
    test_set_at_days()
    test_ui_state_roundtrip()
    test_ui_page_has_time_input()
    print("\n全部通过 ✔")
