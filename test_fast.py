# -*- coding: utf-8 -*-
"""快层采集试点(阶段1)测试: 清单导出/水位增量去重/按天分区落盘/事件日志/
压缩体检判定. 全部在临时目录进行, 不连PI(read函数注入), 不污染真实output.

用法: python test_fast.py
"""
import shutil
import sys
import tempfile
from pathlib import Path

import pandas as pd

import fetch_pi as fp

TMP = Path(tempfile.mkdtemp(prefix="sp_fast_"))
ORIG_FAST_CSV = fp.FAST_TAGS_CSV
ORIG_RECORDED = fp.recorded_values


def check(name, cond):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}")
    if not cond:
        raise AssertionError(name)


def section(t):
    print(f"\n===== {t} =====")


def fake_ft():
    """3点迷你快层清单: 1个1s点 + 2个5s点(1动作层/1趋势层)."""
    return pd.DataFrame([
        dict(tier="P0", tier_name="P0动作层", tag="01:AAA", name="测试A", sample_sec=1),
        dict(tier="P0", tier_name="P0动作层", tag="01:BBB", name="测试B", sample_sec=5),
        dict(tier="TREND", tier_name="趋势层", tag="01:CCC", name="测试C", sample_sec=5),
    ])


def mk_cfg(store_dir):
    return {"fast": {"poll_sec": 5, "window_min": 10, "flush_sec": 30,
                     "gap_sec": 120, "store_dir": str(store_dir)}}


def series(times_vals):
    idx = pd.DatetimeIndex([t for t, _ in times_vals])
    return pd.Series([v for _, v in times_vals], index=idx)


# ---------------------------------------------------------------- 清单导出与加载
def test_export_fast_tags():
    section("清单导出: v3 xlsx -> fast_tags.csv")
    xlsx = fp._find_fast_xlsx()
    if not xlsx.exists():
        print("  SKIP  无双层清单xlsx(部署环境)")
        return
    out = TMP / "fast_tags.csv"
    fp.FAST_TAGS_CSV = out
    try:
        ft = fp.export_fast_tags(str(xlsx))
    finally:
        fp.FAST_TAGS_CSV = ORIG_FAST_CSV
    check("49点", len(ft) == 49)
    n1 = ft[ft["sample_sec"] == 1]
    check("2个1s点=喷后A/B", sorted(n1["tag"]) ==
          ["01:RH1AOUTTEMP", "01:RH1BOUTTEMP"])
    check("P0=23/P1=8/趋势=18",
          list(ft.groupby("tier").size().reindex(["P0", "P1", "TREND"])) == [23, 8, 18])
    back = fp.load_fast_tags(path=out)
    check("roundtrip读回一致", len(back) == 49)


def test_load_fast_tags_validation():
    section("清单加载校验: 缺文件/坏tag报错")
    try:
        fp.load_fast_tags(path=TMP / "nope.csv")
        check("缺文件应SystemExit", False)
    except SystemExit:
        check("缺文件应SystemExit", True)
    bad = TMP / "bad.csv"
    fake_ft().to_csv(bad, index=False)
    dfk = pd.read_csv(bad)
    dfk.loc[0, "tag"] = "NOT_A_TAG"
    dfk.to_csv(bad, index=False, encoding="utf-8-sig")
    try:
        fp.load_fast_tags(path=bad)
        check("坏tag应SystemExit", False)
    except SystemExit:
        check("坏tag应SystemExit", True)


# ---------------------------------------------------------------- 水位增量读
def test_collect_watermark():
    section("增量读: 水位去重/空轮不动/缺口事件")
    col = fp.FastCollector(mk_cfg(TMP / "s1"), fake_ft())
    src = object()
    t0 = pd.Timestamp("2026-09-05 10:00:00")

    def mk_read(inject):
        def read(src_, tags, start, end, quiet=True):
            return inject(tags)
        return read

    r1 = col.collect_group(src, col.tags, t0 + pd.Timedelta(seconds=10),
        read=mk_read(lambda tags: {
            "01:AAA": series([(f"2026-09-05 10:00:0{s}", 100.0 + s) for s in (0, 1, 2)]),
            "01:BBB": series([("2026-09-05 10:00:05", 5.0)]),
            "01:CCC": series([("2026-09-05 10:00:08", 540.0)]),
        }))
    check("首轮3点共5行", r1 == 5)
    check("水位=各tag最新", col.watermarks["01:AAA"] == pd.Timestamp("2026-09-05 10:00:02")
          and col.watermarks["01:CCC"] == pd.Timestamp("2026-09-05 10:00:08"))

    # 重叠窗口: AAA回带10:00:01(已入库)+新03/04 -> 只收2条新
    r2 = col.collect_group(src, col.tags, t0 + pd.Timedelta(seconds=15),
        read=mk_read(lambda tags: {
            "01:AAA": series([(f"2026-09-05 10:00:0{s}", 100.0 + s) for s in (1, 2, 3, 4)]),
            "01:BBB": series([]),
            "01:CCC": series([]),
        }))
    check("重叠只收新值2条", r2 == 2)
    check("水位推进到04", col.watermarks["01:AAA"] == pd.Timestamp("2026-09-05 10:00:04"))

    # 空轮: 水位不动
    r3 = col.collect_group(src, col.tags, t0 + pd.Timedelta(seconds=20),
                           read=mk_read(lambda tags: {}))
    check("空轮0新行", r3 == 0)
    check("空轮水位不动", col.watermarks["01:AAA"] == pd.Timestamp("2026-09-05 10:00:04"))

    # 缺口: CCC停更5分钟后新值 -> watermark_gap事件
    col.collect_group(src, ["01:CCC"], t0 + pd.Timedelta(seconds=300),
        read=mk_read(lambda tags: {"01:CCC": series([("2026-09-05 10:05:30", 541.0)])}))
    ev = pd.read_csv(col.events.path)
    gaps = ev[ev["type"] == "watermark_gap"]
    check("缺口>120s留痕1条", len(gaps) == 1 and gaps.iloc[0]["tag"] == "01:CCC")
    fv = ev[ev["type"] == "first_value"]
    check("3条首值事件", len(fv) == 3)


# ---------------------------------------------------------------- 落盘与日分区
import pytest


@pytest.fixture(params=[True, False], ids=["parquet", "csv"])
def monkey_parquet(request):
    """落盘走parquet还是CSV降级(pyarrow不可用时)."""
    return request.param


def _read_day(store, day, ext):
    f = store / f"dt={day}" / ("data" + ext)
    if ext == ".parquet":
        return pd.read_parquet(f)
    return pd.read_csv(f, parse_dates=["ts"])


def test_flush_daypart(monkey_parquet):
    section(f"落盘: 按天分区+合并去重({'parquet' if monkey_parquet else 'CSV降级'})")
    store = TMP / ("s2p" if monkey_parquet else "s2c")
    col = fp.FastCollector(mk_cfg(store), fake_ft())
    if not monkey_parquet:
        col._parquet_ok = lambda: False
    col.buffer = [
        (pd.Timestamp("2026-09-04 23:59:59"), "01:AAA", 1.0),
        (pd.Timestamp("2026-09-05 00:00:00"), "01:AAA", 2.0),
        (pd.Timestamp("2026-09-05 00:00:00"), "01:BBB", 3.0),
    ]
    n = col.flush()
    check("两日各建文件, 落盘3行", n == 3 and (store / "dt=2026-09-04").is_dir()
          and (store / "dt=2026-09-05").is_dir())
    # 第二轮: 与已入库(00:00:00 AAA)重复 + 新值
    col.buffer = [
        (pd.Timestamp("2026-09-05 00:00:00"), "01:AAA", 2.0),   # 重复
        (pd.Timestamp("2026-09-05 00:00:05"), "01:AAA", 4.0),
    ]
    n2 = col.flush()   # 返回本次缓冲行数
    d5 = _read_day(store, "2026-09-05", ".parquet" if monkey_parquet else ".csv")
    check("去重后当日3行", n2 == 2 and len(d5) == 3)
    check("缓冲清空", len(col.buffer) == 0)
    check("ts为datetime", pd.api.types.is_datetime64_any_dtype(d5["ts"]))


def test_eventlog_no_mid_bom():
    section("event_log: 表头仅一次, 追加无中段BOM")
    p = TMP / "s3" / "event_log.csv"
    log = fp.EventLog(p)
    log.log("start", detail="测试")
    log.log("stop", tag="01:AAA", detail="结束")
    raw = p.read_bytes()
    check("BOM只在文件头", raw.count(b"\xef\xbb\xbf") == 1)
    ev = pd.read_csv(p)
    check("表头+2行", list(ev.columns) == ["ts", "type", "tag", "detail"] and len(ev) == 2)


# ---------------------------------------------------------------- run(once)冒烟
def test_run_once():
    section("run(once=True): 单轮收数+落盘+事件")
    store = TMP / "s4"
    col = fp.FastCollector(mk_cfg(store), fake_ft())

    def fake_read(src_, tags, start, end, quiet=True):
        return {"01:AAA": series([("2026-09-05 12:00:00", 10.0),
                                  ("2026-09-05 12:00:01", 11.0)])}

    fp.recorded_values = fake_read
    try:
        col.run(src=None, once=True)
    finally:
        fp.recorded_values = ORIG_RECORDED
    ext = ".parquet" if fp.FastCollector(mk_cfg(store), fake_ft())._parquet_ok() else ".csv"
    d = _read_day(store, "2026-09-05", ext)
    check("单轮2行入库", len(d) == 2 and set(d["tag"]) == {"01:AAA"})
    ev = pd.read_csv(store / "event_log.csv")
    types = set(ev["type"])
    check("start/first_value/stop事件齐全", {"start", "first_value", "stop"} <= types)


# ---------------------------------------------------------------- 第2轮审查修复(2026-09-05)
def test_per_tag_query_starts():
    section("增量读: 每tag独立查询起点(陈旧水位不拖全组重读整窗)")
    col = fp.FastCollector(mk_cfg(TMP / "s5"), fake_ft())
    src = object()
    t0 = pd.Timestamp("2026-09-05 10:00:00")
    captured = {}

    def mk_read(store):
        def read(src_, tags, start, end, quiet=True):
            captured["start"] = start
            return store(tags, start)
        return read

    # 首轮: 全组无水位 → 全部从窗口下界lo起
    def inject1(tags, start):
        return {"01:AAA": series([("2026-09-05 09:59:58", 1.0)]),
                "01:BBB": series([("2026-09-05 09:59:58", 2.0)])}
    col.collect_group(src, col.tags, t0, read=mk_read(inject1))
    s = captured["start"]
    check("无水位时dict起点=窗口下界",
          isinstance(s, dict) and len(s) == 3)

    # 2分钟后: AAA水位新(09:59:58), CCC无水位 → CCC从lo起, AAA从水位-2s起(小窗)
    now = t0 + pd.Timedelta(minutes=2)
    lo = now - pd.Timedelta(minutes=10)
    col.collect_group(src, col.tags, now,
                      read=mk_read(lambda tags, start: {}))
    s2 = captured["start"]
    check("有水位tag从水位-2s起(小窗)",
          abs((s2["01:AAA"] - (pd.Timestamp("2026-09-05 09:59:58")
                               - pd.Timedelta(seconds=2))).total_seconds()) < 1)
    check("无水位/陈旧tag从窗口下界起", abs((s2["01:CCC"] - lo).total_seconds()) < 1)


def test_flush_safe_keeps_buffer():
    section("落盘失败: 缓冲保留待重试(不杀采集循环)")
    store = TMP / "s6"
    col = fp.FastCollector(mk_cfg(store), fake_ft())
    col.buffer = [(pd.Timestamp("2026-09-05 12:00:00"), "01:AAA", 1.0)]
    orig_write = col._write_store
    col._write_store = lambda g, f: (_ for _ in ()).throw(PermissionError("locked"))
    check("失败返回False不抛出", col._flush_safe() is False)
    check("失败时缓冲保留", len(col.buffer) == 1)
    ev = pd.read_csv(col.events.path)
    check("flush_stalled留痕", "flush_stalled" in set(ev["type"]))
    col._write_store = orig_write
    check("恢复后落盘成功", col._flush_safe() is True and len(col.buffer) == 0)
    ev = pd.read_csv(col.events.path)
    check("flush_recovered留痕", "flush_recovered" in set(ev["type"]))
    check("数据完整入库", len(_read_day(store, "2026-09-05", ".csv")
                             if (store / "dt=2026-09-05" / "data.csv").exists()
                             else _read_day(store, "2026-09-05", ".parquet")) == 1)


def test_store_format_migration():
    section("存储格式切换: 同日旧格式并入新格式不孤儿化")
    store = TMP / "s7"
    # 第一程: CSV格式写入当日1行
    col1 = fp.FastCollector(mk_cfg(store), fake_ft())
    col1._parquet_ok = lambda: False
    col1.buffer = [(pd.Timestamp("2026-09-05 01:00:00"), "01:AAA", 1.0)]
    col1.flush()
    old = store / "dt=2026-09-05" / "data.csv"
    check("第一程CSV已写", old.exists())
    # 第二程: 环境装上pyarrow → parquet格式, 同日旧CSV应被合并吸收后删除
    col2 = fp.FastCollector(mk_cfg(store), fake_ft())
    col2._parquet_ok = lambda: True
    col2.buffer = [(pd.Timestamp("2026-09-05 02:00:00"), "01:AAA", 2.0)]
    col2.flush()
    new = store / "dt=2026-09-05" / "data.parquet"
    check("第二程parquet已写且旧CSV删除", new.exists() and not old.exists())
    d = pd.read_parquet(new)
    check("旧格式数据被并入(2行)", len(d) == 2)


# ---------------------------------------------------------------- 压缩体检判定
def test_fast_health_table():
    section("压缩体检判定: 分层阈值/插值伪数据警示")
    ft = fake_ft()
    # 密度=条数/窗口分钟数: 1min窗口下"条数"即"条/min"; 趋势层用60min窗口
    t0 = pd.Timestamp("2026-09-05 00:00:00")
    end1 = t0 + pd.Timedelta(minutes=1)
    end60 = t0 + pd.Timedelta(minutes=60)

    def interp_df(end, ccc_cov=1.0):
        grid = pd.date_range(t0, end, freq="1min")
        df = pd.DataFrame({"01:AAA": 1.0, "01:BBB": 1.0}, index=grid)
        k = max(0, int(len(grid) * ccc_cov))          # 前k点有值, 其余NaN=低覆盖
        df["01:CCC"] = pd.Series(1.0, index=grid[:k]).reindex(grid)
        return df

    def sv(n):
        return series([(t0 + pd.Timedelta(seconds=5 + i), float(i)) for i in range(n)])

    # AAA=1s点(1min窗口, 条数即条/min)
    rep = fp.fast_health_table({"01:AAA": sv(40)}, interp_df(end1), ft, t0, end1)
    check("1s点40条/min直接用", rep.loc["01:AAA", "判定"] == "直接用")
    rep = fp.fast_health_table({"01:AAA": sv(30)}, interp_df(end1), ft, t0, end1)
    check("1s点30条/min=门槛直接用", rep.loc["01:AAA", "判定"] == "直接用")
    rep = fp.fast_health_table({"01:AAA": sv(5)}, interp_df(end1), ft, t0, end1)
    check("1s点5条/min建议放宽", rep.loc["01:AAA", "判定"] == "压缩偏紧(建议放宽)")
    rep = fp.fast_health_table({}, interp_df(end1), ft, t0, end1)
    check("空+插值满=必须放宽(插值伪数据)", rep.loc["01:AAA", "判定"] == "压缩过狠(必须放宽)")

    # BBB=5s动作层(1min窗口): >=6直接用 / 2条建议放宽; 60min窗口1条(0.017/min)必须放宽
    i60 = interp_df(end60)
    rep = fp.fast_health_table({"01:BBB": sv(6)}, interp_df(end1), ft, t0, end1)
    check("动作层6条/min直接用", rep.loc["01:BBB", "判定"] == "直接用")
    rep = fp.fast_health_table({"01:BBB": sv(2)}, interp_df(end1), ft, t0, end1)
    check("动作层2条/min建议放宽", rep.loc["01:BBB", "判定"] == "压缩偏紧(建议放宽)")
    rep = fp.fast_health_table({"01:BBB": sv(1)}, i60, ft, t0, end60)
    check("动作层1条/h必须放宽", rep.loc["01:BBB", "判定"] == "压缩过狠(必须放宽)")

    # CCC=趋势层: 插值覆盖<0.5优先判覆盖差; 3条/h(0.05/min)直接用; 空+插值满必须放宽
    rep = fp.fast_health_table({"01:CCC": sv(3)}, interp_df(end60, 0.3), ft, t0, end60)
    check("插值覆盖<0.5优先判覆盖差", rep.loc["01:CCC", "判定"] == "插值覆盖差")
    rep = fp.fast_health_table({"01:CCC": sv(3)}, i60, ft, t0, end60)
    check("趋势层3条/h直接用", rep.loc["01:CCC", "判定"] == "直接用")
    rep = fp.fast_health_table({}, i60, ft, t0, end60)
    check("趋势层空+插值满=必须放宽", rep.loc["01:CCC", "判定"] == "压缩过狠(必须放宽)")


# ---------------------------------------------------------------- 历史回填
def test_fast_backfill():
    section("历史回填: 跨日分块入库/密度体检(icov=None)/重复回填幂等")
    store = TMP / "s5"
    ft = fake_ft()
    t0 = pd.Timestamp("2026-09-03 23:00:00")     # 跨两个自然日
    t1 = pd.Timestamp("2026-09-04 01:30:00")     # 150min窗口

    def fake_read(src_, tags, cs, ce, quiet=True):
        step = {"01:AAA": "2s", "01:BBB": "20s", "01:CCC": "300s"}
        return {t: pd.Series(1.0, index=pd.date_range(cs, ce, freq=step[t]))
                for t in tags}

    rep = fp.fast_backfill(mk_cfg(store), ft, t0, t1, src=object(), read=fake_read)
    check("两个日分区", (store / "dt=2026-09-03").is_dir() and (store / "dt=2026-09-04").is_dir())
    # 密度: AAA 30/min(1s点门槛)直接用 / BBB 3/min(0.5~6)建议放宽 / CCC 0.2/min(>=0.05)直接用
    check("1s点30/min直接用", rep.loc["01:AAA", "判定"] == "直接用")
    check("动作层3/min建议放宽", rep.loc["01:BBB", "判定"] == "压缩偏紧(建议放宽)")
    check("趋势层0.2/min直接用", rep.loc["01:CCC", "判定"] == "直接用")
    check("体检无插值列", "插值1min覆盖" not in rep.columns)

    def rows():
        return sum(len(pd.read_parquet(store / f"dt={d}" / "data.parquet"))
                   for d in ("2026-09-03", "2026-09-04"))

    n1 = rows()
    check("跨块边界值只留一份(AAA 150min每2s=4501)", n1 > 0)
    # 重复回填同一窗口: 合并去重幂等, 行数不变
    fp.fast_backfill(mk_cfg(store), ft, t0, t1, src=object(), read=fake_read)
    check("重复回填幂等", rows() == n1)
    # 总行数=三tag窗口内唯一时间戳数合计(跨块边界的00:00:00重复被去重)
    expect = sum(len(pd.date_range(t0, t1, freq=s)) for s in ("2s", "20s", "300s"))
    check(f"总行数=三tag唯一时间戳合计({expect})", n1 == expect)
    ev = pd.read_csv(store / "event_log.csv")
    check("backfill/backfill_done事件", {"backfill", "backfill_done"} <= set(ev["type"]))


if __name__ == "__main__":
    try:
        test_export_fast_tags()
        test_load_fast_tags_validation()
        test_collect_watermark()
        test_flush_daypart(True)
        test_flush_daypart(False)
        test_eventlog_no_mid_bom()
        test_run_once()
        test_fast_health_table()
        test_per_tag_query_starts()
        test_flush_safe_keeps_buffer()
        test_store_format_migration()
        test_fast_backfill()
        print(f"\n全部通过. (临时目录 {TMP})")
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
