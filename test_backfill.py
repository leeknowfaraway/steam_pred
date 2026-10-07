# -*- coding: utf-8 -*-
"""六个月历史回取(train_backfill v2)离线测试: 分块落盘/断点续取/空块跳过/
dry-run不连PI/train.py自动纳入. 全部注入fake read, 不连PI不写真实data/.

用法: python -m pytest test_backfill.py -q  (或 python test_backfill.py)
"""
import shutil
import sys
import tempfile
from pathlib import Path

import pandas as pd

import fetch_pi as fp

TMP = Path(tempfile.mkdtemp(prefix="sp_bf_"))
ORIG_ROOT = fp.ROOT


def check(name, cond):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}")
    if not cond:
        raise AssertionError(name)


def section(t):
    print(f"\n===== {t} =====")


def fake_read_factory(empty_ranges=()):
    """返回(read, calls): read按(src,tags,start,end)给合成recorded数据.
    empty_ranges内的块返回空(模拟停运期), calls记录每次调用区间."""
    calls = []

    def read(src, tags, start, end):
        calls.append((pd.Timestamp(start), pd.Timestamp(end)))
        for lo, hi in empty_ranges:
            if pd.Timestamp(start) >= lo and pd.Timestamp(end) <= hi:
                return {}          # 整块无数据
        out = {}
        idx = pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq="5min")
        for i, t in enumerate(tags):
            out[t] = pd.Series(float(i) + idx.hour, index=idx)
        return out

    return read, calls


def main():
    section("train_backfill v2: 分块落盘")
    fp.ROOT = TMP
    data_dir = TMP / "data"
    taglist = pd.DataFrame({
        "tag": ["01:AAA", "01:BBB"], "name": ["测点甲", "测点乙"],
        "grp": ["g1", "g1"], "use": ["feature"] * 2, "core": [True] * 2,
        "pri": ["P1"] * 2})
    cfg = {"pi": {"datalink_server": "1.2.3.4"}}
    start, end = pd.Timestamp("2026-03-01"), pd.Timestamp("2026-06-01")
    read, calls = fake_read_factory()
    files = fp.train_backfill(cfg, taglist, start, end, src=object(),
                              read=read, chunk_days=30)
    check("92天/30天块 -> 4个文件(含末尾小块)", len(files) == 4)
    check("文件名=recorded_01_起-止.csv(块首尾相接, 机号前缀口径)",
          files[0].name == "recorded_01_20260301-20260331.csv"
          and files[1].name == "recorded_01_20260331-20260430.csv"
          and files[3].name == "recorded_01_20260530-20260601.csv")
    d = pd.read_csv(files[0], encoding="utf-8-sig")
    check("首块网格=30天x1440+边界分钟", len(d) == 30 * 1440 + 1)
    check("列=ts+2测点", list(d.columns) == ["ts", "01:AAA", "01:BBB"])
    check("ts格式秒精度", d["ts"].iloc[0].endswith(":00:00"))
    check("预热行已裁(cs行起)", d["ts"].iloc[0].startswith("2026-03-01 00:00"))

    section("断点续取: 重跑0次查询")
    read2, calls2 = fake_read_factory()
    files2 = fp.train_backfill(cfg, taglist, start, end, src=object(),
                               read=read2, chunk_days=30)
    check("read未被调用(全部跳过)", len(calls2) == 0)
    check("仍返回4个文件", len(files2) == 4)

    section("断点续取: 删1块后只补该块")
    files[1].unlink()
    read3, calls3 = fake_read_factory()
    fp.train_backfill(cfg, taglist, start, end, src=object(),
                      read=read3, chunk_days=30)
    check("只重取被删的1块", len(calls3) == 1
          and calls3[0][0] == pd.Timestamp("2026-03-30 23:30"))  # 块起点前移30min预热
    check("被删块已恢复", (data_dir / "recorded_01_20260331-20260430.csv").exists())

    section("空块不落盘")
    for f in data_dir.glob("recorded_01_*.csv"):
        f.unlink()
    empty = (pd.Timestamp("2026-03-30"), pd.Timestamp("2026-04-30"))
    read4, calls4 = fake_read_factory(empty_ranges=(empty,))
    files4 = fp.train_backfill(cfg, taglist, start, end, src=object(),
                               read=read4, chunk_days=30)
    check("空块被跳过 -> 3个文件", len(files4) == 3
          and not (data_dir / "recorded_01_20260331-20260430.csv").exists())

    section("dry-run: 不连PI不落盘")
    files5 = fp.train_backfill(cfg, taglist, start, end, src=None,
                               read=None, chunk_days=30, dry_run=True)
    check("返回4块计划", len(files5) == 4)
    check("data目录无新增", len(list(data_dir.glob("recorded_01_*.csv"))) == 3)

    section("train.py自动纳入(discover_data_archives)")
    import train
    found = train.discover_data_archives(root=TMP)
    names = [Path(p).name for p in found]
    check("recorded_*.csv全部发现", all(n in names for n in
          ["recorded_01_20260301-20260331.csv", "recorded_01_20260530-20260601.csv"]))
    check("发现结果有序稳定", names == sorted(names))

    section("no-resume强制重取")
    read6, calls6 = fake_read_factory()
    fp.train_backfill(cfg, taglist, start, end, src=object(),
                      read=read6, chunk_days=30, resume=False)
    check("4块全部重查", len(calls6) == 4)

    section_max_collect()

    print("\n全部通过")
    fp.ROOT = ORIG_ROOT
    shutil.rmtree(TMP, ignore_errors=True)


def section_max_collect():
    """recorded_values的-11091二分重试: fake AF SDK(模块注入), 不连PI.

    dense点: 窗>48h抛[-11091](模拟超ArcMaxCollect), 8天窗应二分为4x2天取全;
    net点: 非11091错误仍走原"跳过"路径; insane点: 1小时窗仍超上限 -> 放弃跳过.
    """
    import types

    section("recorded_values: -11091超ArcMaxCollect二分窗口重试")
    mod = types.ModuleType("OSIsoft.AF.Data")
    mod.AFBoundaryType = types.SimpleNamespace(Inside="Inside")
    sys.modules["OSIsoft.AF.Data"] = mod
    try:
        calls = []

        class _FT:                       # AFTime.LocalTime.ToString("yyyy-MM-dd ...")
            def __init__(self, ts):
                self._ts = ts

            def ToString(self, fmt):
                return f"{self._ts:%Y-%m-%d %H:%M:%S}"

        class _V:
            def __init__(self, ts, v=1.0):
                self.IsGood, self.Value = True, v
                self.Timestamp = types.SimpleNamespace(LocalTime=_FT(ts))

        class _Pt:
            def __init__(self, mode):
                self.mode = mode

            def RecordedValues(self, tr, *a):
                t0, t1 = pd.Timestamp(tr[0]), pd.Timestamp(tr[1])
                calls.append((self.mode, t0, t1))
                span_h = (t1 - t0).total_seconds() / 3600
                if self.mode == "neterr":
                    raise RuntimeError("PIException: [-10205] 连接失败")
                if self.mode == "insane" or span_h > 48:
                    raise RuntimeError("PIException: [-11091] Event collection "
                                       "exceeded the maximum allowed")
                return [_V(ts) for ts in pd.date_range(t0, t1, freq="30min")]

        pts = {"01:DENSE": _Pt("dense"), "01:NET": _Pt("neterr"),
               "01:INSANE": _Pt("insane")}
        src = types.SimpleNamespace(_AFTimeRange=lambda a, b: (a, b),
                                    _point=lambda t: pts[t])
        out = fp.recorded_values(src, list(pts), "2026-03-01", "2026-03-09")

        dense_win = {(t0, t1) for m, t0, t1 in calls if m == "dense"}
        check("8天窗二分为1+2+4共7个查询窗口", len(dense_win) == 7)
        quarters = sorted((t0, t1) for m, t0, t1 in calls
                          if m == "dense" and t1 - t0 == pd.Timedelta(days=2))
        check("2天子窗4个且首尾相接铺满整窗",
              len(quarters) == 4
              and quarters[0][0] == pd.Timestamp("2026-03-01")
              and quarters[-1][1] == pd.Timestamp("2026-03-09")
              and all(quarters[i][1] == quarters[i + 1][0] for i in range(3)))
        check("dense点数据取全(385个唯一时间戳)", len(out.get("01:DENSE", [])) == 385)
        check("首末时间戳即窗口边界",
              str(out["01:DENSE"].index[0]).startswith("2026-03-01")
              and str(out["01:DENSE"].index[-1]).startswith("2026-03-09"))
        check("非11091错误仍跳过不炸", "01:NET" not in out)
        check("1小时窗仍超上限时放弃跳过", "01:INSANE" not in out)
    finally:
        del sys.modules["OSIsoft.AF.Data"]


def test_train_backfill_v2():
    main()


if __name__ == "__main__":
    main()
