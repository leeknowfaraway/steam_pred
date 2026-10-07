# -*- coding: utf-8 -*-
"""PI 原始值(recorded)取数程序: 历史回填 + 测点健康体检.

为什么用 recorded 而不是插值:
  PI 导出的 1 分钟插值数据存在阶梯伪影(同源两口径相关性仅 0.85),
  是主汽温静态模型跨期劣化的根源. 本程序取 RecordedValues 原始归档值,
  在 1 分钟网格上前向填充(限有限时长), 得到"真实状态台阶":
    - 模拟量: 去掉插值伪造的斜坡, 保留真实采样保持形态;
    - 数字量(吹灰程控/摆角投入): 插值对 0/1 状态毫无意义, recorded+ffill 才是正确口径.

三种用途:
  1) 回填 history/rolling.csv —— 训练历史用原始值重建, 新积累数据质量直接高一级
     (回填行在时间戳重叠处覆盖旧行, 列取并集, 与 predict_live.append_history 同口径);
  2) 全清单测点健康体检 —— 哪些 tag 取不到/质量差/疑似冻结, 上电厂新机器一键排障;
  3) 单点/全清单导出 CSV —— 调试与离线分析.

用法(依赖与 pi.mode=afsdk 相同: pythonnet + 本机PI客户端; 自检 python pi_source.py --diagnose):
  python fetch_pi.py --days 7                       # 回填最近7天原始值 → history/rolling.csv
  python fetch_pi.py --start 2026-08-25 --end 2026-09-01
  python fetch_pi.py --dry-run --days 3             # 只取数看统计, 不写rolling
  python fetch_pi.py --health                       # 全清单体检(默认近24h) → reports/tag_health_*.csv
  python fetch_pi.py --health --days 3
  python fetch_pi.py --tag 01:GENMW --days 2 --out genmw.csv   # 单点导出(调试)
  python fetch_pi.py --train-backfill --days 60     # recorded回填训练CSV → data/(去阶梯伪影,
                                                    # train.py自动纳入; 不动rolling无需停实时端)

快层采集试点(阶段1, 2026-09-05; 1min训练管线不受影响):
  python fetch_pi.py --export-fast-tags             # 双层清单xlsx → fast_tags.csv(快层唯一读取源)
  python fetch_pi.py --fast-once                    # 单轮收数+落盘(冒烟, 默认回看10min)
  python fetch_pi.py --fast                         # 快层循环采集(Ctrl+C停): 49点=47x5s+喷后A/Bx1s
  python fetch_pi.py --fast --fast-minutes 30       # 限时试点30分钟
  python fetch_pi.py --fast-health --days 1         # 快层压缩体检 → reports/ 需热工放宽清单
  python fetch_pi.py --fast-backfill --days 14      # 历史recorded回填store(阶段2标定不等在线积累)
"""
import argparse
import csv
import os
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

from units import unit_prefix

ROOT = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) \
    else Path(__file__).resolve().parent
ROLLING = ROOT / "history" / "rolling.csv"


def load_cfg():
    return yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))


# ---------------------------------------------------------------- AF SDK原始值取数
def recorded_values(src, tags, start, end, quiet=False):
    """逐 tag 取 RecordedValues 原始归档值(过滤坏质量/数字状态), 返回 {tag: Series}.

    start可为标量, 也可为{tag: 起始时间}(快层增量读用): 每tag只查自己的小窗,
    不因组内个别趋势层测点水位陈旧就让全组重读整窗.

    复用 pi_source.AfSdkSource 的连接与 PIPoint 解析缓存; 时间戳口径与
    实时取数一致(LocalTime, 秒精度), 原始时间(含秒)保留, 由网格化统一对齐.
    连续3个tag失败(含FindPIPoint解析失败)视为断连特征: 重连一次并对当前tag
    重试一次 —— 只统计调用失败的话, 断链期所有点批量解析失败进_missing时,
    永远走不到重连, 采集进程看似存活实际零收数.
    quiet=True 供快层循环调用(每5s一轮, 不打进度).
    """
    from OSIsoft.AF.Data import AFBoundaryType   # AfSdkSource初始化时已加载AFSDK程序集

    default_start = min(start.values()) if isinstance(start, dict) else start

    def _call(pt, tr):
        err = None
        for args in ((tr, AFBoundaryType.Inside, "", False),
                     (tr, AFBoundaryType.Inside, None, False)):   # 老版本SDK重载差异
            try:
                # 优先PIPoint实例方法(与pi_source._fetch同款): pythonnet 3.1下
                # pt.Data成员暴露有已知兼容问题(现场实测AttributeError)
                try:
                    return pt.RecordedValues(*args)
                except AttributeError:
                    return pt.Data.RecordedValues(*args)
            except Exception as e:
                err = e
        raise err

    def _collect(pt, t0, t1, tag="", depth=0):
        """单tag单窗RecordedValues; -11091(事件数超服务端ArcMaxCollect上限)二分窗口重试.

        高密度tag(exception压缩放宽/秒级归档)整月窗单次调用事件数超PI服务端
        ArcMaxCollect上限会抛-11091, 直接跳过的话块文件照常落盘、断点续取
        又会跳过该块, 该tag该月数据永久缺失 —— 二分窗后每段独立调用即可低于
        上限. 分界点事件两窗各含一次, 后续按时间戳建字典天然去重, 无害.
        """
        t0, t1 = pd.Timestamp(t0), pd.Timestamp(t1)
        try:
            return _call(pt, src._AFTimeRange(str(t0), str(t1)))
        except Exception as e:
            span = t1 - t0
            if ("-11091" not in str(e) or depth >= 10
                    or span <= pd.Timedelta(hours=1)):
                raise
            if depth == 0:
                print(f"  [info] {tag}: 单窗事件数超服务端上限(-11091), 二分窗口重取")
            mid = t0 + span / 2
            return list(_collect(pt, t0, mid, tag, depth + 1)) \
                 + list(_collect(pt, mid, t1, tag, depth + 1))

    out = {}
    n_fail = 0     # 连续失败计数(只在成功时清零): 达到阈值触发重连
    for i, t in enumerate(tags, 1):
        s0 = start.get(t, default_start) if isinstance(start, dict) else start
        pt = src._point(t)
        if pt is None:
            n_fail += 1   # 解析失败同样计入: 半开连接下批量FindPIPoint失败不抛异常
            if n_fail >= 3:
                n_fail = 0
                try:
                    src._connect(force=True)   # 清_missing与点缓存后重试
                    pt = src._point(t)
                except Exception as e:
                    print(f"  [warn] {t}: 重连失败({type(e).__name__}: {str(e)[:80]})")
            if pt is None:
                continue
        vals = None
        last_err = None
        try:
            vals = _collect(pt, s0, end, t)
            n_fail = 0
        except Exception as e:
            last_err = e
            n_fail += 1
            if n_fail >= 3:    # 连续失败=断连特征: 强制重连清缓存后对当前tag重试一次
                n_fail = 0
                try:
                    src._connect(force=True)   # force: 半开连接下IsConnected仍True也要重连
                    pt2 = src._point(t)
                    if pt2 is not None:
                        vals = _collect(pt2, s0, end, t)
                        n_fail = 0
                except Exception as e2:
                    last_err = e2
        if vals is None:
            print(f"  [warn] {t}: RecordedValues调用失败"
                  f"({type(last_err).__name__}: {str(last_err)[:100]}), 跳过")
            continue
        s = {}
        for v in vals:
            try:
                if not v.IsGood:
                    continue
                ts = pd.Timestamp(v.Timestamp.LocalTime.ToString("yyyy-MM-dd HH:mm:ss"))
                s[ts] = float(v.Value)
            except (TypeError, ValueError):
                continue   # 数字状态/枚举等非数值
        if s:
            ser = pd.Series(s).sort_index()
            out[t] = ser[~ser.index.duplicated(keep="last")]
        if i % 25 == 0 or i == len(tags):
            if not quiet:
                print(f"  已取 {i}/{len(tags)} 个测点")
    return out


def to_minute_grid(raw, tags, start, end, ffill_limit=30):
    """原始值 → 1分钟网格宽表: 每个网格点取"该时刻仍有效的最近原始值".

    ffill_limit: 前向填充上限(分钟). 超过该时长无新原始值则置NaN,
    避免停机/断链期把陈旧状态无限外推(与插值伪影的本质区别所在).
    """
    grid = pd.date_range(pd.Timestamp(start).floor("1min"),
                         pd.Timestamp(end).floor("1min"), freq="1min")
    cols = {}
    for t in tags:
        s = raw.get(t)
        if s is None:
            cols[t] = pd.Series(float("nan"), index=grid)
        else:
            cols[t] = s.reindex(grid, method="ffill", limit=ffill_limit)
    df = pd.DataFrame(cols, index=grid)
    df.index.name = "ts"
    return df


def merge_rolling(df):
    """recorded 宽表合并进 history/rolling.csv: 时间戳重叠处以 recorded 为准.

    列取并集(清单扩点后旧行新列补NaN), 整文件重写 —— rolling.csv 是
    train.py 重训与 live_ui --auto-retrain-days 的唯一数据源, 结构必须始终完整.
    重写走"临时文件+os.replace"原子替换: 中途断电/被杀不会留下半截文件.
    注意: 与实时程序并发运行时请先停实时端(无跨进程文件锁, 并发写会互相覆盖).
    """
    if ROLLING.exists():
        old = pd.read_csv(ROLLING)
        old.columns = ["ts"] + list(old.columns[1:])   # 兼容早期无名列头
        old["ts"] = pd.to_datetime(old["ts"], format="mixed")   # 兼容遗留日期省略行
        old = old.set_index("ts")
        merged = pd.concat([old, df])                  # recorded在后, 重叠处覆盖旧行
        merged = merged[~merged.index.duplicated(keep="last")].sort_index()
    else:
        merged = df.sort_index()
    ROLLING.parent.mkdir(exist_ok=True)
    merged.index.name = "ts"
    tmp = ROLLING.with_suffix(".csv.tmp")
    merged.to_csv(tmp, encoding="utf-8-sig", date_format="%Y-%m-%d %H:%M:%S")
    os.replace(tmp, ROLLING)
    return merged


def coverage_report(df, taglist):
    """回填结果统计: 总覆盖率 + 覆盖最差的测点(排障指引)."""
    cov = df.notna().mean().sort_values()
    print(f"\n网格行数: {len(df)}, 时间范围: {df.index.min()} ~ {df.index.max()}")
    print(f"测点平均覆盖率: {cov.mean():.1%}, 完全无数据: {(cov == 0).sum()}个")
    if (cov < 0.5).any():
        names = dict(zip(taglist["tag"].astype(str), taglist["name"]))
        low = cov[cov < 0.5]
        print("覆盖<50%的测点(检查点名/权限/该时段是否投运):")
        for t, c in low.items():
            print(f"  {t:<22} {c:>5.0%}  {names.get(t, '')}")
    return cov


# ---------------------------------------------------------------- 测点健康体检
def health_check(raw, tags, start, end, ffill_limit):
    """全清单体检: 每 tag 原始记录数/网格覆盖率/不同值数/最新滞后, 分类输出.

    滞后相对取数范围结束时间计算(默认end=now即实时体检; 对历史区间体检同样有意义).
    """
    grid = pd.date_range(pd.Timestamp(start).floor("1min"),
                         pd.Timestamp(end).floor("1min"), freq="1min")
    rows = []
    for t in tags:
        s = raw.get(t)
        if s is None or len(s) == 0:
            rows.append(dict(tag=t, 状态="取不到", 原始记录数=0, 覆盖率=0.0,
                             不同值数=0, 最新滞后分钟=""))
            continue
        on_grid = s.reindex(grid, method="ffill", limit=ffill_limit)
        cov = float(on_grid.notna().mean())
        nuniq = int(on_grid.nunique())
        lag = (pd.Timestamp(end) - s.index.max()).total_seconds() / 60.0
        if lag > 120:
            st = "数据滞后"     # 最新原始记录落后: 断链/停记(数字量久未变也会落此, 亦有提示价值)
        elif nuniq <= 1:
            st = "疑似冻结"
        elif cov < 0.5:
            st = "质量差"
        else:
            st = "正常"
        rows.append(dict(tag=t, 状态=st, 原始记录数=len(s), 覆盖率=round(cov, 3),
                         不同值数=nuniq, 最新滞后分钟=round(lag, 1)))
    return pd.DataFrame(rows).set_index("tag")


# ---------------------------------------------------------------- 快层采集试点(阶段1)
# 双层架构(2026-09-05定稿v3): 1min训练管线不动; 快层49点(P0动作23+P1观察8+趋势18)
# 增量读RecordedValues(45点x5s + 再热喷水出口A/B两点x1s), 供阶段2 watchdog事件检测
# 与advisor即时重算. 试点数据落地 output/fast/ 按天Parquet + event_log.csv, 不回写rolling.
FAST_TAGS_CSV = ROOT / "fast_tags.csv"
TIER_NAMES = {"P0": "P0动作层", "P1": "P1观察层", "TREND": "趋势层"}


def _find_fast_xlsx():
    """定位双层采集清单xlsx: 根目录取文件名版本号最新的一版(定稿v3是唯一存留版本).
    版本号按数值比较: 字典序会把v10排在v3之前('1'<'3'), 静默用过期清单."""
    import re

    def _vnum(p):
        m = re.search(r"_v(\d+)\.xlsx$", p.name)
        return int(m.group(1)) if m else -1
    cands = sorted(ROOT.glob("测点双层采集清单_*.xlsx"), key=_vnum)
    if not cands:
        raise SystemExit(
            f"未找到 测点双层采集清单_*.xlsx(在{ROOT}). 可用 --fast-tags-xlsx 指定路径")
    return cands[-1]


def export_fast_tags(xlsx_path=None):
    """双层采集清单xlsx(方案文档) -> fast_tags.csv(程序唯一读取源).

    xlsx是人工维护的定稿文档, 布局可能调整, 解析只依赖表头行"测点Tag/测点描述/
    采样口径"定位; 数据行以 tag 机号前缀识别(读config unit_prefix, 默认"01:").
    采样口径含"1s"判1s点, 其余5s.
    与 taglist_u1.csv 交叉校验: 快层点不在taglist中的给出警告(不阻断, EXTRA点
    曾陆续补入, 以xlsx为准).
    """
    p = Path(xlsx_path) if xlsx_path else _find_fast_xlsx()
    pre = unit_prefix(load_cfg()) + ":"
    rows = []
    ex = pd.ExcelFile(p)
    for sn in ex.sheet_names:
        if "快层" not in sn:
            continue
        tier = "P1" if "P1" in sn else ("P0" if "P0" in sn else "TREND")
        df = ex.parse(sn, header=None, dtype=str).fillna("")
        cols = None
        for r in range(len(df)):
            row = df.iloc[r].tolist()
            if "测点Tag" in row:
                cols = {h: row.index(h) for h in ("测点Tag", "测点描述", "采样口径") if h in row}
                # 三列齐备才算定位到表头: 缺"采样口径"会把1s点静默降级成5s
                # (喷后A/B的核心价值失效且无任何提示), 缺"测点描述"则裸KeyError
                if len(cols) < 3:
                    raise SystemExit(
                        f"{p.name}[{sn}] 表头缺列: 测点Tag/测点描述/采样口径"
                        f"三列都必须存在(实际只找到{sorted(cols)}). xlsx布局调整后"
                        f"请同步修表头, 或用 --fast-tags-xlsx 指定旧版清单")
                continue
            if not cols:
                continue
            tag = str(row[cols["测点Tag"]]).strip()
            if not tag.startswith(pre):
                continue
            spec = str(row[cols["采样口径"]])
            rows.append(dict(tier=tier, tier_name=TIER_NAMES[tier], tag=tag,
                             name=str(row[cols["测点描述"]]).strip(),
                             sample_sec=1 if "1s" in spec else 5))
    if not rows:
        raise SystemExit(f"{p} 中未解析到任何快层测点(检查表头是否含'测点Tag')")
    ft = pd.DataFrame(rows).drop_duplicates("tag")
    _out = _fast_tags_path(load_cfg())
    ft.to_csv(_out, index=False, encoding="utf-8-sig")

    cfg = load_cfg()
    taglist = pd.read_csv(ROOT / cfg["paths"]["taglist"])
    known = set(taglist["tag"].astype(str))
    miss = [t for t in ft["tag"] if t not in known]
    n1 = int((ft["sample_sec"] == 1).sum())
    print(f"-> {_out.name}: 共{len(ft)}点 = {len(ft) - n1}x5s + {n1}x1s")
    print(ft.groupby(["tier_name", "sample_sec"]).size().to_string())
    if miss:
        print(f"[warn] {len(miss)}个快层点不在{cfg['paths']['taglist']}中(不影响采集, "
              f"但1min训练管线吃不到): {', '.join(miss)}")
    return ft


def _fast_tags_path(cfg) -> Path:
    """快层清单路径: config fast.tags_csv优先(2号机=fast_tags_u2.csv),
    缺省FAST_TAGS_CSV模块常量(1号机口径, 测试可改写做沙箱)."""
    key = (cfg.get("fast") or {}).get("tags_csv")
    return ROOT / str(key) if key else FAST_TAGS_CSV


def load_fast_tags(path=None, prefix=None):
    """读快层清单csv(唯一读取源, 防抄错点名——与taglist哲学一致).

    prefix缺省按config unit_prefix; 路径缺省按config fast.tags_csv
    (2号机=config_u2.yaml里指定fast_tags_u2.csv).
    """
    cfg = load_cfg()
    pre = prefix or unit_prefix(cfg)
    p = Path(path) if path else _fast_tags_path(cfg)
    if not p.exists():
        raise SystemExit(f"未找到快层清单 {p}. 先运行: python fetch_pi.py --export-fast-tags")
    ft = pd.read_csv(p)
    need = {"tier", "tag", "name", "sample_sec"}
    if not need.issubset(ft.columns):
        raise SystemExit(f"{p} 列缺失({sorted(need - set(ft.columns))}), 请重新 --export-fast-tags")
    bad = ft[~ft["tag"].astype(str).str.startswith(pre + ":")]
    if len(bad):
        raise SystemExit(f"{p} 存在异常tag行(机号前缀应为{pre}:):\n{bad.to_string()}")
    return ft


class EventLog:
    """event_log.csv: 采集器运行事件留痕(阶段2 watchdog事件将沿用同一文件与格式).

    追加写, 首写带表头. 编码坑(rolling追加同款教训): utf-8-sig在追加模式下
    每次都会往中段写BOM, 因此只有空文件用utf-8-sig(Excel直开友好), 追加用utf-8.
    """

    FIELDS = ["ts", "type", "tag", "detail"]

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, type_, tag="", detail=""):
        # 占用容错: event_log.csv被运行人员用Excel打开期间, 事件写入抛
        # PermissionError会穿透杀死整个采集循环(与data文件同目录, 常被查看)
        try:
            first = not self.path.exists() or self.path.stat().st_size == 0
            with open(self.path, "a", encoding="utf-8-sig" if first else "utf-8",
                      newline="") as f:
                w = csv.writer(f)
                if first:
                    w.writerow(self.FIELDS)
                w.writerow([f"{pd.Timestamp.now():%Y-%m-%d %H:%M:%S}", type_, tag, detail])
        except Exception as e:
            print(f"[fast] event_log写入失败(被占用?): {e}")


class FastCollector:
    """快层增量采集器: 周期收新RecordedValues -> 按天Parquet分区 + event_log.

    增量读(PI负载可忽略的前提, 2026-09-05论证): 每tag记水位(已入库最新事件ts),
    每轮只取(水位-2s, now], 查询起点被 fast.window_min 上界截断 —— 永不整窗
    重读; 采集端轮询周期不影响归档密度(exception压缩决定), 只影响检测时延.
    1s组(喷后A/B)每秒收, 其余点每 poll_sec 收; 崩溃/重启最多回看 window_min.
    """

    OVERLAP_SEC = 2.0        # 与上轮窗口重叠(防边界丢事件), 靠水位比较去重
    SUSPECT_ROUNDS = 6       # 连续N个5s轮全组无新值 -> connection_suspect(仅留痕)
    BUFFER_MAX = 500_000     # 落盘长期失败时的缓冲上限(~2个1s点跑4天), 防无界增长

    def __init__(self, cfg, ft):
        fast = cfg.get("fast") or {}
        self.poll_sec = float(fast.get("poll_sec", 5))
        self.window_min = float(fast.get("window_min", 10))
        self.flush_sec = float(fast.get("flush_sec", 30))
        self.gap_sec = float(fast.get("gap_sec", 120))
        self.store_dir = ROOT / str(fast.get("store_dir", "output/fast"))
        self.ft = ft
        self.tags = [str(t) for t in ft["tag"]]
        self.tags_1s = [str(t) for t in ft.loc[ft["sample_sec"] == 1, "tag"]]
        self.tags_poll = [str(t) for t in ft.loc[ft["sample_sec"] != 1, "tag"]]
        self.watermarks = {}   # tag -> 已入库最新事件ts
        self.buffer = []       # [(ts, tag, value)] 落盘缓冲
        self._ext = None       # 存储格式(首次flush时锁定): 中途切换会把同日旧格式文件孤儿化
        self._seen = set()
        self._empty_rounds = 0
        self._suspect = False
        self._flush_fail = False
        self.events = EventLog(self.store_dir / "event_log.csv")

    # -- 取数 -------------------------------------------------------------
    def collect_group(self, src, tags, now, read=None):
        """一组tag增量收数: 每tag独立查询起点=max(窗口下界, 水位-2s), 返回新增行数.

        按tag各自小窗查询(而非全组共用最老水位的统一起点): 趋势层温度点稳态下
        recorded本就稀疏(系统自己的健康标准也只要求3条/h), 水位常态性老于
        window_min —— 共用组起点会让最陈旧的那个水位替全组45点每5s重读整10分钟
        窗, "增量读PI负载可忽略"的前提被打破. read参数供测试注入, 生产=recorded_values."""
        if not tags:
            return 0
        read = read or recorded_values
        lo = now - pd.Timedelta(minutes=self.window_min)
        starts = {}
        for t in tags:
            wm = self.watermarks.get(t)
            starts[t] = max(lo, wm - pd.Timedelta(seconds=self.OVERLAP_SEC)) \
                if wm is not None else lo
        raw = read(src, tags, starts, now, quiet=True)
        n_new = 0
        for t in tags:
            s = raw.get(t)
            if s is None or len(s) == 0:
                continue
            wm = self.watermarks.get(t)
            if wm is not None:
                s = s[s.index > wm]
                if len(s) == 0:
                    continue
                gap = (s.index.min() - wm).total_seconds()
                if gap > self.gap_sec:
                    self.events.log("watermark_gap", t,
                                    f"水位{wm} -> 新值{s.index.min()} 缺口{gap:.0f}s")
            else:
                self.events.log("first_value", t,
                                f"{len(s)}条至{s.index.max():%H:%M:%S}")
            self.watermarks[t] = s.index.max()
            self._seen.add(t)
            for ts, v in s.items():
                self.buffer.append((ts, t, float(v)))
            n_new += len(s)
        return n_new

    # -- 落盘 -------------------------------------------------------------
    def _parquet_ok(self):
        try:
            import pyarrow  # noqa: F401
            return True
        except ImportError:
            return False

    def _read_store(self, f):
        if f.suffix == ".parquet":
            return pd.read_parquet(f)
        return pd.read_csv(f, parse_dates=["ts"])

    def _write_store(self, g, f):
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.parent / (f.name + ".tmp")
        if f.suffix == ".parquet":
            g.to_parquet(tmp, index=False)
        else:
            g.to_csv(tmp, index=False, encoding="utf-8-sig",
                     date_format="%Y-%m-%d %H:%M:%S")
        os.replace(tmp, f)

    def flush(self):
        """缓冲按事件ts的日期分组写入当天文件(dt=YYYY-MM-DD/data.parquet).

        与当日旧文件合并去重(ts,tag取后写值)后原子替换. 无pyarrow自动降级
        每日CSV(试点数据量~1MB/天, 重写整文件代价可忽略). 返回本次落盘行数(=缓冲行数).
        存储格式在首次flush锁定; 此后若环境变化(装/卸pyarrow)导致实际格式与当日
        旧文件不同, 旧文件被读入合并并在写入成功后删除, 不孤儿化同日历史.
        """
        if not self.buffer:
            return 0
        if self._ext is None:
            self._ext = ".parquet" if self._parquet_ok() else ".csv"
        n_buf = len(self.buffer)
        df = pd.DataFrame(self.buffer, columns=["ts", "tag", "value"])
        df["ts"] = pd.to_datetime(df["ts"])
        df["date"] = df["ts"].dt.strftime("%Y-%m-%d")
        n = 0
        for day, g in df.groupby("date"):
            g = g[["ts", "tag", "value"]]
            f = self.store_dir / f"dt={day}" / ("data" + self._ext)
            other = self.store_dir / f"dt={day}" / (
                "data.csv" if self._ext == ".parquet" else "data.parquet")
            if f.exists():
                g = pd.concat([self._read_store(f), g], ignore_index=True)
            merged_old = False
            if other.exists():
                try:   # 存储格式切换: 当日旧格式数据并入本格式
                    g = pd.concat([self._read_store(other), g], ignore_index=True)
                    merged_old = True
                except Exception as e:
                    # 旧文件不可读(如崩溃残留的半写文件): 不并入也不删除,
                    # 留待人工恢复 —— "放弃合并却删除"会销毁唯一副本
                    self.events.log("merge_old_format", day,
                                    f"旧格式文件不可读已保留: {type(e).__name__}")
            g["ts"] = pd.to_datetime(g["ts"])   # CSV降级读回为object, 统一类型
            g = g.drop_duplicates(["ts", "tag"], keep="last").sort_values(
                ["ts", "tag"], ignore_index=True)
            self._write_store(g, f)
            if other.exists() and merged_old:
                try:
                    other.unlink()
                except OSError:
                    pass
            n += len(g)
        self.buffer.clear()
        return n_buf

    def _flush_safe(self):
        """落盘兜底: 失败(如当日文件被Excel/杀毒软件临时锁住)不清缓冲不抛出,
        保留到下轮重试 —— flush的合并去重幂等, 重试无副作用; 失败让异常冒出
        会杀死整个采集循环, 试点期间文件被占用一整天=采集静默停运一整天."""
        try:
            self.flush()
            if self._flush_fail:
                self.events.log("flush_recovered", detail="落盘恢复")
            self._flush_fail = False
            return True
        except Exception as e:
            if not self._flush_fail:
                self._flush_fail = True
                self.events.log("flush_stalled",
                                detail=f"落盘失败保留缓冲待重试: {type(e).__name__}: {str(e)[:120]}")
            return False

    def store_rows(self):
        """存档全部日分区的合计行数(停止时统计口径, 读回开销~1MB/天可忽略).
        只认data.parquet/data.csv精确名: glob data.*会把切换期残留的.tmp与
        双格式并存文件计入, 统计翻倍或误读."""
        n = 0
        for d in self.store_dir.glob("dt=*"):
            if not d.is_dir():
                continue
            for f in (d / "data.parquet", d / "data.csv"):
                if f.exists():
                    try:
                        n += len(self._read_store(f))
                    except Exception:
                        pass
        return n

    # -- 主循环 -----------------------------------------------------------
    def run(self, src, minutes=None, once=False):
        """循环采集; once=True单轮全量收数+落盘(冒烟). Ctrl+C安全退出(先落盘)."""
        storage = "parquet" if self._parquet_ok() else "csv(降级,无pyarrow)"
        self.events.log("start", detail=(
            f"{len(self.tags)}点={len(self.tags_poll)}x{self.poll_sec:.0f}s+"
            f"{len(self.tags_1s)}x1s 窗口{self.window_min:.0f}min 存储{storage}"))
        print(f"[fast] 启动: {len(self.tags)}点={len(self.tags_poll)}x{self.poll_sec:.0f}s"
              f"+{len(self.tags_1s)}x1s, 存储 {self.store_dir}({storage}), Ctrl+C停止")
        step = max(1, int(round(self.poll_sec)))
        t_end = time.time() + minutes * 60 if minutes else None
        i, total = 0, 0
        last_flush, last_beat = time.time(), time.time()
        try:
            while True:
                now = pd.Timestamp.now()
                due = list(self.tags_1s)
                if i % step == 0 or once:
                    due += self.tags_poll
                n = self.collect_group(src, due, now)
                total += n
                if len(self.buffer) > self.BUFFER_MAX:
                    # 落盘长期失败(文件被长期独占)时缓冲不能无界增长:
                    # 丢最旧并留痕(新数据价值高于旧数据, 水位已推进不会重收)
                    drop = len(self.buffer) - self.BUFFER_MAX
                    del self.buffer[:drop]
                    self.events.log("buffer_overflow",
                                    detail=f"落盘持续失败, 丢弃最旧{drop}行")
                if i % step == 0 and not once:
                    self._watch_empty_rounds(n, len(due))
                if time.time() - last_flush >= self.flush_sec or once:
                    self._flush_safe()
                    last_flush = time.time()
                if time.time() - last_beat >= 60:
                    lag = (now - max(self.watermarks.values())).total_seconds() \
                        if self.watermarks else float("nan")
                    print(f"[fast] {now:%H:%M:%S} 累计{total}行 缓冲{len(self.buffer)}"
                          f" 最新事件滞后{lag:.0f}s")
                    last_beat = time.time()
                if once or (t_end and time.time() >= t_end):
                    break
                i += 1
                time.sleep(max(0.05, 1.0 - time.time() % 1.0))   # 对齐下一整秒
        except KeyboardInterrupt:
            print("\n[fast] 收到停止信号, 落盘退出...")
        finally:
            # 落盘失败也不让异常吞掉stop事件; 缓冲保留在collector对象里, 进程
            # 存活时下轮仍会重试(once/minutes形态则是尽力而为)
            self._flush_safe()
            n_stored = self.store_rows()
            self.events.log("stop", detail=f"累计收数{total}行, 存档共{n_stored}行")
            print(f"[fast] 停止: 本程累计收数{total}条, 存档共{n_stored}行 -> {self.store_dir}")

    def _watch_empty_rounds(self, n, due_len):
        """连续多轮全组零新增疑似断连(稳态温度recorded稀疏, 但P0流量/压力/
        GENMW每秒微动, 5s轮全组零条30s几乎必为连接问题)——仅留痕不报警."""
        if n == 0 and due_len == len(self.tags):
            self._empty_rounds += 1
            if self._empty_rounds == self.SUSPECT_ROUNDS and not self._suspect:
                self._suspect = True
                self.events.log("connection_suspect",
                                detail=f"连续{self._empty_rounds}轮无任何新值")
        else:
            if self._suspect:
                self.events.log("recovery", detail=f"恢复收数(本轮{n}条)")
            self._suspect = False
            self._empty_rounds = 0


# ---------------------------------------------------------------- 快层压缩体检
def _fast_thr(tier, sec):
    """分层密度门槛(条/min): (直接用, 必须放宽下限). 清单v3+2026-09-05论证."""
    if sec == 1:                      # 1s点(喷后A/B): advisor闭环确认要求最高
        return 30.0, 1.0
    if tier != "TREND":               # 5s动作层(P0/P1): 阶跃/操作动作检测
        return 6.0, 0.5
    return 0.05, 0.01                 # 趋势层温度: 稳态变化才归档, 判"持续有更新"


def _fast_verdict(tier, sec, rpm, icov):
    """单点判定; icov=None跳过插值覆盖检查(历史回填无插值对照时用)."""
    ok, lo = _fast_thr(tier, sec)
    if icov is not None and icov < 0.5:
        return "插值覆盖差", "查点名/权限/断链"
    if rpm < lo:
        return "压缩过狠(必须放宽)", f"申请放宽exception压缩(目标>={lo}条/min)"
    if rpm < ok:
        return "压缩偏紧(建议放宽)", f"建议放宽exception压缩(目标>={ok}条/min)"
    return "直接用", ""


def fast_health_table(raw, interp, ft, start, end):
    """快层压缩体检表(纯计算, IO在main): recorded密度 vs 1min插值覆盖.

    判定阈值分层(快层清单v3 + 2026-09-05论证):
      1s点(喷后A/B): >=30条/min直接用 / 1~30建议放宽(阶跃可见,斜坡失真) / <1必须放宽
      5s动作层(P0/P1): >=6直接用 / 0.5~6建议放宽 / <0.5必须放宽
      趋势层温度: 不卡密度(稳态下recorded本就稀疏, 变化才归档; 原值+有限ffill
        口径不强求密度), 判"持续更新": >=0.05条/min直接用, <0.01必须放宽
    插值覆盖高+recorded极稀 = 插值伪数据警示: PI把最后事件值外推到全窗口,
    1min导出"看起来活着", 原始归档其实已停更/超压缩 —— 这正是要交给热工的证据.
    """
    minutes = max(1.0, (pd.Timestamp(end) - pd.Timestamp(start)).total_seconds() / 60.0)

    rows = []
    for _, r in ft.iterrows():
        t = str(r["tag"])
        sec = int(r["sample_sec"])
        tier = str(r["tier"])
        ok, lo = _fast_thr(tier, sec)
        icov = 0.0
        if t in getattr(interp, "columns", []) and len(interp):
            # 整体断链时_fetch返回0行, notna().mean()对空Series是NaN,
            # NaN<0.5为False会让全表误判"压缩过狠"并开出错误的放宽处方 —— 置0
            icov = float(interp[t].notna().mean())
        base = dict(tag=t, 名称=str(r.get("name", "")), 层级=r.get("tier_name", TIER_NAMES.get(tier, tier)),
                    采样秒=sec, 直接用门槛条每分=ok, 插值1min覆盖=round(icov, 3))
        s = raw.get(t)
        if s is None or len(s) == 0:
            st, act = _fast_verdict(tier, sec, 0.0, icov)
            rows.append(dict(base, recorded条数=0, 密度条每分=0.0, 最新滞后分="",
                             判定=st, 处置=act))
            continue
        rpm = len(s) / minutes
        lag = (pd.Timestamp(end) - s.index.max()).total_seconds() / 60.0
        st, act = _fast_verdict(tier, sec, rpm, icov)
        rows.append(dict(base, recorded条数=len(s), 密度条每分=round(rpm, 3),
                         最新滞后分=round(lag, 1), 判定=st, 处置=act))
    return pd.DataFrame(rows).set_index("tag")


def fast_backfill(cfg, ft, start, end, src=None, read=None):
    """历史recorded回填快层store: 阶段2标定数据立即可得, 不等在线积累.

    PI归档本来就存着recorded历史(密度=当时的exception压缩设置, 无法事后加密),
    回填写入与在线采集完全相同的 dt=YYYY-MM-DD/ 分区(flush合并去重幂等, 与
    --fast在线数据无缝共存/可重复跑), watchdog阈值标定与事件统计立即可做.
    按天分块查询+逐块落盘: 中断时已完成的日期不丢, PI单次查询有界.
    返回密度体检表(icov=None口径, 无插值对照——插值伪数据证据请用--fast-health).
    """
    ftags = [str(t) for t in ft["tag"]]
    if src is None:
        src = _connect(cfg, ftags)
    read = read or recorded_values
    col = FastCollector(cfg, ft)
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    col.events.log("backfill", detail=f"{start} ~ {end}")
    print(f"[fast-backfill] {start} ~ {end}, {len(ftags)}点, 按天分块 -> {col.store_dir}")
    counts, last_ts, total = {}, {}, 0
    day = start.floor("1D")
    while day < end:
        cs = max(day, start)
        ce = min(day + pd.Timedelta(days=1), end)
        day += pd.Timedelta(days=1)
        if ce <= cs:
            continue
        raw = read(src, ftags, cs, ce)
        for t, s in raw.items():
            if s is None or len(s) == 0:
                continue
            counts[t] = counts.get(t, 0) + len(s)
            last_ts[t] = max(last_ts.get(t, s.index.min()), s.index.max())
            col.buffer.extend((ts, t, float(v)) for ts, v in s.items())
        total += col.flush()   # 批处理: 落盘失败直接抛(已完成日期已安全落盘)
        print(f"  {cs:%Y-%m-%d}: 累计入库{total}行")
    minutes = max(1.0, (end - start).total_seconds() / 60.0)
    rows = []
    for _, r in ft.iterrows():
        t, sec, tier = str(r["tag"]), int(r["sample_sec"]), str(r["tier"])
        ok, _lo = _fast_thr(tier, sec)
        rpm = counts.get(t, 0) / minutes
        st, act = _fast_verdict(tier, sec, rpm, None)
        lag = round((end - last_ts[t]).total_seconds() / 60.0, 1) if t in last_ts else ""
        rows.append(dict(tag=t, 名称=str(r.get("name", "")),
                         层级=r.get("tier_name", TIER_NAMES.get(tier, tier)),
                         采样秒=sec, recorded条数=counts.get(t, 0),
                         密度条每分=round(rpm, 3), 直接用门槛条每分=ok,
                         最新滞后分=lag, 判定=st, 处置=act))
    col.events.log("backfill_done", detail=f"入库{total}行")
    print(f"[fast-backfill] 完成: 入库{total}行 -> {col.store_dir}")
    return pd.DataFrame(rows).set_index("tag")


def train_backfill(cfg, taglist, start, end, src=None, read=None, chunk_days=30,
                   ffill_limit=30, resume=True, dry_run=False):
    """RecordedValues回填训练数据 -> data/recorded_<机号>_<块起>-<块止>.csv(不动rolling).

    用途(2026-09-07 P1-5, "最大未开发杠杆"): 训练历史改用recorded原始值口径,
    替代插值导出 —— 插值CSV的阶梯伪影(1min相邻值不变占比12~18%, 在线rolling仅
    0.2%)让模型学到的动态偏"慢". 产物落在data/目录后 train.py 自动纳入
    (discover_data_archives按序glob全部recorded_*.csv, 块间端点重叠分钟由
    load_wide keep="last"去重), 与rolling无缝拼接(重叠时段rolling为准), 且无需
    停实时进程(merge_rolling要求先停实时端, 本路径完全避开).

    按chunk_days分块取数, 每块查询起点前移ffill_limit分钟、网格化后裁掉预热行:
    块间前向填充不断链(稀疏测点不会每天开头出现一截假NaN带).

    断点续取(2026-09-07 v2, 六个月场景): 每块独立成文件+原子替换, 已存在且
    非空的块直接跳过 —— 六个月的回取跑到中途断掉/被中断, 重跑同一命令只补
    缺失的块, 已完成月份不重查(PI查询是大头, 块级幂等是长任务的前提).
    """
    tags = [str(t) for t in taglist["tag"]]
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    chunks = []
    day = start.floor("1D")
    while day < end:
        cs = max(day, start)
        ce = min(day + pd.Timedelta(days=chunk_days), end)
        day += pd.Timedelta(days=chunk_days)
        if ce > cs:
            chunks.append((cs, ce))
    if not chunks:
        raise SystemExit("回填范围为空(检查--days/--start)")
    out_dir = ROOT / "data"
    pre = unit_prefix(cfg)
    plan = []
    for cs, ce in chunks:
        out = out_dir / f"recorded_{pre}_{cs:%Y%m%d}-{ce:%Y%m%d}.csv"
        done = resume and out.exists() and out.stat().st_size > 200
        plan.append((cs, ce, out, done))
    n_done = sum(1 for *_, d in plan if d)
    print(f"[train-backfill] {len(tags)}测点, {start:%Y-%m-%d}~{end:%Y-%m-%d}, "
          f"{len(chunks)}块(每块{chunk_days}天) -> data/recorded_{pre}_*.csv")
    if n_done:
        print(f"  断点续取: {n_done}块已完成直接跳过, 本次取{len(chunks) - n_done}块")
    if dry_run:
        for cs, ce, out, done in plan:
            print(f"  {'[已存在]' if done else '[待取]  '} {cs:%Y-%m-%d}~{ce:%Y-%m-%d}"
                  f" -> {out.name}")
        return [out for _, _, out, _ in plan]
    if src is None:
        src = _connect(cfg, tags)
    read = read or recorded_values
    files, rows_total, n_empty = [], 0, 0
    t0 = time.time()
    for k, (cs, ce, out, done) in enumerate(plan, 1):
        if done:
            files.append(out)
            continue
        warm = cs - pd.Timedelta(minutes=ffill_limit)
        raw = read(src, tags, warm, ce)
        g = to_minute_grid(raw, tags, warm, ce, ffill_limit=ffill_limit)
        g = g[g.index >= cs]     # 裁掉跨块预热行(属上一块的ffill范围)
        cov = float(g.notna().mean().mean())
        if cov == 0:
            n_empty += 1
            print(f"  [{k}/{len(plan)}] {cs:%Y-%m-%d}~{ce:%Y-%m-%d}: 网格全空"
                  f"(该时段无数据/机组停运?), 不落盘, 下次重跑会重试")
            continue
        out_dir.mkdir(exist_ok=True)
        tmp = out.with_suffix(".csv.tmp")
        g.index.name = "ts"
        g.to_csv(tmp, encoding="utf-8-sig", date_format="%Y-%m-%d %H:%M:%S")
        os.replace(tmp, out)
        files.append(out)
        rows_total += len(g)
        el = time.time() - t0
        eta = el / k * (len(plan) - k)
        print(f"  [{k}/{len(plan)}] {cs:%Y-%m-%d}~{ce:%Y-%m-%d}: 网格{len(g)}行, "
              f"覆盖{cov:.0%} -> {out.name}  (已用{el / 60:.1f}min, "
              f"预计剩余{eta / 60:.1f}min)")
    if not files:
        raise SystemExit("回填范围内没有任何数据(检查时间范围/权限/PI服务)")
    print(f"\n[train-backfill] 完成: {len(files)}个文件, 共{rows_total}行"
          f"({n_empty}个空块未落盘, 下次重跑自动重试)")
    print("   train.py下次重训自动纳入data/目录(无需改config); 建议随后触发一次重训:")
    print("   steam_pred.exe train")
    return files


def _connect(cfg, tags):
    """创建AF SDK直连(快层必须afsdk: DataLink工作簿做不了快采)."""
    from pi_source import AfSdkSource
    try:
        return AfSdkSource(cfg, tags)
    except Exception as e:
        raise SystemExit(
            f"AF SDK直连不可用: {e}\n"
            "上电厂机器请先跑自检: steam_pred.exe diagnose(部署机) "
            "或 python pi_source.py --diagnose(开发机)")


# ---------------------------------------------------------------- 命令行
def parse_range(args):
    end = pd.Timestamp(args.end) if args.end else pd.Timestamp.now()
    if args.start:
        start = pd.Timestamp(args.start)
    elif args.days:
        start = end - pd.Timedelta(days=args.days)
    else:
        raise SystemExit("需要 --days N 或 --start YYYY-MM-DD[ HH:MM] 指定取数范围")
    if start >= end:
        raise SystemExit(f"起始时间须早于结束时间: {start} >= {end}")
    return start, end


def main():
    ap = argparse.ArgumentParser(
        description="PI原始值(recorded)取数: 回填rolling/测点体检/导出",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--days", type=float, default=None, help="取最近N天(与--start二选一)")
    ap.add_argument("--start", default=None, help="起始时间 YYYY-MM-DD[ HH:MM]")
    ap.add_argument("--end", default=None, help="结束时间(默认现在)")
    ap.add_argument("--health", action="store_true", help="全清单测点健康体检(不写rolling)")
    ap.add_argument("--tag", default=None, help="只处理该测点(调试)")
    ap.add_argument("--out", default=None, help="取数结果另存CSV(与rolling合并互斥)")
    ap.add_argument("--ffill-limit", type=int, default=30,
                    help="前向填充上限(分钟), 超过视为无数据")
    ap.add_argument("--dry-run", action="store_true", help="只取数看统计, 不写rolling")
    ap.add_argument("--export-fast-tags", action="store_true",
                    help="双层采集清单xlsx -> fast_tags.csv(快层唯一读取源, 不连PI)")
    ap.add_argument("--fast-tags-xlsx", default=None,
                    help="双层采集清单xlsx路径(默认自动找根目录最新版)")
    ap.add_argument("--fast", action="store_true",
                    help="快层采集试点循环(49点增量recorded, Ctrl+C停)")
    ap.add_argument("--fast-once", action="store_true",
                    help="快层单轮收数+落盘(冒烟, 回看fast.window_min)")
    ap.add_argument("--fast-minutes", type=float, default=None,
                    help="--fast限时N分钟(默认不限)")
    ap.add_argument("--fast-health", action="store_true",
                    help="快层压缩体检: recorded密度vs插值覆盖 -> 需热工放宽清单(默认--days 1)")
    ap.add_argument("--fast-backfill", action="store_true",
                    help="历史recorded回填快层store(需--days/--start; 阶段2标定数据不等在线积累)")
    ap.add_argument("--train-backfill", action="store_true",
                    help="recorded回填训练数据CSV到data/(需--days/--start; 替代插值导出去阶梯伪影, "
                         "train.py自动纳入, 不动rolling不用停实时端)")
    ap.add_argument("--chunk-days", type=int, default=30,
                    help="--train-backfill按N天分块取数落盘, 已存在块自动跳过(断点续取; 默认30=按月)")
    ap.add_argument("--no-resume", action="store_true",
                    help="--train-backfill强制重取所有块(忽略已存在文件)")
    args = ap.parse_args()

    cfg = load_cfg()
    taglist = pd.read_csv(ROOT / cfg["paths"]["taglist"])
    tags = [str(t) for t in taglist["tag"]]
    if args.tag:
        tags = [args.tag]

    # ---- 快层采集试点(阶段1): 不走1min回填/体检流程 ----
    if args.export_fast_tags:
        export_fast_tags(args.fast_tags_xlsx)
        return
    if args.fast or args.fast_once:
        ft = load_fast_tags()
        src = _connect(cfg, list(ft["tag"]))
        FastCollector(cfg, ft).run(src, minutes=args.fast_minutes, once=args.fast_once)
        return
    if args.fast_backfill:
        ft = load_fast_tags()
        start, end = parse_range(args)   # 回填必须显式给 --days/--start
        rep = fast_backfill(cfg, ft, start, end)
        rpt = ROOT / cfg["paths"].get("reports_dir", "reports")
        rpt.mkdir(exist_ok=True)
        out = rpt / f"fast_backfill_{pd.Timestamp.now():%Y%m%d_%H%M%S}.csv"
        rep.to_csv(out, encoding="utf-8-sig")
        print("\n===== 回填密度体检(无插值对照) =====")
        print(rep["判定"].value_counts().to_string())
        short = rep[rep["判定"] != "直接用"]
        if len(short):
            print(f"\n[提示] {len(short)}个点历史密度不足 —— 历史密度=当时的exception压缩"
                  "设置, 无法事后加密, 这些点只能等放宽压缩后在线积累(--fast):")
            print(short[["名称", "层级", "采样秒", "密度条每分", "判定"]].to_string())
            print("达标点的历史数据现在即可用于阶段2 watchdog阈值标定")
        else:
            print(f"全部{len(rep)}个点历史密度达标, 可直接标定阶段2阈值")
        print(f"-> {out}")
        return
    if args.train_backfill:
        start, end = parse_range(args)   # 回填必须显式给 --days/--start
        if args.chunk_days < 1:
            raise SystemExit("--chunk-days 至少为1")
        train_backfill(cfg, taglist, start, end, chunk_days=args.chunk_days,
                       resume=not args.no_resume)
        return
    if args.fast_health:
        ft = load_fast_tags()
        ftags = [str(t) for t in ft["tag"]]
        if args.days is None and not args.start:
            args.days = 1     # 压缩体检默认看最近24h
        start, end = parse_range(args)
        print(f"快层压缩体检: {start} ~ {end}, 测点{len(ftags)}个")
        src = _connect(cfg, ftags)
        raw = recorded_values(src, ftags, start, end)
        if not raw:
            print("[warn] 未取到任何recorded数据(断连/无权限?), 体检表将全部判异常")
        # 1min插值对照(AfSdkSource._fetch即实时预测同一口径): 插值覆盖高+
        # recorded极稀 = 插值伪数据(最后事件值被外推), 是要求放宽压缩的直接证据
        interp = src._fetch(str(pd.Timestamp(start).floor("1min")),
                            str(pd.Timestamp(end).floor("1min")))
        rep = fast_health_table(raw, interp, ft, start, end)
        rpt = ROOT / cfg["paths"].get("reports_dir", "reports")
        rpt.mkdir(exist_ok=True)
        stamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
        out = rpt / f"fast_tag_health_{stamp}.csv"
        rep.to_csv(out, encoding="utf-8-sig")
        print("\n===== 快层压缩体检 =====")
        print(rep["判定"].value_counts().to_string())
        relax = rep[rep["判定"].str.contains("放宽")]
        if len(relax):
            print(f"\n需要热工放宽exception压缩设置的测点({len(relax)}个):")
            print(relax[["名称", "层级", "采样秒", "密度条每分", "直接用门槛条每分",
                         "插值1min覆盖", "最新滞后分", "判定", "处置"]].to_string())
            rel = rpt / f"fast_relax_{stamp}.csv"
            relax.to_csv(rel, encoding="utf-8-sig")
            print(f"-> 放宽清单(交热工): {rel}\n-> 体检全量: {out}")
        else:
            print(f"全部{len(rep)}个快层测点压缩设置达标, 无需放宽\n-> {out}")
        return

    start, end = parse_range(args)
    span_h = (end - start).total_seconds() / 3600
    print(f"取数范围: {start} ~ {end} ({span_h:.1f}h), 测点{len(tags)}个, "
          f"前向填充上限{args.ffill_limit}分钟")

    # 连接PI(与实时预测同一套AF SDK直连)
    src = _connect(cfg, tags)

    raw = recorded_values(src, tags, start, end)
    got = len(raw)
    print(f"取到原始值: {got}/{len(tags)} 个测点")
    if got == 0:
        raise SystemExit("未取到任何数据: 检查测点权限/时间范围/PI服务(见 --diagnose)")

    if args.health:
        rep = health_check(raw, tags, start, end, args.ffill_limit)
        names = dict(zip(taglist["tag"].astype(str), taglist["name"]))
        rep.insert(0, "名称", [names.get(t, "") for t in rep.index])
        rpt = ROOT / cfg["paths"].get("reports_dir", "reports")
        rpt.mkdir(exist_ok=True)
        out = rpt / f"tag_health_{pd.Timestamp.now():%Y%m%d_%H%M%S}.csv"
        rep.to_csv(out, encoding="utf-8-sig")
        print("\n===== 测点健康体检 =====")
        print(rep["状态"].value_counts().to_string())
        bad = rep[rep["状态"] != "正常"]
        if len(bad):
            print("\n异常测点:")
            print(bad.to_string())
        print(f"-> {out}")
        return

    df = to_minute_grid(raw, tags, start, end, args.ffill_limit)
    coverage_report(df, taglist)

    if args.out:
        Path(args.out).parent.mkdir(exist_ok=True)
        df.to_csv(args.out, encoding="utf-8-sig", date_format="%Y-%m-%d %H:%M:%S")
        print(f"-> 已导出 {args.out}")
    elif args.dry_run:
        print("[dry-run] 未写入rolling.csv")
    else:
        merged = merge_rolling(df)
        new_cover = int(df.notna().any(axis=1).sum())
        print(f"-> rolling.csv 已更新: 本次有效行{new_cover}, 合并后共{len(merged)}行"
              f"({merged.index.min()} ~ {merged.index.max()})")
        print("   提示: 回填后建议尽快重训一次(python train.py 或 steam_pred.exe train)"
              "让模型吃到原始值数据")


if __name__ == "__main__":
    main()
