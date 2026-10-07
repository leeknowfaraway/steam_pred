# -*- coding: utf-8 -*-
"""量程合理性过滤(2026-09-24 M1/M3共用): Good质量坏值的最后防线.

取数层只认PI质量戳(IsGood), DCS侧转0/满量程发出的坏值以Good质量归档后
全链路穿透(纵轴撑爆/对账RMSE爆表/rolling污染重训/考核误扣). 本模块按
config sanity_ranges 把越界值置NaN —— 单点拦截, 下游(特征/预测/核验/
落档/UI/考核)全部受益. 语义边界: 只拦物理不可能值, 不做统计离群剔除.
"""
import pandas as pd

# 非法配置告警去重: load_ranges每轮被调, 同一条目只告警一次(修复后自然消失)
_warned = set()


def load_ranges(cfg):
    """读config sanity_ranges -> {tag: (lo, hi)}; 未配置返回空dict(机制关闭).

    单条目非法(非数值/结构不对/lo>=hi)跳过并告警一次: config是现场手改文件,
    一条坏配置不该让每轮取数/重训崩掉 —— 机制对其余条目照常生效.
    """
    r = (cfg or {}).get("sanity_ranges") or {}
    out = {}
    for tag, rng in r.items():
        try:
            lo, hi = float(rng[0]), float(rng[1])
            if not lo < hi:
                raise ValueError(f"下限{lo}须小于上限{hi}")
        except Exception as e:
            if tag not in _warned:
                _warned.add(tag)
                print(f"[sanity] 量程配置非法, 跳过 {tag}: {rng!r} ({e})")
            continue
        out[str(tag)] = (lo, hi)
    return out


def sanitize(wide, ranges, log=None):
    """就地清洗wide: 表内tag越界值置NaN. 返回(清洗总数, 明细dict).

    wide: 取数规整后的宽表(index=时间, 列=tag);
    ranges: load_ranges结果(空dict=无操作);
    log: 明细接收dict {tag: 置NaN个数}, 供日志/巡检.

    置NaN走整列where: 与取数层"坏质量->缺测"同语义(保留行/保留列, LightGBM/
    插值照常处理缺测), 且保持原dtype(train侧float32宽表不升object);
    不clip —— clip会造出贴量程边的假数据, 比缺测更糟.
    """
    n = 0
    for tag, (lo, hi) in (ranges or {}).items():
        if tag not in wide.columns:
            continue
        s = wide[tag]
        if isinstance(s, pd.DataFrame):
            # 重复列名(手工构造的回放CSV等): 取首列, 不让TypeError毁掉整轮
            s = s.iloc[:, 0]
        bad = s.notna() & ((s < lo) | (s > hi))
        k = int(bad.sum())
        if k:
            wide[tag] = s.where(~bad)
            n += k
            if log is not None:
                log[tag] = log.get(tag, 0) + k
    return n, log or {}


def ratio_alert(n_bad, wide, frac=0.05):
    """清洗比例告警判定: 全表有值格子中>frac被清洗=链路级异常(非零星坏点).

    wide传清洗后的表, 分母=全表notna格数(与run_once打印口径一致): 单个
    tag大面积坏不触发(告警语义是"取数链路整体异常", 大量tag同时转0/满量
    级才到5%), 现场按tag的明细计数另有[sanity]轮日志可查.
    """
    total = int(wide.notna().sum().sum())
    return total > 0 and n_bad / total > frac
