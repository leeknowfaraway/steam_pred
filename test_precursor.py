# -*- coding: utf-8 -*-
"""烟测+回归(2026-09-15阶段1): 工况征兆在线实现 vs 回测口径逐分钟对齐.

两道门禁:
  A. 实现一致性: precursor_series(线上代码路径)在六个月wide_clean上与
     backtest_profile.cond_mask(回测定稿实现, G2/50/3.2/-0.2/k2/cur+再热RHW臂
     +C4两臂)的active掩码逐分钟完全一致 —— 防止"上线实现"与"回测结论"口径漂移;
  B. 占空比门禁: 高危占空比落在回测预期20~30%(再热口径26.4/25.2%);
  C. 行为冒烟: 注入构造数据驱动 无/注意/高危 三态与命中明细.

数据(宽表parquet)不存在时A/B跳过(部署机无六个月分析数据), C必须通过.
"""
import os
import sys

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, r"E:\QWYCNEW\steam_pred")
sys.path.insert(0, r"E:\QWYCNEW\分析\20260914_超温征兆")
import predict_live as pl

ROOT = pl.ROOT
cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))

# ---- C. 构造数据冒烟: 三态与明细 ----
idx = pd.date_range("2026-09-15 08:00", periods=90, freq="1min")
w = pd.DataFrame(index=idx)
w["01:TOTALFUEL"] = 120.0
w["01:GENMW"] = 250.0
w["01:27FT78"] = 20.0
w["01:27FT79"] = 20.0
w["01:RHSPWFLOW"] = 10.0
w["01:O2AVE"] = 4.5
w["01:MSPRS"] = 12.0
w["01:MPSP"] = 12.0
w["01:BNRTDMD"] = 30.0
w["01:RH1AENDTE"] = 535.0
w["01:RH1BENDTE"] = 533.0

st = pl.precursor_status(w, cfg)
print("[C1] 全平静工况:", st["level"], st["text"])
assert st["level"] == "无", "平静工况应为无"

# 开门(升负荷) + 单条件(低氧) -> 注意
w2 = w.copy()
w2["01:GENMW"] = 250 + 0.5 * np.arange(90)        # +7.5MW/15min >= 3
w2["01:O2AVE"] = 4.5 - 0.03 * np.arange(90)      # 60min min≈2.7 <= 3.2
st2 = pl.precursor_status(w2, cfg)
print("[C2] 门内单条件:", st2["level"], st2["text"], "hits=", st2["hits"])
assert st2["level"] == "注意" and "c2" in st2["hits"]

# 再加喷水触顶+再热快升 -> 高危(>=2), 明细含条件文本
w3 = w2.copy()
w3["01:27FT79"] = 55.0                            # F2 max=55>=50
w3["01:RHSPWFLOW"] = 10 + 1.0 * np.arange(90)     # +15/15min >= 8
st3 = pl.precursor_status(w3, cfg)
print("[C3] 高危多条件:", st3["level"], st3["text"], "hits=", st3["hits"])
assert st3["level"] == "高危" and {"c1", "c1r", "c2"} <= set(st3["hits"])
assert "低氧" in st3["text"] and "二级喷水高" in st3["text"]

# C4两臂: 摆角>=45且|A-B|>=10; 只命中C4单条=注意
w4 = w.copy()
w4["01:GENMW"] = 250 + 0.5 * np.arange(90)
w4["01:BNRTDMD"] = 50.0
w4["01:RH1AENDTE"] = 545.0
w4["01:RH1BENDTE"] = 533.0                        # |A-B|=12>=10
st4 = pl.precursor_status(w4, cfg)
print("[C4] 热偏差单条件:", st4["level"], st4["text"], "hits=", st4["hits"])
assert st4["level"] == "注意" and st4["hits"] == ["c4"]

# 门外(无升负荷)多条件同时命中 -> 无(门是必要条件)
w5 = w3.copy()
w5["01:GENMW"] = 250.0
st5 = pl.precursor_status(w5, cfg)
print("[C5] 门外多条件:", st5["level"])
assert st5["level"] == "无"

# ---- A/B. 六个月数据: 与回测实现逐分钟对齐 + 占空比 ----
PARQ = r"E:\QWYCNEW\分析\20260914_超温征兆\wide_clean.parquet"
if os.path.exists(PARQ):
    import backtest_profile as bp
    wide = pd.read_parquet(PARQ)
    wide = wide[wide.index >= bp.START]
    # 宽表短名->tag名(在线口径), 喂给线上实现
    m = {"coal": "01:TOTALFUEL", "MW": "01:GENMW", "F2A": "01:27FT78",
         "F2B": "01:27FT79", "RHW": "01:RHSPWFLOW", "O2": "01:O2AVE",
         "P": "01:MSPRS", "Pset": "01:MPSP", "tilt": "01:BNRTDMD",
         "RH1AEND": "01:RH1AENDTE", "RH1BEND": "01:RH1BENDTE"}
    wt = wide.rename(columns=m)
    ser = pl.precursor_series(wt, cfg)
    assert ser is not None
    online_active = (ser["gate"] & (ser["ncond"] >= int(cfg["precursor"]["k"])))

    # load_frame按相对路径读parquet(该脚本文件约定"在本目录下运行"), 临时切过去
    cwd = os.getcwd()
    os.chdir(os.path.dirname(PARQ))
    try:
        d = bp.load_frame()
    finally:
        os.chdir(cwd)
    bt_cfg = {"gate": "G2", "spray": 50.0, "o2": 3.2, "pdev": -0.2,
              "c4": True, "k": 2, "tband": None, "swin": "cur"}
    bt_active = bp.cond_mask(d, bt_cfg, "T_rh")
    same = (online_active == bt_active)
    n_diff = int((~same).sum())
    print(f"[A] 六个月逐分钟对齐: 不一致{n_diff}/{len(same)}行 "
          f"({n_diff / len(same) * 100:.3f}%)")
    assert n_diff == 0, "在线实现与回测口径存在漂移"

    for name, lo, hi in (("train", bp.START, bp.SPLIT - pd.Timedelta(minutes=1)),
                         ("valid", bp.SPLIT, wide.index[-1])):
        msk = (wide.index >= lo) & (wide.index <= hi)
        run = wide["MW"].notna() & msk
        duty = online_active[msk].sum() / max(run.sum(), 1) * 100
        lv = pd.Series(np.where(online_active, "高危",
                                np.where(ser["gate"] & (ser["ncond"] == 1),
                                         "注意", "无")), index=wide.index)
        att = (lv[msk] == "注意").sum() / max(run.sum(), 1) * 100
        print(f"[B] {name}: 高危占空比={duty:.1f}% 注意={att:.1f}% (预期20~30%)")
        assert 20.0 <= duty <= 30.0, f"{name}占空比{duty:.1f}%超出20~30%预期带"
else:
    print("[skip] 六个月宽表不存在, A/B门禁跳过(开发机专用)")

print("\n全部通过")
