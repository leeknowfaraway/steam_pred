# -*- coding: utf-8 -*-
"""烟测(2026-09-12改动): 混代模型对齐 + R1/R2报警 + 压力dev门槛.

场景: 本地models/是1333代(旧taglist训练), 当前taglist(154点)实时特征是1353列
—— 完全复现现场"1353代模型+1333代meta"混代目录的预测路径(按booster自身列对齐).
"""
import sys
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, r"E:\QWYCNEW\steam_pred")
import predict_live as pl

ROOT = pl.ROOT
cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
pred = pl.LivePredictor(cfg)

print("模型数:", len(pred.models), "区间模型:", len(pred.qmodels))
print("model_cols样本:", {k: len(v) for k, v in list(pred.model_cols.items())[:4]})

# 用现场rolling.csv尾部构造wide(154点, 当前清单)
roll = pd.read_csv(r"E:\QWYCNEW\实际数据\NEWDATA\history\rolling.csv",
                   encoding="utf-8-sig")
roll["ts"] = pd.to_datetime(roll["ts"])
roll = roll.set_index("ts").sort_index()

# --- 场景1: 原样尾部(无越线) ---
wide = roll.tail(70).copy()
res = pred.predict(wide)
r = res[res["目标"] == "再热汽温"].iloc[-1]
print("\n[场景1 原样] 再热 now=", r["当前值"], "报警=[", r["报警"], "] 提示=[", r["预警提示"], "]")
assert "+5min" in r and pd.notna(r.get("+5min")), "预测应成功"

# --- 场景2: 实测越线(R1) ---
wide2 = wide.copy()
tgt = "01:23TE11"
s = wide2[tgt].values.copy()
s[-1] = 546.2; s[-2] = 545.8; s[-3] = 544.9
wide2[tgt] = s
res2 = pred.predict(wide2)
r2 = res2[res2["目标"] == "再热汽温"].iloc[-1]
print("[场景2 越线] now=", r2["当前值"], "报警=[", r2["报警"], "]")
assert "实测已超温" in str(r2["报警"]), "R1应触发"

# --- 场景3: 快速爬升未越线(R2预警) ---
wide3 = wide.copy()
s = wide3[tgt].values.copy()
base = 538.0
for i in range(6):          # 5分钟抬升3.5℃, 到541.5(未到警戒带沿542也可)
    s[-6 + i] = base + 0.7 * i
s[-1] = 543.6               # 进入警戒带且rate5=3.5
wide3[tgt] = s
res3 = pred.predict(wide3)
r3 = res3[res3["目标"] == "再热汽温"].iloc[-1]
print("[场景3 爬升] now=", r3["当前值"], "提示=[", r3["预警提示"], "] 报警=[", r3["报警"], "]")
assert "快速爬升" in str(r3["预警提示"]), "R2应触发"

# --- 场景4: 设定值爬坡中不提示(门槛仍然生效) ---
wide4 = wide.copy()
spp = wide4["01:MPSP"].values.copy()
for i in range(len(spp)):   # 设定值持续上爬(0.06MPa/min, 5分钟0.3MPa, >平稳门槛)
    spp[i] = 12.0 + 0.06 * i
wide4["01:MPSP"] = spp
res4 = pred.predict(wide4)
r4 = res4[res4["目标"] == "主汽压"].iloc[-1]
dev_shown = [a for a in str(r4["预警提示"]).split("; ") + str(r4["报警"]).split("; ")
             if "偏离设定" in a]
print("[场景4 设定爬坡] dev提示=", dev_shown, "(应为空)")
assert not dev_shown, "爬坡期dev不应提示"

# --- 场景5: 设定平稳+实测偏离 -> 仅展示在预警提示列, 报警列为空 ---
wide5 = wide.copy()
spp = wide5["01:MPSP"].values.copy()
spp[:] = 12.0
wide5["01:MPSP"] = spp
wide5["01:MSPRS"] = wide5["01:MSPRS"] * 0 + 15.5  # 实测远离设定
res5 = pred.predict(wide5)
r5 = res5[res5["目标"] == "主汽压"].iloc[-1]
deva = [a for a in str(r5["报警"]).split("; ") if "偏离设定" in a]
devn = [a for a in str(r5["预警提示"]).split("; ") if "偏离设定" in a]
print("[场景5 平稳偏离] now=", r5["当前值"], "设定=", r5.get("设定值"),
      "dev提示:", devn, "dev报警:", deva)
assert not deva, "偏差不进报警列"
assert devn and "实测偏离设定 +3.50MPa" in devn[0], \
    "实测偏差应展示在预警提示列(带符号带量值, 首轮即显示)"

# --- 场景6: dev_as_alarm=true恢复旧报警行为(判据=预测偏离, 连续2轮确认) ---
pred.cfg["alarm"]["dev_as_alarm"] = True
wide6 = wide5.copy()
wide6.index = wide6.index + pd.Timedelta(minutes=1)
pred.predict(wide6)
wide6b = wide6.copy()
wide6b.index = wide6b.index + pd.Timedelta(minutes=1)
res6 = pred.predict(wide6b)
r6 = res6[res6["目标"] == "主汽压"].iloc[-1]
deva6 = [a for a in str(r6["报警"]).split("; ") if "偏离设定" in a]
print("[场景6 恢复报警] dev报警:", deva6)
assert deva6 and "min后偏离设定" in deva6[0], "dev_as_alarm=true时连续2轮应进报警列"
pred.cfg["alarm"]["dev_as_alarm"] = False
print("\n全部通过")
