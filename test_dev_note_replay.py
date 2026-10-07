# -*- coding: utf-8 -*-
"""压力偏差仅展示: 30h全窗口逐分钟回放, 统计报警/提示分布."""
import sys
import pandas as pd
import yaml

sys.path.insert(0, r"E:\QWYCNEW\steam_pred")
import predict_live as pl

cfg = yaml.safe_load((pl.ROOT / "config.yaml").read_text(encoding="utf-8"))
pred = pl.LivePredictor(cfg)
roll = pd.read_csv(r"E:\QWYCNEW\实际数据\NEWDATA\history\rolling.csv",
                   encoding="utf-8-sig")
roll["ts"] = pd.to_datetime(roll["ts"])
roll = roll.set_index("ts").sort_index()

rows = []
for t in roll.index[70:]:
    w = roll.loc[:t].tail(75)
    r = pred.predict(w)
    if len(r) == 0:
        continue
    for _, row in r.iterrows():
        a, n = str(row.get("报警", "")), str(row.get("预警提示", ""))
        if a or n:
            rows.append(dict(ts=t, 目标=row["目标"], 报警=a, 提示=n))
df = pd.DataFrame(rows)
print(f"回放窗口: {roll.index[70]} ~ {roll.index[-1]} 共{len(roll)-70}分钟")

al = df[df["报警"] != ""]
print(f"\n== 报警列非空: {len(al)}行 ==")
for (tgt, txt), g in al.groupby(["目标", "报警"]):
    print(f"  {tgt} | {txt} | {len(g)}min")

nt = df[df["提示"] != ""]
print(f"\n== 预警提示列非空: {len(nt)}行 ==")
for (tgt, txt), g in nt.groupby(["目标", "提示"]):
    print(f"  {tgt} | {txt[:52]} | {len(g)}min")
dev_alarm = al["报警"].str.contains("偏离设定").sum()
print(f"\n其中'偏离设定'进报警列: {dev_alarm}行(应为0)")
