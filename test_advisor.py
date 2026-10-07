# -*- coding: utf-8 -*-
"""advisor冒烟测试: 真实模型+真实8月周数据, 在预测列上施加偏置构造超温/低温场景,
校验建议方向/量级/来源标注/耗时. 不落任何文件(risk.save/_save_state均被打桩).

用法: python test_advisor.py
"""
import json
import time

import pandas as pd

import predict_live as pl

CSV = "../data/data_raw/unit1/u1_xlsx_20260808-20260814.csv"


def load_wide(n=90):
    df = pd.read_csv(pl.ROOT / CSV, parse_dates=["ts"]).set_index("ts").sort_index()
    coal = df["01:TOTALFUEL"].dropna()
    pos = coal.sort_values(ascending=False).index[500]
    i = df.index.get_loc(pos)
    return df.iloc[max(0, i - n + 1):i + 1]


def biased_res(res, name, d):
    """在指定目标的预测列(+5/10/15min与P10/P90)上加偏置, 模拟报警口径的预测."""
    res = res.copy()
    m = res["目标"] == name
    for c in res.columns:
        if c.startswith("+") or c.startswith("P10(") or c.startswith("P90("):
            res.loc[m, c] = res.loc[m, c] + d
    return res


def run(pred, wide, res, label):
    t0 = time.time()
    adv = pred.advisor.advise(wide, res)
    dt = time.time() - t0
    print(f"\n===== {label} (advise耗时{dt:.2f}s) =====")
    for name, a in adv.items():
        print(f"[{name}] level={a['level']} trigger={a['trigger']}")
        if a["summary"]:
            print(f"  summary: {a['summary']}")
        for lv in a["levers"]:
            print(f"  lever: {lv['name']} {lv['current']}→{lv['suggest']}"
                  f"{lv['unit']} (Δ{lv['delta']:+.1f}) reached={lv['reached']} "
                  f"source={lv['source']}")
            print(f"    base={a['base']} cf={lv['cf']} effect={lv['effect']} "
                  f"p90cf={lv.get('cf_p90')}")
        for n in a["notes"]:
            print(f"  note: {n}")
    return adv


def main():
    cfg = pl.load_cfg()
    pred = pl.LivePredictor(cfg)
    pred.risk.save = lambda: None          # 不落考核状态
    pred._save_state = lambda: None        # 不落误差记忆
    print(f"模型加载: {len(pred.models)}个L2 + {len(pred.qmodels)}个quantile")
    wide = load_wide()
    print(f"数据窗口: {wide.index[0]} ~ {wide.index[-1]} ({len(wide)}行), "
          f"主汽温={wide['01:02TE92'].iloc[-1]:.1f}℃, 总燃料={wide['01:TOTALFUEL'].iloc[-1]:.1f}t/h")

    # 1) 基线(真实工况)
    res0 = pred.predict(wide)
    adv = pred.advisor.advise(wide, res0)
    print("\n===== 基线(真实数据) =====")
    for name, a in adv.items():
        print(f"[{name}] level={a['level']} base={a['base']} summary={a['summary'] or '-'}")
        assert a["level"] == "ok", "真实数据该时段应无建议"

    # 2) 超温场景: 预测整体+4℃(过545线)
    res_o = biased_res(res0, "主汽温", +4.0)
    adv_over = run(pred, wide, res_o, "主汽温超温场景(预测+4℃)")
    a = adv_over.get("主汽温") or {}
    assert a.get("level") == "over", f"期望over, 实际{a.get('level')}"
    lvs = a.get("levers") or []
    assert lvs, "混合量化(模型/经验)下应有量化建议"
    lv = lvs[0]
    assert lv["delta"] > 0, "超温时喷水建议应为正增量"
    for h in lv["cf"]:
        assert lv["cf"][h] <= a["base"][h], "超温对策各视野不应升温"
    assert lv["source"] in ("model", "empirical")
    print(f"  ✓ 超温建议: {lv['name']}+{lv['delta']}[{lv['source']}], cf={lv['cf']}")

    # 2b) 强制经验通道(min_effect_c=999): 校验闭式数学 effect=c_per_unit×|Δ|×factor
    pred.advisor.min_effect_c = 999.0
    adv_emp = pred.advisor.advise(wide, res_o)
    pred.advisor.min_effect_c = cfg["advisor"]["min_effect_c"]
    a = adv_emp.get("主汽温") or {}
    lv = (a.get("levers") or [None])[0]
    assert lv and lv["source"] == "empirical", f"应走经验通道, 实际{lv and lv['source']}"
    slope, step = 0.30, 1.0
    # 与config advisor.horizon_factor同步(3min档2026-09-22加入, 测试2026-09-24补键)
    fac = {3: 0.5, 5: 0.6, 10: 0.85, 15: 1.0}
    h_star = max(a["base"], key=a["base"].get)
    need = a["base"][h_star] - (545.0 - 0.5)
    d_exp = min(15.0, -(-need // (slope * fac[int(h_star)] * step))) * step
    for h in lv["cf"]:
        e_exp = round(slope * abs(lv["delta"]) * fac[int(h)], 1)
        assert abs(lv["effect"][h] - e_exp) < 0.11, f"h={h} 经验effect应为{e_exp}, 实际{lv['effect'][h]}"
        cf_exp = round(a["base"][h] - e_exp, 1)
        assert abs(lv["cf"][h] - cf_exp) < 0.11, f"h={h} 经验cf应为{cf_exp}, 实际{lv['cf'][h]}"
    print(f"  ✓ 经验通道数学正确: Δ={lv['delta']} effect={lv['effect']} cf={lv['cf']}")

    # 3) 低温场景: 预测-9℃(低于538)
    res_u = biased_res(res0, "主汽温", -9.0)
    adv_under = run(pred, wide, res_u, "主汽温低温场景(预测-9℃)")
    a = adv_under.get("主汽温") or {}
    assert a.get("level") == "under", f"期望under, 实际{a.get('level')}"
    lvs = a.get("levers") or []
    assert lvs, "低温场景应有减喷水建议"
    lv = lvs[0]
    assert lv["delta"] < 0, "低温时喷水建议应为负增量(减喷水)"
    for h in lv["cf"]:
        assert lv["cf"][h] >= a["base"][h], "提温对策各视野不应降温"
    print(f"  ✓ 低温建议: {lv['name']}{lv['delta']}[{lv['source']}], cf={lv['cf']}")

    # 4) 再热超温场景(+5.0偏置: 需跨过hi-margin_c=544.5的量化触发线, 远离边际)
    res_r = biased_res(res0, "再热汽温", +5.0)
    adv_rh = run(pred, wide, res_r, "再热汽温超温场景(预测+5℃)")
    a = adv_rh.get("再热汽温") or {}
    assert a.get("level") == "over", f"期望over, 实际{a.get('level')}"
    assert a.get("levers"), "再热超温应有量化建议"

    # 5) 喷水全关时的低温场景: 减喷水无裕度 -> 只有定性建议
    wide_ns = wide.copy()
    for t in ["01:27FT78", "01:27FT79"]:
        wide_ns[t] = 0.0
    res_n = biased_res(pred.predict(wide_ns), "主汽温", -9.0)
    adv_n = run(pred, wide_ns, res_n, "喷水全关+低温场景")
    a = adv_n.get("主汽温") or {}
    assert a.get("level") == "under"
    assert not a.get("levers"), "喷水为0时不应再给减喷水量化建议"
    assert any("无裕度" in n for n in a.get("notes", [])), "应有喷水无裕度提示"

    # 6) JSON可序列化(纯原生类型, UI接口要求)
    s = json.dumps(adv_over, ensure_ascii=False)
    assert len(s) > 100
    print("\n✓ 全部断言通过, JSON序列化OK")


if __name__ == "__main__":
    main()
