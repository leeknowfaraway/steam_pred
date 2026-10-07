# -*- coding: utf-8 -*-
"""测点清单构建: 从PI DataLink模板 + 历史数据质量 + 上次会话重要性, 选出运行时特征测点.

输出 taglist_u1.csv: tag,name,grp,use,core
  - use: target/anchor/feature
  - core: true=完整特征变换集, false=精简变换集
清单是训练与实时取数的唯一交集约束(运行时只能拿到模板里的313个测点).
"""
import sys
import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) \
    else Path(__file__).resolve().parent
# PI模板xlsx(取用途/优先级/分组元数据): 优先旧名, 回退到根目录"第1卷"文件(同一布局)
TEMPLATE = next((ROOT / p for p in (
    "../1号机_1分钟_20260808.xlsx",
    "../1号机_第1卷_202600808-20260814.xlsx",
) if (ROOT / p).exists()), ROOT / "../1号机_1分钟_20260808.xlsx")
JAN_CSV = ROOT / "../data/data_raw/unit1/u1_20260101-20260201.csv"
XLSX_CSV = ROOT / "../data/data_raw/unit1/u1_xlsx_20260808-20260814.csv"
IMP_CSV = ROOT / "../data/_u1_model_importance.csv"
OUT = ROOT / "taglist_u1.csv"

# 每分组最多选取的特征测点数(保证领域覆盖又控制维度)
GROUP_CAP = {
    "load_turbine": 9, "spray_water": 8, "steam_path_temp": 8,
    "fuel": 7, "feedwater": 7, "air_smoke": 9, "wall_temp": 6,
    "drum_only": 4, "reheat_path_temp": 4, "reheat_steam": 3, "main_steam": 2,
}
# 核心测点(完整变换集): 手工指定的高价值tag
CORE_TAGS = {
    "01:GENMW", "01:DEH002", "01:MFWFLOW", "01:SHWFLOW", "01:RHSPWFLOW",
    "01:27FT72", "01:27FT73", "01:27FT78", "01:27FT79",
    "01:CCSMPDEV", "01:MSPRATE", "01:MSPTARGET", "01:MPSP",
    "01:02TE07", "01:02TE08", "01:02TE09", "01:02TE11", "01:02TE41", "01:02TE42",
    "01:O2AVE", "01:07AT05A", "01:07AT05B", "01:FURPRESS",
    "01:23TE07", "01:23TE11", "01:27TCV30AI",
    # 五台磨给煤机煤流量A/B全覆盖(用户指定2026-09-03): 任一磨启停/出力变化直接可见
    "01:04FT11A", "01:04FT12A", "01:04FT11B", "01:04FT12B",
    "01:04FT11C", "01:04FT12C", "01:04FT11D", "01:04FT12D",
    "01:04FT11E", "01:04FT12E",
    # 第一梯队补点(2026-09-04, 模板内且历史数据现成, 重训后立即生效):
    #   汽包水位: 汽包压力动力学与燃料-给水平衡核心状态量(此前清单竟无水位)
    #   调节级压力≈进汽流量: 主汽压预测强物理先验; 调节级汽温: 汽机侧主汽温锚点
    #   低温过热器出口烟温: 烟气侧温度, 主汽温上游驱动量(此前特征几乎全是汽水侧)
    "01:DRUMLEVEL", "01:DEH1-PIA", "01:DEH2-FSST1", "01:07TE12A",
    # 2026-09-07总表盲区盘点第一批(第一梯队, 9点模板内且有1月+8月历史,
    # 加清单重训即生效; 当初未入是分组上限/重要性竞争, 非无价值):
    #   给水温度链(高加投退→主汽温通道此前不可见)+五磨出口温度补齐(A/D/E)
    #   +炉膛烟温B(热源状态, 1月cov35%但活跃)+高过内圈壁温2点+调节级汽温2#
    "01:01TE09", "01:01TE90",
    "01:MILLAOUTTE", "01:MILLDOUTTE", "01:MILLEOUTTE",
    "01:07TE40B", "01:02GB39-N1", "01:02GB43-N1", "01:DEH2-FSST2",
}
# 模板外补充测点(不在313点模板/历史导出CSV中, 元数据手工维护, 2026-09-04):
# 摆动燃烧器是CE炉再热汽温的主调节手段 —— 总指令+四角实际开度共5点.
# 这些点历史数据为空, LightGBM会暂时忽略; 部署后rolling历史逐分钟积累,
# 每日/每周重训(train.py自动纳入history/rolling.csv)后模型开始利用它们.
EXTRA_TAGS = {
    "01:BNRTDMD":   ("摆动燃烧器控制输出(总指令)", "burner_tilt"),
    "01:06MCV981I": ("#1角摆动燃烧器开度", "burner_tilt"),
    "01:06MCV982I": ("#2角摆动燃烧器开度", "burner_tilt"),
    "01:06MCV983I": ("#3角摆动燃烧器开度", "burner_tilt"),
    "01:06MCV984I": ("#4角摆动燃烧器开度", "burner_tilt"),
    # 第二梯队补点(2026-09-04, 用户指定): 吹灰程控+SOFA摆角+AA层风门+凝汽器真空.
    # 吹灰是此前最大的结构性盲区(吹灰时段汽温扰动模型只能靠炉膛压力/氧量间接感知),
    # 程控总信号为0/1数字量, LightGBM可直接用; AA层风门仅#1角有开度反馈,
    # 四角以指令补齐实现整层覆盖.
    "01:SBWCKINPROG":  ("短吹灰器程控进行中", "sootblower"),
    "01:SBWCCKINPROG": ("长吹灰器顺控进行中", "sootblower"),
    "01:SBWAOPHRUN":   ("空预器吹灰程控进行中", "sootblower"),
    "01:SOF11AA101XB12": ("#1角SOFA燃烧器垂直摆动位置", "burner_tilt"),
    "01:SOF12AA101XB12": ("#2角SOFA燃烧器垂直摆动位置", "burner_tilt"),
    "01:SOF13AA101XB12": ("#3角SOFA燃烧器垂直摆动位置", "burner_tilt"),
    "01:SOF14AA101XB12": ("#4角SOFA燃烧器垂直摆动位置", "burner_tilt"),
    "01:06MCV96AA1I": ("二次风门AA层#1开度", "air_damper"),
    "01:06MCV96AA1M": ("二次风门AA层1#角指令", "air_damper"),
    "01:06MCV96AA2M": ("二次风门AA层2#角指令", "air_damper"),
    "01:06MCV96AA3M": ("二次风门AA层3#角指令", "air_damper"),
    "01:06MCV96AA4M": ("二次风门AA层4#角指令", "air_damper"),
    "01:33PT01":     ("凝汽器真空", "load_turbine"),
    # 末级再热器进口温度1/2(2026-09-07, 用户指定): 再热沿程链"喷后联箱→末级出口"
    # 之间缺失的中间环节, 喷水/摆角扰动进入末级再热器前的最后实测状态,
    # 定位为再热汽温预测核心上游特征(core=True完整变换集)+快层趋势确认层5s.
    # 模板外(不在313点模板), 历史全NaN, rolling积累+周重训后模型开始利用.
    "01:02TE35-01": ("1#末级再热器进口温度1", "reheat_path_temp"),
    "01:02TE35-02": ("1#末级再热器进口温度2", "reheat_path_temp"),
    # 2026-09-07总表盲区盘点第二批(第一/二梯队+供热流量, 共14点模板外):
    # 再热链第一级屏再进口选后(与02TE35构成四站)+主汽温链分隔屏空档02TE05
    # +烟气侧(低过进出口烟温/炉膛烟温A)+总风量(此前清单无任何风量)
    # +风箱炉膛差压(火焰中心)+主控输出(控制意图)+供热抽汽流量(供热季再热边界).
    "01:02TE96":  ("屏式再热器进口管汽温1(选后)", "reheat_path_temp"),
    "01:02TE98":  ("屏式再热器进口管汽温2(选后)", "reheat_path_temp"),
    "01:02TE05A": ("过热器分隔屏出口连接管道汽温1", "steam_path_temp"),
    "01:02TE05B": ("过热器分隔屏出口连接管道汽温2", "steam_path_temp"),
    "01:07TE11A": ("低温过热器进口左侧烟温", "air_smoke"),
    "01:07TE11B": ("低温过热器进口右侧烟温", "air_smoke"),
    "01:07TE12B": ("低温过热器出口右侧烟温", "air_smoke"),
    "01:07TE40A": ("炉膛烟温A", "air_smoke"),
    "01:TOTAIRFL":  ("锅炉总风量", "air_smoke"),
    "01:TOTALAFSP": ("总风量设定值", "air_smoke"),
    "01:06PDT30":   ("风箱/炉膛差压(三选后)", "air_smoke"),
    "01:BMOUT": ("锅炉主控输出", "fuel"),
    "01:FMOUT": ("燃料主控输出", "fuel"),
    "01:21FT01COR": ("供热蒸汽流量", "load_turbine"),
}


def main():
    if not TEMPLATE.exists():
        raise SystemExit(
            f"未找到PI模板 {TEMPLATE}\n"
            "重建测点清单需要完整的313测点模板(用途/优先级/分组), 请恢复该xlsx后重试.\n"
            "若只需调整个别测点: 直接编辑taglist_u1.csv + 重跑train.py即可.")
    tpl = pd.read_excel(TEMPLATE, header=0).iloc[:, :8]
    tpl.columns = ["seq", "pri", "use", "grp", "tag", "name", "desc", "unit"]
    tpl["tag"] = tpl["tag"].astype(str).str.strip()

    jan = pd.read_csv(JAN_CSV, parse_dates=["ts"]).set_index("ts")
    qual = pd.DataFrame({"good": jan.notna().mean(), "nuniq": jan.nunique()})
    xlsx_cols = set(pd.read_csv(XLSX_CSV, nrows=1).columns) - {"ts"}

    imp = None
    if IMP_CSV.exists():
        imp = pd.read_csv(IMP_CSV).groupby("tag")["r2_drop"].max()

    rows = []
    # 目标与锚点: 直接保留(通过质量检查)
    for _, r in tpl.iterrows():
        if r["use"] not in ("预测目标", "考核锚点"):
            continue
        g = qual["good"].get(r["tag"], 0)
        if g < 0.5 or r["tag"] not in xlsx_cols:
            print(f"  跳过 {r['tag']}({r['name']}): 1月good={g:.0%} 或周数据缺失")
            continue
        rows.append(dict(tag=r["tag"], name=r["name"], grp=r["grp"],
                         use="target" if r["use"] == "预测目标" else "anchor",
                         core=True, pri=r["pri"]))

    # 特征: 按分组重要性排序取top
    feats = tpl[tpl["use"] == "特征"].copy()
    feats["imp"] = feats["tag"].map(imp).fillna(0.0)
    feats["good"] = feats["tag"].map(qual["good"]).fillna(0.0)
    feats["nuniq"] = feats["tag"].map(qual["nuniq"]).fillna(0)
    feats = feats[(feats["good"] >= 0.6) & feats["tag"].isin(xlsx_cols) & (feats["nuniq"] > 2)]
    feats = feats.sort_values(["imp", "seq"], ascending=[False, True])

    chosen = set(r["tag"] for r in rows)
    # 预测目标/核心测点强制入选(通过质量检查后), 不受分组上限约束
    force = CORE_TAGS | {"01:MSPRS", "01:02PT90"}   # 两个压力预测目标
    for _, r in feats.iterrows():
        if r["tag"] in force and r["tag"] not in chosen:
            rows.append(dict(tag=r["tag"], name=r["name"], grp=r["grp"], use="feature",
                             core=True, pri=r["pri"]))
            chosen.add(r["tag"])
    for r in rows:
        if r["tag"] in {"01:MSPRS", "01:02PT90"}:
            r["use"], r["core"] = "target", True
    n_by_grp = {}
    for _, r in feats.iterrows():
        cap = GROUP_CAP.get(r["grp"], 3)
        n = n_by_grp.get(r["grp"], 0)
        # 普通测点到分组上限即止; 重要度>0.005的可突破(硬顶cap+2)
        if r["tag"] in chosen or (n >= cap and r["imp"] <= 0.005):
            continue
        if n >= cap + 2:
            continue
        rows.append(dict(tag=r["tag"], name=r["name"], grp=r["grp"], use="feature",
                         core=r["tag"] in CORE_TAGS, pri=r["pri"]))
        chosen.add(r["tag"])
        n_by_grp[r["grp"]] = n_by_grp.get(r["grp"], 0) + 1

    # 模板外补充测点: 强制入选(core=True), rolling历史积累后由重训纳入模型
    for tag, (name, grp) in EXTRA_TAGS.items():
        if tag not in chosen:
            rows.append(dict(tag=tag, name=name, grp=grp, use="feature",
                             core=True, pri="P1"))
            chosen.add(tag)

    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"taglist: {len(out)} 测点 -> {OUT.name}")
    print(out.groupby(["use", "grp"]).size().to_string())
    print(f"core测点: {out['core'].sum()}")


if __name__ == "__main__":
    main()
