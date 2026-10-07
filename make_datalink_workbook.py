# -*- coding: utf-8 -*-
"""生成PI DataLink实时取数工作簿(103个精选测点, 布局与1号机_1分钟模板完全一致).

用法:
  python make_datalink_workbook.py                    # 生成 取数工作簿_实时.xlsx(默认带PIArcVal公式)
  python make_datalink_workbook.py --hours 6          # 时间列覆盖最近6小时
  python make_datalink_workbook.py --server 172.21.224.25
  python make_datalink_workbook.py --no-formulas      # 只生成空表(手动用DataLink填充)

公式采用厂内现有PI表格同款 PIArcVal(单点归档值, 插值模式, auto连接):
  =PIArcVal($E{行}, {列}$1, 0, "服务器IP", "auto")     # $E=Tag列, 第1行=时间

生成后在装有PI DataLink的机器上: 打开(公式自动/全部刷新 Ctrl+Alt+F9) -> 另存 ->
config.yaml 的 pi.excel_file 指向该文件 -> 运行 predict_live.py / live_ui.py
"""
import argparse
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "取数工作簿_实时.xlsx"
GUIDE = [
    ["PI DataLink 实时取数工作簿 使用步骤"],
    [""],
    ["1. 本工作簿Sheet[PI数据]布局与《1号机_1分钟》模板一致: 第1行=时间(第12列起), 每行一个测点(第5列=Tag)。"],
    ["2. 已内置公式, 无需手动填充: 时间行=FLOOR(NOW()…)自动滚到当前时刻; 数据区=PIArcVal($Tag,时间,0,服务器,auto)"],
    ["   (厂内现有PI表格同款, 单点插值归档值)。在装有PI DataLink的Excel中打开即自动计算; 未刷新可按F9。"],
    ["3. 打开/计算后 保存(Ctrl+S), 保持文件关闭或未被独占锁定。程序每分钟读取该文件的最新计算结果。"],
    ["4. 修改 steam_pred/config.yaml: pi.mode=excel, pi.excel_file=本文件路径。"],
    ["5. 运行: python predict_live.py 或 python live_ui.py (读取工作簿并预测未来5/10/15分钟)。"],
    [""],
    ["提示: 时间行随NOW()滚动, 无需重新生成工作簿; 若#NAME?说明该机器未装PI DataLink。"],
    ["      PI服务器地址可用 --server 参数或config pi.datalink_server 修改。"],
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=int, default=3, help="时间列覆盖最近N小时(默认3)")
    ap.add_argument("--server", default=None,
                    help="PI服务器地址(默认读config pi.datalink_server)")
    ap.add_argument("--formulas", dest="formulas", action="store_true", default=True,
                    help="写入PIArcVal公式(默认开)")
    ap.add_argument("--no-formulas", dest="formulas", action="store_false",
                    help="只生成空表, 手动用DataLink填充")
    args = ap.parse_args()

    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    server = args.server or cfg.get("pi", {}).get("datalink_server", "172.21.224.25")

    taglist = pd.read_csv(ROOT / "taglist_u1.csv")
    # PI模板(元数据来源): 优先旧名, 回退根目录"第1卷"文件(同一布局)
    tpl_path = next((ROOT / p for p in (
        "../1号机_1分钟_20260808.xlsx",
        "../1号机_第1卷_202600808-20260814.xlsx",
    ) if (ROOT / p).exists()), None)
    if tpl_path is not None and tpl_path.exists():
        tpl = pd.read_excel(tpl_path, header=0).iloc[:, :8]
        tpl.columns = ["seq", "pri", "use", "grp", "tag", "name", "desc", "unit"]
        tpl["tag"] = tpl["tag"].astype(str).str.strip()
        meta = tpl[tpl["tag"].isin(set(taglist["tag"]))].copy()
        # 模板外补充测点(如摆动燃烧器5点)用taglist自身元数据补齐, 不能漏掉
        have = set(meta["tag"])
        extra = taglist[~taglist["tag"].astype(str).str.strip().isin(have)].copy()
        if len(extra):
            rows = []
            for k, (_, r) in enumerate(extra.iterrows(), start=1):
                rows.append(dict(seq=10000 + k, pri=r.get("pri", "P1"),
                                 use=r.get("use", "特征"), grp=r.get("grp", ""),
                                 tag=str(r["tag"]).strip(), name=r.get("name", ""),
                                 desc="(模板外补充)", unit=""))
            meta = pd.concat([meta, pd.DataFrame(rows)], ignore_index=True)
    else:
        # 模板xlsx不存在时直接用taglist生成(描述/单位留空, 不影响取数)
        print("[warn] 未找到PI模板xlsx, 使用taglist_u1.csv生成(描述/单位列为空)")
        meta = taglist.copy()
        meta["seq"] = range(1, len(meta) + 1)
        meta["desc"], meta["unit"] = "", ""
        meta = meta[["seq", "pri", "use", "grp", "tag", "name", "desc", "unit"]]

    now = pd.Timestamp.now().floor("1min")
    ts = pd.date_range(now - pd.Timedelta(hours=args.hours), now, freq="1min")
    ncol = len(ts)          # 时间列数
    span_min = ncol - 1     # 首列距当前分钟的偏移

    from openpyxl.utils import get_column_letter as gcl
    with pd.ExcelWriter(OUT, engine="openpyxl") as w:
        pd.DataFrame(GUIDE).to_excel(w, sheet_name="使用说明", index=False, header=False)
        df = pd.DataFrame(index=range(len(meta) + 1), columns=range(11 + ncol))
        df.iloc[0, 0:8] = ["序号", "优先级", "用途", "分组", "对应Tag", "名称", "描述", "单位"]
        df.iloc[0, 8], df.iloc[0, 9], df.iloc[0, 10] = "采样间隔", "开始时间", "结束时间"
        # 时间行用NOW()公式: 每次计算自动滚到当前时刻, PIArcVal随之取到最新值
        for j in range(ncol):
            df.iloc[0, 11 + j] = f'=FLOOR(NOW()-TIME(0,{span_min - j},0),"0:01")'
        for i, (_, r) in enumerate(meta.iterrows(), start=1):
            df.iloc[i, 0:8] = [r["seq"], r["pri"], r["use"], r["grp"], r["tag"], r["name"], r["desc"], r["unit"]]
            df.iloc[i, 8] = "1分钟(瞬时值/插值, 勿用平均)"
            df.iloc[i, 9], df.iloc[i, 10] = f"=FLOOR(NOW()-TIME(0,{span_min},0),\"0:01\")", '=FLOOR(NOW(),"0:01")'
            # 厂内同款: =PIArcVal($E行, 列$1, 0, "服务器", "auto")
            # df.iloc[i]对应Excel第i+1行(Tag列=E), 时间在第1行
            for j in range(ncol):
                col = gcl(12 + j)
                if args.formulas:
                    df.iloc[i, 11 + j] = (f'=PIArcVal($E{i + 1},{col}$1,0,"{server}","auto")')
                else:
                    df.iloc[i, 11 + j] = None   # --no-formulas: 留空供手动填充
        df.to_excel(w, sheet_name="PI数据", index=False, header=False)
    print(f"已生成 {OUT}: {len(meta)}测点 × {ncol}分钟(滚动窗口{args.hours}h, 时间行=NOW()公式)"
          + (f", PIArcVal公式@{server}" if args.formulas else ", 无公式"))


if __name__ == "__main__":
    main()

