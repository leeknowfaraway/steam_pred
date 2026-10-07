# -*- coding: utf-8 -*-
"""搭建2026-09-24 M3训练冒烟沙箱: _trainbox/ 下用一周历史数据全流程跑一次
train.py(量程清洗生效/模型产物生成/meta列集不变), 不动真实models/history.

用法: python _trainbox_setup.py  (之后 cd _trainbox && python train.py)
"""
import shutil
import sys
from pathlib import Path

SRC = Path("E:/QWYCNEW/data/data_raw/unit1/u1_xlsx_20260808-20260814.csv")
HERE = Path(__file__).resolve().parent
BOX = HERE / "_trainbox"


def main():
    if BOX.exists():
        shutil.rmtree(BOX)
    BOX.mkdir()
    for p in HERE.glob("*.py"):
        if p.name.startswith("_"):
            continue
        shutil.copy(p, BOX / p.name)
    for f in ("taglist_u1.csv", "fast_tags.csv", "over_cls.json"):
        src = HERE / f
        if src.exists():
            shutil.copy(src, BOX / f)
    (BOX / "data").mkdir()
    shutil.copy(SRC, BOX / "data" / "u1_smoke.csv")
    # config: 训练/测试都指向冒烟子集, 输出目录就地; sanity_ranges等段原样保留
    cfg_txt = (HERE / "config.yaml").read_text(encoding="utf-8")
    cfg_txt = cfg_txt.replace("train_csv:", "train_csv_unused:")
    cfg_txt += (
        '\n# --- 冒烟覆盖段(_trainbox_setup追加) ---\n'
        'paths_smoke_note: ""\n'
    )
    # 直接改yaml的train_csv列表不易文本化, 走环境无关的稳妥法: 重写paths段关键键
    import yaml
    cfg = yaml.safe_load(cfg_txt)
    cfg["paths"]["train_csv"] = ["data/u1_smoke.csv"]
    # 测试集指向不存在文件: load_wide(required=False)降级跳过 —— train==test
    # 同文件会触发防泄漏剔除(测试窗前15min全部剔除), 训练集变0行
    cfg["paths"]["test_csv"] = ["data/_none.csv"]
    cfg["paths"]["reports_dir"] = "reports"
    cfg["train"]["params"]["num_leaves"] = 31
    (BOX / "config.yaml").write_text(
        yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print(f"训练冒烟沙箱就绪: {BOX}")


if __name__ == "__main__":
    sys.exit(main())
