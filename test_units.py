# -*- coding: utf-8 -*-
"""两号机版冒烟测试(2026-10-07): unit_prefix机制 + config_u2一致性.

覆盖三层:
  1. units.py 纯函数(前缀缺省/切换/映射表)
  2. config_u2.yaml 与 taglist_u2/fast_tags_u2 的同源一致性
     (目标/锚点/量程/分类器测点必须在2号机清单内, 清单内不得残留01:)
  3. LivePredictor 用2号机配置+空models目录可初始化(等待首训, 不崩)
"""
import csv
import json
from pathlib import Path

import pytest
import yaml

import units
from units import U, unit_prefix, tag2cls_map, verify_tags

HERE = Path(__file__).resolve().parent


# ---------------- 1) units 纯函数 ----------------
def test_unit_prefix_default_and_switch():
    assert unit_prefix({}) == "01"                 # 缺省=1号机(历史行为不变)
    assert unit_prefix(None) == "01"
    assert unit_prefix({"unit_prefix": "02"}) == "02"
    assert unit_prefix({"unit_prefix": "02:"}) == "02"   # 容错: 带冒号剥掉
    assert unit_prefix({"unit_prefix": ""}) == "01"


def test_U_and_maps():
    cfg2 = {"unit_prefix": "02"}
    assert U(cfg2, "23TE07") == "02:23TE07"
    assert U({"unit_prefix": "01"}, "O2AVE") == "01:O2AVE"
    m = tag2cls_map(cfg2)
    assert m == {"02:02TE92": "main", "02:02TE31": "reheat",
                 "02:23TE07": "main", "02:23TE11": "reheat"}
    assert verify_tags(cfg2) == {"main": "02:02TE92", "reheat": "02:02TE31"}


def test_over_cls_short_tags_prefix():
    import over_cls as oc
    assert oc.SHORT_TAGS == oc.short_tags("01")    # 兼容旧引用(1号机口径)
    s2 = oc.short_tags("02")
    assert s2["T_main"] == "02:02TE92" and s2["F2A"] == "02:27FT78"
    assert set(s2) == set(oc.SHORT_TAGS)           # 短名(键)与机号无关


# ---------------- 2) config_u2 与清单一致性 ----------------
@pytest.fixture(scope="module")
def cfg_u2():
    return yaml.safe_load((HERE / "config_u2.yaml").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def tags_u2():
    with open(HERE / "taglist_u2.csv", encoding="utf-8-sig") as f:
        return [r["tag"] for r in csv.DictReader(f)]


def test_config_u2_basics(cfg_u2, tags_u2):
    assert cfg_u2["unit_prefix"] == "02" and cfg_u2["unit"] == "2号机"
    assert cfg_u2["paths"]["taglist"] == "taglist_u2.csv"
    assert cfg_u2["paths"]["train_csv"] == []      # 数据全部来自backfill回取
    assert cfg_u2["fast"]["tags_csv"] == "fast_tags_u2.csv"
    assert int(cfg_u2["ui"]["port"]) == 8051
    assert len(tags_u2) == 142
    assert all(t.startswith("02:") for t in tags_u2)
    # 全文不得残留1号机点名
    assert "01:" not in (HERE / "config_u2.yaml").read_text(encoding="utf-8")


def test_config_u2_tags_in_taglist(cfg_u2, tags_u2):
    """目标/锚点/量程/分类器特征源全部必须在2号机清单内(缺列=静默NaN降级)."""
    tset = set(tags_u2)
    for k, t in cfg_u2["targets"].items():
        assert t["tag"] in tset, f"目标{k}测点{t['tag']}不在taglist_u2"
    for a in t.get("anchor_tags", []):
        assert a in tset
    # 考核锚点(assessment)
    ac = cfg_u2["assessment"]
    for sec in ("main_steam", "reheat_steam"):
        for a in ac[sec]["anchor_tags"]:
            assert a in tset, f"考核锚点{a}不在taglist_u2"
    # sanity量程键
    for k in cfg_u2["sanity_ranges"]:
        assert k in tset, f"量程键{k}不在taglist_u2"
    # 分类器特征源(短名表02口径)
    import over_cls as oc
    for tag in oc.short_tags("02").values():
        assert tag in tset, f"分类器特征源{tag}不在taglist_u2"


def test_fast_tags_u2(cfg_u2):
    with open(HERE / cfg_u2["fast"]["tags_csv"], encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 49
    assert all(r["tag"].startswith("02:") for r in rows)
    assert all(int(r["sample_sec"]) in (1, 5) for r in rows)


# ---------------- 3) 2号机配置 + 空models 可初始化 ----------------
def test_live_predictor_empty_models(tmp_path, cfg_u2):
    """首装无模型: 引擎必须空转等待首训而不是FileNotFoundError."""
    import predict_live as pl
    import copy
    cfg = copy.deepcopy(cfg_u2)
    mdir = tmp_path / "models"
    mdir.mkdir()
    cfg["paths"]["models_dir"] = str(mdir)
    pred = pl.LivePredictor(cfg, restore_state=False)
    assert pred.meta == {} and pred.models == {}
    # 分类器同样无模型文件时自动停用(不抛)
    assert pred.overcls.enabled is False
