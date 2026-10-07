# -*- coding: utf-8 -*-
"""机号前缀助手(2026-10-07 两号机版).

测点名 = "<机号>:<KKS后缀>", 01:=1号机, 02:=2号机. 两台机为同模板机组,
同名后缀的测点语义一致(镜像总测点表: 01: 8204点 / 02: 7789点, 现役145点
清单同名命中142). 整包切机号 = config.yaml 顶层加一行:

    unit_prefix: "02"        # 缺省"01", 1号机行为与历史版本完全一致

代码里禁止再写死 "01:xxx" 字面量 —— 一律经本模块生成, 保证与config/
taglist同源. 2号机部署方式: 安装后将 config_u2.yaml 复制覆盖 config.yaml
(含 unit_prefix/端口/清单/快层/路径), 无需改任何代码.
"""


def unit_prefix(cfg) -> str:
    """机号前缀: config顶层unit_prefix, 缺省"01"(1号机)."""
    try:
        p = str((cfg or {}).get("unit_prefix", "01") or "01").strip().rstrip(":")
    except AttributeError:
        return "01"
    return p or "01"


def U(cfg, suffix: str) -> str:
    """KKS后缀 -> 完整PI点名("<prefix>:<suffix>")."""
    s = str(suffix).lstrip(":")
    return f"{unit_prefix(cfg)}:{s}"


def tag2cls_map(cfg) -> dict:
    """温度tag -> 越线分类器通道key(main/reheat).

    炉侧02TE92/02TE31(分类器标签口径) + 机侧23TE07/23TE11(在线考核口径),
    双通道映射兼容目标切换; 在线wide列名与config targets的tag必须都能命中.
    """
    return {U(cfg, s): k for s, k in
            (("02TE92", "main"), ("02TE31", "reheat"),
             ("23TE07", "main"), ("23TE11", "reheat"))}


def verify_tags(cfg) -> dict:
    """日报对账实测列(炉侧同名通道, 分类器标签口径): key -> tag."""
    return {"main": U(cfg, "02TE92"), "reheat": U(cfg, "02TE31")}
