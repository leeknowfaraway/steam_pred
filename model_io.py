# -*- coding: utf-8 -*-
"""模型文件读写(LightGBM): 走Python Unicode文件IO, 规避lightgbm C++层
不支持中文路径的问题(Windows窄字符API, 厂内机器路径常含中文).

写入一律走"临时文件+os.replace"原子替换: 重训中途断电/被杀不会留下半个模型文件,
否则实时进程重启时会加载到截断的模型文本直接瘫痪.
"""
import os
from pathlib import Path

import lightgbm as lgb


def write_text_atomic(path, text):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, p)


def save_booster(booster, path, num_iteration=None):
    txt = booster.model_to_string(num_iteration=num_iteration) if num_iteration \
        else booster.model_to_string()
    write_text_atomic(path, txt)


def load_booster(path):
    txt = Path(path).read_text(encoding="utf-8")
    return lgb.Booster(model_str=txt)
