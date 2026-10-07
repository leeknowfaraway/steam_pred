# -*- coding: utf-8 -*-
"""深度学习一期(P1, 2026-10-07《实现_P1深度学习与托盘后台.md》Part A).

GRU/TCN/DLinear 赛马 + 分位数/事件多头, 与 LGBM 完全同协议的评测。
零运行时侵入: predict_live/live_ui/train 一行不改, 本包只被 dl/ 内部
与离线 CLI 引用; 训练依赖(torch)只进 requirements-dl.txt(dev 专用
venv), 现场 requirements.txt 一字不动。
"""
