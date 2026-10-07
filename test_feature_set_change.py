# -*- coding: utf-8 -*-
"""混代自对齐验证·列集变化用例(2026-09-15阶段3.3, 改进计划先验证再动手).

背景: 阶段3特征列集变化(147点→145点, 移除07TE40A/B 24列, 新增__drv_*派生9列).
验证 model_io/按booster自身feature_name对齐 的行为:
  A. 旧booster(1301列, 无__drv_*) 遇 新特征矩阵(1286列, 含__drv_*):
     新列被忽略, 缺列(07TE40特征)补NaN, 预测有限值成功;
  B. 新booster 遇 旧口径矩阵(147点无派生): __drv_*缺列NaN降级, 预测成功;
  C. LivePredictor整链路predict在两种错配上均不抛错(R1/R2照常评估).
依赖train_ab/old与train_ab/newfull两个变体模型(本地A/B门禁产物); 缺失时跳过并提示.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, r"E:\QWYCNEW\steam_pred")
import predict_live as pl
from features import build_features
from model_io import load_booster

ROOT = pl.ROOT
HERE = ROOT / "train_ab"
ROLL = r"E:\QWYCNEW\实际数据\NEWDATA\history\rolling.csv"
need = [HERE / "old" / "models", HERE / "newfull" / "models"]
if not all((p / "meta.json").exists() for p in need):
    print("[skip] 变体模型未训练(train_ab/old|newfull), 列集变化用例跳过")
    sys.exit(0)

cfg_cur = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
cfg_old = yaml.safe_load((HERE / "old" / "config.yaml").read_text(encoding="utf-8"))
tl_cur = pd.read_csv(ROOT / "taglist_u1.csv")           # 145点
tl_old = pd.read_csv(HERE / "old" / "taglist_u1.csv")   # 147点

roll = pd.read_csv(ROLL, encoding="utf-8-sig")
roll["ts"] = pd.to_datetime(roll["ts"])
roll = roll.set_index("ts").sort_index()
wide = roll.tail(95).copy()

# 特征列集事实核查
X_new = build_features(wide, "01:23TE11", tl_cur, cfg_cur)
X_old = build_features(wide, "01:23TE11", tl_old, cfg_old)
old_cols = json.loads((HERE / "old" / "models" / "meta.json")
                      .read_text(encoding="utf-8"))["feature_cols"]
new_cols = json.loads((HERE / "newfull" / "models" / "meta.json")
                      .read_text(encoding="utf-8"))["feature_cols"]
print(f"X_new={len(X_new.columns)}列(含__drv_:{sum('__drv_' in c for c in X_new.columns)}) "
      f"X_old={len(X_old.columns)}列 | meta old={len(old_cols)} new={len(new_cols)}")
assert any("__drv_" in c for c in new_cols) and not any("__drv_" in c for c in old_cols)
dropped = [c for c in old_cols if c not in new_cols and "07TE40" in c]
print(f"07TE40特征列在旧集有{len(dropped)}列, 新集0列")

# ---- A. 旧booster遇新矩阵 ----
b_old = load_booster(HERE / "old" / "models" / "reheat_steam_temp_h5.txt")
xa = X_new.iloc[[-1]].reindex(columns=b_old.feature_name())
assert list(xa.columns) == b_old.feature_name()
va = float(b_old.predict(xa)[0])
n_nan_cols = int(xa.isna().all().sum())
print(f"[A] 旧booster(自身{len(b_old.feature_name())}列)喂新矩阵: pred={va:.2f}, "
      f"整列NaN的缺列={n_nan_cols}(含07TE40与旧列头NaN, 正常降级)")
assert np.isfinite(va)

# ---- B. 新booster遇旧口径矩阵 ----
b_new = load_booster(HERE / "newfull" / "models" / "reheat_steam_temp_h5.txt")
xb = X_old.iloc[[-1]].reindex(columns=b_new.feature_name())
vb = float(b_new.predict(xb)[0])
drv_nan = [c for c in b_new.feature_name() if c.startswith("__drv_")
           and c not in X_old.columns]
print(f"[B] 新booster喂旧口径矩阵: pred={vb:.2f}, __drv_缺列={len(drv_nan)}(NaN降级)")
assert np.isfinite(vb) and len(drv_nan) == 9

# ---- C. LivePredictor整链路(两种错配各跑一轮predict) ----
for tag, mdir, tlist, fcfg in (
        ("旧模型+新清单", HERE / "old" / "models", tl_cur, cfg_cur),
        ("新模型+旧清单", HERE / "newfull" / "models", tl_old, cfg_old)):
    cfg = json.loads(json.dumps(cfg_cur, ensure_ascii=False))
    cfg["paths"]["models_dir"] = str(mdir)
    cfg["paths"]["taglist"] = str(ROOT / "taglist_u1.csv") if tlist is tl_cur \
        else str(HERE / "old" / "taglist_u1.csv")
    if tlist is tl_old:
        cfg["features"]["derived"] = {"enabled": False}
    p = pl.LivePredictor(cfg)
    p.risk.save = lambda: None
    p._save_state = lambda: None
    r = p.predict(wide)
    row = r[r["目标"] == "再热汽温"].iloc[-1]
    print(f"[C] {tag}: predict OK, +5min={row['+5min']}, 报警=[{row['报警']}], "
          f"征兆=[{row['工况征兆']}]")
    assert pd.notna(row["+5min"])
    del p

print("\n全部通过: 列集变化下混代自对齐按列名工作, 新列被旧模型忽略/缺列NaN降级")
