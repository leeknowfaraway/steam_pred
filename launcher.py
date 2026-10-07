# -*- coding: utf-8 -*-
"""打包入口(launcher): PyInstaller以本文件为入口生成 steam_pred.exe.

用法(打包后): steam_pred.exe [ui|predict|train|fetch|calib|report|diagnose] [参数...]
  ui        曲线界面+预测引擎(默认)
  predict   无界面预测主程序
  train     重训12个模型
  fetch     PI原始值取数(回填rolling/体检/快层试点: --fast/--fast-health/--fast-backfill), 参数见 fetch_pi.py
  calib     喷水增益实证校准(开环事件对齐回归 -> models/gain_calib.json), 参数见 calibrate_gain.py
  report    生成某日HTML日报(默认昨天), 参数见 report_daily.py
  diagnose  PI取数连通性自检, 参数见 pi_source.py (--server/--tag)
"""
import sys

cmd = sys.argv[1] if len(sys.argv) > 1 else "ui"
sys.argv = [sys.argv[0]] + sys.argv[2:]

if cmd == "train":
    from train import main
    main()
elif cmd == "predict":
    import predict_live
    predict_live.main()
elif cmd == "ui":
    import live_ui
    live_ui.main()
elif cmd == "fetch":
    import fetch_pi
    fetch_pi.main()
elif cmd == "calib":
    import calibrate_gain
    calibrate_gain.main()
elif cmd == "report":
    import report_daily
    report_daily.main()
elif cmd == "diagnose":
    import argparse
    from pathlib import Path
    import yaml
    import pi_source
    ap = argparse.ArgumentParser(description="PI取数连通性自检(exe)")
    ap.add_argument("--diagnose", action="store_true", help="运行自检(默认)")
    ap.add_argument("--server", default=None, help="PI服务器地址(默认读config)")
    ap.add_argument("--tag", default=None, help="用哪个测点试取数(默认第一个预测目标)")
    a = ap.parse_args()
    root = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) \
        else Path(pi_source.__file__).resolve().parent
    cfg = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    pi_source.diagnose(cfg, server=a.server, tag=a.tag)
else:
    print("用法: steam_pred.exe [ui|predict|train|fetch|calib|report|diagnose] [参数...]; 默认 ui")
    sys.exit(2)
