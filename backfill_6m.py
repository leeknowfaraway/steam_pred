# -*- coding: utf-8 -*-
"""六个月历史回取独立入口(PyInstaller打包为 backfill_6m.exe).

用法(打包后, 双击或命令行):
  backfill_6m.exe                    # 取最近6个月(183天)取点清单全部测点
  backfill_6m.exe --days 365         # 自定义天数
  backfill_6m.exe --start 2026-03-01 # 从指定日期取到现在
  backfill_6m.exe --chunk-days 15    # 每块15天(默认30, 断点续取按块)
  backfill_6m.exe --dry-run          # 只看计划(测点数/分块/输出文件/DLL状态), 不连PI
  backfill_6m.exe --no-resume        # 忽略已有块强制重取

做什么: 用AF SDK按RecordedValues读 taglist_u1.csv 全部测点的原始归档值,
按块(默认30天)网格化到1分钟并落盘 data/recorded_u1_<块起>-<块止>.csv;
train.py 重训时自动纳入(discover_data_archives), 不动rolling、无需停实时端.
跑到一半断掉/被中断: 重跑同一命令即可, 已完成块自动跳过.

在哪台机器跑: 任意能访问PI服务器(默认172.21.224.25, Windows集成认证)的厂内电脑,
无需Python/任何依赖 —— 但需要 AF SDK:
  1) 机器装过PI客户端(PI DataLink/AF Client)即可直接运行; 或
  2) 从装过PI客户端的电脑拷 OSIsoft.AFSDK.dll(几MB那个, 建议整个
     PublicAssemblies\\4.0 文件夹)到本exe同目录 —— 程序会自动发现.
  .NET Framework 4.x为Windows自带. 不确定时先跑 --dry-run 看DLL状态.

取完后: 运行 steam_pred.exe train 触发重训, 模型即开始利用六个月历史
(含2026-09-07新补的23个盲区测点; 模板外测点的历史正是靠本次回取补齐).
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) \
    else Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_DAYS = 183   # 六个月


def main():
    ap = argparse.ArgumentParser(
        description="AF SDK六个月历史回取: 取点清单全测点 -> data/recorded_u1_*.csv(断点续取)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--days", type=float, default=DEFAULT_DAYS,
                    help="取最近N天(与--start二选一, 默认183=六个月)")
    ap.add_argument("--start", default=None, help="起始日期 YYYY-MM-DD(与--days二选一)")
    ap.add_argument("--end", default=None, help="结束时间(默认现在)")
    ap.add_argument("--chunk-days", type=int, default=30,
                    help="分块天数: 每块独立成文件, 已存在块重跑时跳过(断点续取粒度)")
    ap.add_argument("--ffill-limit", type=int, default=30, help="网格化前向填充上限(分钟)")
    ap.add_argument("--dry-run", action="store_true",
                    help="只打印计划(测点/分块/文件/DLL状态), 不连PI不取数")
    ap.add_argument("--no-resume", action="store_true", help="忽略已有块全部重取")
    args = ap.parse_args()

    cfg_path = ROOT / "config.yaml"
    if not cfg_path.exists():
        raise SystemExit(f"未找到配置 {cfg_path} —— 请保持部署包目录结构完整后重试")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    taglist = pd.read_csv(ROOT / cfg["paths"]["taglist"])
    tags = [str(t) for t in taglist["tag"]]

    end = pd.Timestamp(args.end) if args.end else pd.Timestamp.now()
    if args.start:
        start = pd.Timestamp(args.start)
    else:
        start = end - pd.Timedelta(days=args.days)
    if start >= end:
        raise SystemExit(f"起始时间须早于结束时间: {start} >= {end}")

    server = (cfg["pi"].get("afsdk") or {}).get("server") \
        or cfg["pi"].get("datalink_server", "172.21.224.25")

    print("=" * 62)
    from units import unit_prefix
    pre = unit_prefix(cfg)
    print(f"QWYC {pre}号机 六个月历史回取(AF SDK / RecordedValues / 断点续取)")
    print("=" * 62)
    print(f"测点清单: {cfg['paths']['taglist']} 共{len(tags)}点")
    print(f"PI服务器: {server} (Windows集成认证)")
    print(f"时间范围: {start:%Y-%m-%d %H:%M} ~ {end:%Y-%m-%d %H:%M}")

    if args.dry_run:
        import pi_source
        dll = pi_source.find_afsdk_dll(cfg["pi"].get("afsdk") or {})
        print(f"AF SDK DLL: {dll or '未找到!'}")
        if not dll:
            print("  解决: 本机安装PI客户端, 或从装过PI客户端的电脑拷OSIsoft.AFSDK.dll"
                  "(建议整个PublicAssemblies\\4.0文件夹)到本exe同目录")
        import fetch_pi
        files = fetch_pi.train_backfill(cfg, taglist, start, end,
                                        chunk_days=args.chunk_days,
                                        dry_run=True)
        print(f"\n[dry-run] 共{len(files)}块待落盘到 data/ (去掉--dry-run开始取数)")
        return

    import fetch_pi
    fetch_pi.train_backfill(cfg, taglist, start, end,
                            chunk_days=args.chunk_days,
                            ffill_limit=args.ffill_limit,
                            resume=not args.no_resume)
    print("\n下一步: steam_pred.exe train (重训后模型自动利用全部历史)")


if __name__ == "__main__":
    main()
