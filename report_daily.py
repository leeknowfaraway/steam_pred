# -*- coding: utf-8 -*-
"""每日自动日报: 汇总预测运行/报警/自评精度/考核结算/守卫日志为一份HTML, 交班直接看.

数据源(全部容错, 缺哪块跳过哪块):
  output/predictions.csv        逐分钟预测(报警/预警提示统计; 触发原因列=事件轮留痕)
  output/accuracy_report.csv    最近24h自评指标(每个数据日自动刷新的最新快照)
  output/accuracy_stratified.csv 分层自评(模式分桶+事件轮vs常规轮, 2026-09-09)
  output/trigger_log.csv        事件触发日志(阀位阶跃/模式切换, 含被防抖吸收的)
  output/shift_assessment.csv   换班考核结算(0/8/16点)
  output/guard_log.csv          数据停滞守卫拦截记录
  history/rolling.csv           当日滚动存档行数(数据完整度)
  state/last_auto_train.json    上次自动重训时间

用法:
  python report_daily.py                # 生成昨天的日报
  python report_daily.py 2026-09-03     # 指定日期(补算)
  (运行中的程序在日期翻转时会自动生成昨日日报, 本命令用于补算/查阅)

输出: output/daily/日报_YYYY-MM-DD.html (离线可用, 单文件无外部资源)
"""
import json
import sys
from pathlib import Path

import pandas as pd

from model_io import write_text_atomic

ROOT = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) \
    else Path(__file__).resolve().parent


def _read_csv_safe(p, **kw):
    p = Path(p)
    if not p.exists() or p.stat().st_size == 0:
        return None
    kw.setdefault("encoding", "utf-8-sig")   # BOM存在则剥离, 无BOM也兼容
    try:
        return pd.read_csv(p, **kw)
    except Exception:
        return None


def has_data(day, cfg=None):
    """该数据日是否有预测记录(供重启补生成日报前判断, 避免生成空占位日报)."""
    outdir = _outdir(cfg)
    pred = _read_csv_safe(outdir / "predictions.csv", usecols=["时间"],
                          dtype={"时间": str})
    if pred is None or not len(pred):
        return False
    return bool((pred["时间"].astype(str).str.startswith(str(day)[:10])).any())


def _outdir(cfg):
    """输出目录: 默认ROOT/output, config output.dir显式改过则跟随(与写入端一致)."""
    od = ((cfg or {}).get("output") or {}).get("dir")
    return (ROOT / "output") if (not od or str(od) == "output") else (ROOT / str(od)).resolve()


def _day_rows(df, col, day):
    if df is None or col not in df.columns:
        return pd.DataFrame()
    s = df[col].astype(str)
    return df[s.str.startswith(day)]


def _tbl(df, max_rows=60):
    """DataFrame -> 紧凑HTML表(空表给占位说明)."""
    if df is None or len(df) == 0:
        return '<p class="dim">（当日无记录）</p>'
    d = df.head(max_rows)
    cols = [c for c in d.columns if c != "tag"]
    head = "".join(f"<th>{c}</th>" for c in cols)
    rows = []
    for _, r in d.iterrows():
        rows.append("<tr>" + "".join(
            f"<td>{'' if pd.isna(r[c]) else r[c]}</td>" for c in cols) + "</tr>")
    more = f'<p class="dim">…仅展示前{max_rows}行, 共{len(df)}行</p>' if len(df) > max_rows else ""
    return f'<table><tr>{head}</tr>{"".join(rows)}</table>{more}'


def generate(day, cfg=None):
    """生成指定日期的日报, 返回输出路径(Path)."""
    day = str(day)[:10]
    if cfg is None:
        # 测试/独立运行形态下ROOT可能指向无config.yaml的目录: 降级空配置,
        # 分类器等可选段自然跳过, 日报主体(报警/自评/考核)照常产出
        try:
            import yaml
            cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
        except Exception:
            cfg = {"targets": {}}
    outdir = _outdir(cfg)
    daily_dir = outdir / "daily"
    daily_dir.mkdir(parents=True, exist_ok=True)

    pred = _read_csv_safe(outdir / "predictions.csv", dtype={"时间": str})
    pd_day = _day_rows(pred, "时间", day)
    n_rounds = pd_day["时间"].nunique() if len(pd_day) else 0
    # 旧格式predictions.csv可能没有"报警"/"预警提示"列: 列缺失时按0, 不能让
    # 空Series索引非空DataFrame的IndexingError毁掉整份日报
    n_alarm = len(pd_day[pd_day["报警"].fillna("") != ""]) \
        if len(pd_day) and "报警" in pd_day.columns else 0
    n_note = len(pd_day[pd_day["预警提示"].fillna("") != ""]) \
        if len(pd_day) and "预警提示" in pd_day.columns else 0
    # 报警/预警提示文本统计(按目标去重计数)
    alarm_rows, note_rows = [], []
    if len(pd_day):
        if "报警" in pd_day.columns:
            a = pd_day[pd_day["报警"].fillna("") != ""]
            for (tgt, txt), g in a.groupby(["目标", "报警"]):
                alarm_rows.append({"目标": tgt, "报警内容": txt[:80], "次数": len(g)})
        if "预警提示" in pd_day.columns:
            nt = pd_day[pd_day["预警提示"].fillna("") != ""]
            for (tgt, txt), g in nt.groupby(["目标", "预警提示"]):
                note_rows.append({"目标": tgt, "提示内容": txt[:80], "次数": len(g)})
    alarm_stat = pd.DataFrame(alarm_rows).sort_values("次数", ascending=False) \
        if alarm_rows else pd.DataFrame()
    note_stat = pd.DataFrame(note_rows).sort_values("次数", ascending=False) \
        if note_rows else pd.DataFrame()

    # 工况征兆统计(2026-09-15阶段1): 每班高危/注意分钟数与高危触发次数(无->高危
    # 起段数)。观测口径, 不进考核 —— 占空比对照回测预期20~30%(阶段4连续>40%
    # 应复查阈值); 提示级状态与报警通道统计互不影响
    prec_stat = pd.DataFrame()
    if len(pd_day) and "工况征兆" in pd_day.columns:
        dd = pd_day.drop_duplicates(subset=["时间"])
        ts = pd.to_datetime(dd["时间"], errors="coerce")
        pv = dd["工况征兆"].astype(str)
        hi = pv.str.startswith("高危")
        at = pv.str.startswith("注意")
        rows_p = []
        for lo in (0, 8, 16):
            m = ((ts.dt.hour >= lo) & (ts.dt.hour < lo + 8)) if lo < 16 \
                else (ts.dt.hour >= 16)
            h = (hi & m).reset_index(drop=True)
            n_trig = int((h & ~h.shift(1, fill_value=False)).sum()) if len(h) else 0
            rows_p.append({"班次": f"{lo:02d}:00~{(lo + 8) % 24:02d}:00",
                           "高危分钟数": int(h.sum()), "高危触发次数": n_trig,
                           "注意分钟数": int((at & m).sum()),
                           "有记录分钟数": int(m.sum())})
        prec_stat = pd.DataFrame(rows_p)

    # 报警核实(2026-09-18对账底座): alarm_log当日行按目标x类型汇总, 已核行的
    # 兑现/误报分开计数 —— 此前报警只有产出统计, P10/P90路径成警是否兑现无从看
    alarm_verify = pd.DataFrame()
    alm = _read_csv_safe(outdir / "alarm_log.csv",
                         dtype={"数据时间": str, "核实截止": str})
    if alm is not None and len(alm) and "数据时间" in alm.columns:
        aday = _day_rows(alm, "数据时间", day)

        def _kind(txt):
            t = str(txt)
            if t.startswith("实测已超温"):
                return "R1实测越线"
            if "置信度高" in t:
                return "P10高置信"
            if "超温风险" in t or "预计超温" in t:
                return "P90/预测过线"
            return "其他"
        if len(aday):
            aday = aday.copy()
            aday["类型"] = aday["报警内容"].map(_kind)
            rows_a = []
            for (tgt, kd), g in aday.groupby(["目标", "类型"]):
                rows_a.append({
                    "目标": tgt, "报警类型": kd, "报警分钟数": len(g),
                    "兑现(越线)": int((g["越线"] == "是").sum()),
                    "未兑现": int((g["越线"] == "否").sum()),
                    "待核/缺数": int(len(g) - int((g["越线"] == "是").sum())
                                     - int((g["越线"] == "否").sum()))})
            alarm_verify = pd.DataFrame(rows_a).sort_values(
                ["目标", "报警类型"])

    # 越线概率提示统计(2026-09-18): 分类器概率过阈值的分钟数/起段数 + 到期对账
    # (t+15min窗口rolling实测峰值>=545=兑现) —— 提示级的在线实效就看这张表
    cls_stat = pd.DataFrame()
    if len(pd_day) and "越线概率" in pd_day.columns:
        thr = {}
        jf = ROOT / ((cfg or {}).get("paths") or {}).get("models_dir", "models") \
            / "over_cls.json"
        try:
            _m = json.loads(jf.read_text(encoding="utf-8"))
            thr = {k: float(v.get("threshold", 0.8))
                   for k, v in _m.items() if isinstance(v, dict)}
        except Exception:
            thr = {}
        thr.update({k: float(v) for k, v in
                    ((cfg.get("over_cls") or {}).get("thresholds") or {}).items()
                    if k not in thr})
        from units import tag2cls_map, verify_tags
        tag2ck = tag2cls_map(cfg)
        # 对账实测列=炉侧同名通道(分类器标签口径; 02TE92/02TE31在taglist在册,
        # rolling有列), 不随在线目标切机侧而漂移
        ver_tag = verify_tags(cfg)
        name2tag = {t["name"]: t["tag"] for t in cfg["targets"].values()}
        # rolling实测(只需两通道炉侧列): 提示时刻+15min窗内实测峰值>=545=兑现
        roll2 = _read_csv_safe(ROOT / "history" / "rolling.csv",
                               usecols=lambda c: c == "ts"
                               or c in set(ver_tag.values()))
        if roll2 is not None and len(roll2):
            roll2["ts"] = pd.to_datetime(roll2["ts"], errors="coerce")
            roll2 = roll2.dropna(subset=["ts"]).set_index("ts").sort_index()
        else:
            roll2 = None
        dd = pd_day.drop_duplicates(subset=["时间"]).copy()
        dd["_ts"] = pd.to_datetime(dd["时间"], errors="coerce")
        rows_c = []
        for name, tag in name2tag.items():
            ck = tag2ck.get(tag)
            t0 = thr.get(ck)
            sub = dd[(dd["目标"] == name) & dd["越线概率"].notna()]
            if ck is None or t0 is None or not len(sub):
                continue
            sub = sub.sort_values("_ts")
            hot = sub["_ts"][pd.to_numeric(sub["越线概率"],
                                           errors="coerce") >= t0]
            if not len(hot):
                continue
            # 起段数: 断开>30min为新段(与在线ClsHintState.hyst同口径)
            n_seg = int((hot.diff() > pd.Timedelta(minutes=30)).sum()) + 1
            ok = miss = pend = 0
            vtag = ver_tag[ck]
            for tsv in hot:
                due = tsv + pd.Timedelta(minutes=15)
                if roll2 is None or due > roll2.index.max():
                    pend += 1        # 当日末尾尚未到期(次日日报自然补齐)
                    continue
                seg = roll2[vtag].loc[(roll2.index > tsv)
                                      & (roll2.index <= due)].dropna()
                if not len(seg):
                    pend += 1
                elif float(seg.max()) >= 545.0:
                    ok += 1
                else:
                    miss += 1
            rows_c.append({"目标": name, f"提示分钟数(≥{t0:.2f})": len(hot),
                           "提示起段数": n_seg, "到期兑现": ok,
                           "到期未兑现": miss, "未到期/缺数据": pend})
        cls_stat = pd.DataFrame(rows_c)

    acc = _read_csv_safe(outdir / "accuracy_report.csv")
    # 分层评估扩维(2026-09-09 F): 模式分桶(自动/手动/切换后30min)+事件轮对比,
    # 与整体自评同点位同口径 —— B/C两个触发机制的实效都在这张表看
    strat = _read_csv_safe(outdir / "accuracy_stratified.csv")
    # 事件触发日志(B/C): 当日阀位阶跃/模式切换事件(含被防抖吸收的)
    trig_all = _read_csv_safe(outdir / "trigger_log.csv", dtype=str)
    trig = _day_rows(trig_all, "墙钟时间", day) if trig_all is not None \
        and "墙钟时间" in (trig_all.columns if trig_all is not None else []) \
        else pd.DataFrame()
    n_trig_fired = len(trig[trig["结果"].fillna("").str.contains("触发")]) \
        if len(trig) and "结果" in trig.columns else 0
    shift = _day_rows(_read_csv_safe(outdir / "shift_assessment.csv"), "班次", day)
    guard = _day_rows(_read_csv_safe(outdir / "guard_log.csv", dtype=str), "墙钟时间", day)
    # 测点取数巡检(2026-09-07): 只列异常行(取不到数/稀疏), 全正常时不占版面
    watch_all = _read_csv_safe(outdir / "tag_watch_report.csv")
    watch = watch_all[watch_all["状态"] != "正常"] \
        if watch_all is not None and "状态" in watch_all.columns else None

    roll = _read_csv_safe(ROOT / "history" / "rolling.csv", usecols=["ts"])
    n_roll = int((roll["ts"].astype(str).str.startswith(day)).sum()) if roll is not None else 0

    last_train = ""
    mk = ROOT / "state" / "last_auto_train.json"
    if mk.exists():
        try:
            last_train = json.loads(mk.read_text(encoding="utf-8")).get("ts", "")[:19]
        except Exception:
            pass

    def card(v, label, cls=""):
        return f'<div class="card{cls}"><div class="v">{v}</div><div class="l">{label}</div></div>'

    html = f"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">
<title>汽温汽压预测日报 {day}</title>
<style>
body{{background:#0e1521;color:#dbe7f5;font:14px/1.6 "Microsoft YaHei",system-ui,sans-serif;
padding:20px;max-width:1100px;margin:0 auto}}
h1{{font-size:19px;margin:0 0 2px}} h2{{font-size:15px;margin:22px 0 8px;color:#9fc3e8}}
.dim{{color:#7d93b0;font-size:12.5px}}
.cards{{display:flex;gap:10px;flex-wrap:wrap;margin:12px 0}}
.card{{background:#16202f;border:1px solid #243247;border-radius:9px;padding:10px 16px;min-width:130px}}
.card .v{{font-size:22px;font-weight:700;color:#7ec8ff;font-variant-numeric:tabular-nums}}
.card .l{{font-size:12px;color:#7d93b0}}
.card.warn .v{{color:#ffb74d}}
table{{border-collapse:collapse;width:100%;font-size:12.5px;background:#16202f}}
th,td{{border:1px solid #243247;padding:5px 9px;text-align:left;white-space:nowrap}}
th{{background:#1d2a3d;color:#9fc3e8}} td{{font-variant-numeric:tabular-nums}}
footer{{margin-top:24px;color:#7d93b0;font-size:12px;border-top:1px solid #243247;padding-top:8px}}
</style></head><body>
<h1>锅炉汽温/汽压预测系统 日报 —— {day}</h1>
<p class="dim">生成时间 {pd.Timestamp.now():%Y-%m-%d %H:%M} · 数据来源: predictions / accuracy_report /
shift_assessment / guard_log / rolling 存档（缺项自动跳过）</p>
<div class="cards">
{card(n_rounds, "预测轮数(分钟)")}
{card(n_alarm, "报警行数", " warn" if n_alarm else "")}
{card(n_note, "区间预警提示", " warn" if n_note else "")}
{card(n_trig_fired, "事件触发重算", " warn" if n_trig_fired else "")}
{card(len(guard), "守卫拦截次数", " warn" if len(guard) else "")}
{card(int(prec_stat["高危分钟数"].sum()) if len(prec_stat) else 0,
      "高危工况分钟数", " warn" if len(prec_stat) and prec_stat["高危分钟数"].sum() else "")}
{card(n_roll, "rolling落档行数")}
{card(last_train or "—", "上次自动重训")}
</div>
<h2>报警内容统计（按目标）</h2>
{_tbl(alarm_stat)}
<h2>报警核实（成警后15min实测对账, 2026-09-18）</h2>
<p class="dim">每条报警行到期后回填核实: (报警时刻, +15min]窗内实测峰值≥该目标报警线=兑现.
R1(实测已越线)天然兑现; P10/P90路径看"报警后是否真越线" —— 报警通道的在线误报
从这张表直读, 不再只有产出统计(alarm_log.csv).</p>
{_tbl(alarm_verify)}
<h2>越线概率提示（二分类分类器, 提示级, 2026-09-18）</h2>
<p class="dim">分类器输出"未来15min内显著越线(峰值≥545.5或持续≥3min)"概率; 过阈值分钟
入提示段(连续2min起段/断开30min并段), 不进报警通道. 到期兑现=提示时刻+15min窗内
rolling实测峰值≥545. 离线门禁(再热验证段): recall0.75/提前量12min/误报4.7次每天.</p>
{_tbl(cls_stat)}
<h2>区间预警提示（未达报警级, 上界逼近报警线）</h2>
{_tbl(note_stat)}
<h2>工况征兆（每班, 观测口径不进考核）</h2>
<p class="dim">提示级状态条(2026-09-15): 门G2(升负荷)+四条件(喷水触顶/低氧/压力亏欠/
摆角+末再A/B热偏差), 门内命中≥2条=高危。当日占空比(高危分钟/有记录分钟)对照回测
预期20~30%, 连续>40%应复查阈值(config precursor段可热修); 与报警统计互不影响。</p>
{_tbl(prec_stat)}
<h2>自评精度（最近24h滚动快照）</h2>
{_tbl(acc)}
<h2>分层精度（模式分桶: 自动/手动/切换后30min · 触发: 事件轮vs常规轮）</h2>
<p class="dim">模式按预测时刻喷水AUTO位快照分桶; 事件轮=阀位阶跃&gt;3%或模式切换唤醒的
重算. 事件轮RMSE不劣于常规轮即说明触发重算吸收了阶跃/切换瞬间的分布漂移.
AUTO位无历史时全落"未知"桶(正常, 快层积累后自动有数).</p>
{_tbl(strat, max_rows=80)}
<h2>事件触发记录（阀位阶跃/模式切换, 含被防抖吸收）</h2>
{_tbl(trig, max_rows=40)}
<h2>考核结算（换班 0/8/16 点）</h2>
{_tbl(shift)}
<h2>测点取数巡检（异常测点, 需现场核实点名/权限/压缩设置）</h2>
{_tbl(watch)}
<h2>数据停滞守卫记录</h2>
{_tbl(guard)}
<footer>口径: 报警行数=出现报警文本的(分钟×目标)行; 自评=已到期预测与实测对账的
RMSE/命中率/优于基线%(交付口径, 原始模型RMSE另列对照); 超温命中=预测越过报警线
(主/再热=545℃)的到期样本中实测也越线的比例, 漏报数=实测越线而预测未越线; 分层=同口径按模式与
事件轮分桶(accuracy_stratified.csv); 事件触发=trigger_log.csv当日行(结果列
"触发重算"=实际唤醒了一轮, "被防抖吸收"=冷却/同分钟合并掉的重复事件);
守卫=时间停滞/数值冻结/特征面冻结拦截; 测点巡检=每日一次的rolling落档覆盖率体检;
工况征兆=提示级状态(precursor, 不进报警/考核), 高危分钟与触发次数按去重后的数据分钟统计.
本文件由 report_daily.py 生成, 离线可查.</footer>
</body></html>"""
    out = daily_dir / f"日报_{day}.html"
    # 原子写+生成侧大小校验: 半截HTML会让"存在即完成"判定永久跳过重生成
    write_text_atomic(out, html)
    return out


def main():
    cfg = None
    try:
        import yaml
        cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    except Exception:
        pass
    day = sys.argv[1] if len(sys.argv) > 1 else str(
        (pd.Timestamp.now() - pd.Timedelta(days=1)).date())
    p = generate(day, cfg)
    print(f"日报已生成: {p}")


if __name__ == "__main__":
    main()
