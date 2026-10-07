# -*- coding: utf-8 -*-
"""同协议评测 + P2 门禁判定(P1 A5): python -m dl.eval_dl [--runs r1 r2 ..]

铁律: 与 train.py 同一测试周 + 同 persistence 基线 + 同负荷分段 + 同事件
episode 口径(confirm=2/hyst=30, over_cls 部署口径), 对照:
  - 点精度/分层: LGBM 交付值(reports/train_metrics.csv 的 ft_*, blend后口径)
  - 区间: LGBM 分位模型(models/*_p10/p90.txt, 同款 persistence 混合口径)
  - 事件: cls 部署模型(models/over_cls_*.txt + over_cls.json 部署阈值)
产出: dl_runs/eval_table.csv(逐run + family聚合 mean±std) +
dl_runs/eval_report.md(四条门禁判定, go/止损分支/no-go 三选一落盘)。

安全口径: 工件只含张量/原生数值(weights_only=True 加载), 不 pickle 任意对象;
norm.npz 只存纯数组(npz 本身不是任意代码执行通道)。
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "dl_runs"


# ------------------------------------------------------------------ 工具
def family(exp: str) -> str:
    """实验名 -> 家族(剥 _s<seed> 后缀): gru_h192_w120_s42 -> gru_h192_w120."""
    parts = exp.split("_")
    if parts and parts[-1].startswith("s") and parts[-1][1:].isdigit():
        parts = parts[:-1]
    return "_".join(parts)


def rmse_mae(y, p):
    ok = np.isfinite(y) & np.isfinite(p)
    if ok.sum() == 0:
        return dict(n=0, rmse=float("nan"), mae=float("nan"))
    e = p[ok] - y[ok]
    return dict(n=int(ok.sum()), rmse=float(np.sqrt(np.mean(e ** 2))),
                mae=float(np.mean(np.abs(e))))


def event_eval(y_series, prob, thr, confirm=2, hyst=30):
    """事件层指标(recall/提前量中位/误报每天): over_cls 部署口径的episode评估."""
    import over_cls as oc
    evs = oc.find_sig_events(y_series)
    a = (np.asarray(prob, dtype=float) >= thr)
    eps = oc._episodes_from_active(a, confirm, hyst)
    tmin = (pd.DatetimeIndex(y_series.index).astype("datetime64[s]").asi8
            // 60).astype(np.int64)
    days = max(len(y_series) / 1440.0, 1e-9)
    if not evs:
        return dict(n_events=0, recall=float("nan"), lead_med=float("nan"),
                    false_day=float("nan"), n_fire=len(eps))
    s_min = np.array([int(e["start"].timestamp() // 60) for e in evs],
                     dtype=np.int64)
    e_min = np.array([int(e["end"].timestamp() // 60) for e in evs],
                     dtype=np.int64)
    if len(eps):
        F = np.array([tmin[f] for f, _ in eps], dtype=np.int64)
        En = np.array([tmin[e] for _, e in eps], dtype=np.int64)
        cover = (F[None, :] <= s_min[:, None]) & (s_min[:, None] <= En[None, :] + 15)
        hits = int(cover.any(axis=1).sum())
        lead_mat = np.where(cover, s_min[:, None] - F[None, :],
                            np.iinfo(np.int64).min)
        leads = lead_mat.max(axis=1)
        leads = leads[leads > np.iinfo(np.int64).min]
        during = ((s_min[:, None] <= F[None, :])
                  & (F[None, :] <= e_min[:, None])).any(axis=0)
        followed = cover.any(axis=0)
        n_false = int((~followed & ~during).sum())
    else:
        hits, leads, n_false = 0, np.array([]), 0
    return dict(n_events=len(evs), recall=hits / len(evs),
                lead_med=float(np.median(leads)) if len(leads) else float("nan"),
                false_day=n_false / days, n_fire=len(eps))


def calibrate_event_thr(y_series, prob, budget=4.0):
    """DL事件头阈值: 在valid上用 over_cls.calibrate_threshold 同规则标定."""
    import over_cls as oc
    p = pd.Series(np.asarray(prob, dtype=float), index=y_series.index)
    r = oc.calibrate_threshold(y_series, p, budget=budget, confirm=2, hyst=30)
    if r and r[0] is not None:
        return float(r[0]), f"calibrate_threshold标定({r[1]})"
    # 无可行解回退: 固定档里选误报达标且recall最高的
    best = None
    for thr in (0.3, 0.5, 0.7):
        st = event_eval(y_series, p.to_numpy(), thr)
        if math.isnan(st["recall"]):
            continue
        if st["false_day"] <= 5.0 and (best is None or st["recall"] > best[1]):
            best = (thr, st["recall"])
    if best:
        return float(best[0]), f"固定档回退(recall={best[1]:.2f})"
    return 0.5, "默认0.5(标定与回退均无可行解)"


# ------------------------------------------------------------------ LGBM 对照
def lgbm_baselines(cfg, data, want_interval=True):
    """LGBM 交付口径对照: 点精度取 reports/train_metrics.csv(ft_*), 区间/事件
    现算(与train.py同款 blend 混合)。返回 dict 或降级部分缺席。"""
    out = {"point": {}, "interval": {}, "event": {}, "load_bins": []}
    tm = ROOT / "reports" / "train_metrics.csv"
    if tm.exists():
        df = pd.read_csv(tm, encoding="utf-8-sig")
        for _, r in df.iterrows():
            if str(r["target"]).endswith("_temp") and "ft_rmse" in r \
                    and not pd.isna(r.get("ft_rmse")):
                out["point"][(r["target"], int(r["horizon"]))] = dict(
                    rmse=float(r["ft_rmse"]), mae=float(r["ft_mae"]),
                    rmse_persist=float(r["ft_rmse_persistence"]),
                    n=int(r["ft_n"]))
    if not want_interval:
        return out
    try:
        from model_io import load_booster
        from features import build_xy
        mdir = ROOT / cfg["paths"]["models_dir"]
        meta = json.loads((mdir / "meta.json").read_text(encoding="utf-8"))
        taglist = pd.read_csv(ROOT / cfg["paths"]["taglist"])
        _, test_df = data["_frames"]
        w = meta.get("blend_weights", {})
        rows = []
        for key, ttag in (("main_steam_temp", "01:23TE07"),
                          ("reheat_steam_temp", "01:23TE11")):
            tag = meta["targets"].get(key, ttag)
            Xt, Yt = build_xy(test_df, tag, taglist, cfg, list(meta["horizons"]))
            for h in meta["horizons"]:
                name = f"{key}_h{h}"
                f10 = mdir / f"{name}_p10.txt"
                f90 = mdir / f"{name}_p90.txt"
                if not (f10.exists() and f90.exists()):
                    continue
                ok = np.isfinite(Yt[h])
                yn = Xt[ok]["__y_now"].values
                ww = float(w.get(name, 1.0))
                q10 = ww * load_booster(f10).predict(Xt[ok]) + (1 - ww) * yn
                q90 = ww * load_booster(f90).predict(Xt[ok]) + (1 - ww) * yn
                pm = ww * load_booster(mdir / f"{name}.txt").predict(Xt[ok]) \
                    + (1 - ww) * yn
                yv = Yt[h][ok].values
                rows.append(dict(
                    target=key, horizon=int(h),
                    picp=float(np.mean((q10 <= yv) & (yv <= q90))),
                    width=float(np.mean(q90 - q10)),
                    rmse=float(np.sqrt(np.mean((pm - yv) ** 2)))))
        out["interval"] = {(r["target"], r["horizon"]): r for r in rows}
    except Exception as e:
        print(f"[eval][warn] LGBM区间对照现算失败(降级只用train_metrics): {e}")
    try:
        import over_cls as oc
        from units import unit_prefix
        from model_io import load_booster
        _, test_df = data["_frames"]
        short = test_df.rename(columns={
            v: k for k, v in oc.short_tags(unit_prefix(cfg)).items()})
        jf = ROOT / cfg["paths"]["models_dir"] / "over_cls.json"
        thr = json.loads(jf.read_text(encoding="utf-8")) if jf.exists() else {}
        for key in ("main", "reheat"):
            f = ROOT / cfg["paths"]["models_dir"] / f"over_cls_{key}.txt"
            if not f.exists():
                continue
            b = load_booster(f)
            X = oc.build_cls_features(short, key)
            xa = X.reindex(columns=b.feature_name())
            p = pd.Series(b.predict(xa), index=X.index)
            t = float((thr.get(key) or {}).get("threshold", 0.65))
            col = oc.TARGET_COLS[key]
            yv = short[col]
            st = event_eval(yv.dropna(), p.reindex(yv.dropna().index).fillna(0.0), t)
            st["threshold"] = t
            out["event"][key] = st
    except Exception as e:
        print(f"[eval][warn] cls事件对照现算失败: {e}")
    return out


# ------------------------------------------------------------------ 单run评测
def eval_run(run_dir: Path, data, baselines):
    import torch
    from . import models as M
    from . import data as D
    cfg_run = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    # 工件只含张量/原生数值, weights_only=True 拒绝任意pickle(安全口径)
    ckpt = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
    model = M.build_model(cfg_run["arch"], n_in=cfg_run["cols"],
                          seq=cfg_run["window"] + 1, hidden=cfg_run["hidden"],
                          dropout=cfg_run["dropout"])
    model.load_state_dict(ckpt["state_dict"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    # 评测用该run自己保存的归一化(数据后续变更也不失真); npz=纯数组
    nz = np.load(run_dir / "norm.npz")
    for name in ("train", "valid", "test"):
        if data.get(name):
            data[name].set_norm(nz["mu"].astype(np.float32),
                                nz["sigma"].astype(np.float32))
    test = data["test"]
    q, evp, y, mask, ynow, times = M.predict_split(model, test, device=device,
                                                   amp=device.startswith("cuda"))
    rows, ev_rows = [], []
    load_col = data["tags"].index("01:GENMW") if "01:GENMW" in data["tags"] else None
    load_raw = test.raw[test.starts, load_col] if load_col is not None else None
    from train import LOAD_BINS
    for ti, tkey in enumerate(D.TARGET_KEYS):
        key = "main_steam_temp" if tkey == "main" else "reheat_steam_temp"
        # 事件头阈值: 在 valid 段标定(与cls部署同规则), 再到 test 段评估
        valid = data["valid"]
        _, v_ev, _, _, _, v_times = M.predict_split(model, valid, device=device,
                                                    amp=device.startswith("cuda"))
        v_col = valid.raw[:, data["tags"].index(D.EVENT_TAGS[tkey])] \
            if D.EVENT_TAGS[tkey] in data["tags"] \
            else np.full(len(valid.index), np.nan)
        thr, how = calibrate_event_thr(
            pd.Series(v_col, index=valid.index).reindex(v_times).dropna(),
            pd.Series(v_ev[:, ti], index=v_times))
        ev_col = test.raw[:, data["tags"].index(D.EVENT_TAGS[tkey])] \
            if D.EVENT_TAGS[tkey] in data["tags"] \
            else np.full(len(test.index), np.nan)
        st = event_eval(pd.Series(ev_col, index=test.index).reindex(times).dropna(),
                        pd.Series(evp[:, ti], index=times).reindex(
                            pd.Series(ev_col, index=test.index)
                            .reindex(times).dropna().index).to_numpy(), thr)
        st.update(exp=run_dir.name, fam=family(run_dir.name), target=tkey,
                  threshold=thr, thr_how=how)
        ev_rows.append(st)
        for hi, h in enumerate(D.HORIZONS):
            yv = y[:, ti, hi]
            m = mask[:, ti, hi]
            row = dict(exp=run_dir.name, fam=family(run_dir.name),
                       arch=cfg_run["arch"], seed=cfg_run["seed"],
                       target=key, horizon=h,
                       **rmse_mae(np.where(m, yv, np.nan),
                                  np.where(m, q[:, ti, hi, 1], np.nan)),
                       rmse_persist=rmse_mae(np.where(m, yv, np.nan),
                                             np.where(m, ynow[:, ti], np.nan))["rmse"],
                       picp=float(np.mean((q[m, ti, hi, 0] <= yv[m])
                                          & (yv[m] <= q[m, ti, hi, 2]))) if m.sum() else float("nan"),
                       width=float(np.mean(q[m, ti, hi, 2] - q[m, ti, hi, 0])) if m.sum() else float("nan"))
            rows.append(row)
            if load_raw is not None:      # 负荷分层(复用 train.LOAD_BINS)
                for lo, hi_ in LOAD_BINS:
                    sel = m & np.isfinite(load_raw) & (load_raw >= lo) & (load_raw < hi_)
                    if sel.sum() >= 50:
                        rows[-1][f"seg_{lo:g}~{hi_:g}MW_rmse"] = rmse_mae(
                            yv[sel], q[sel, ti, hi, 1])["rmse"]
    return rows, ev_rows


# ------------------------------------------------------------------ 汇总/门禁/报告
def gate_verdict(tbl_fam, ev_fam, baselines, dlinear_fam=None):
    """四条门禁(A5): 返回(判定, 详情dict). 判定∈{go, partial_event, no_go}."""
    det = {}
    c1 = True
    det["c1"] = []
    for (key, h), lb in baselines["point"].items():
        dl = tbl_fam.get((key, h))
        lim = lb["rmse"] * 1.05
        ok = dl is not None and dl["rmse_mean"] <= lim
        c1 &= ok
        det["c1"].append(dict(target=key, horizon=h, lgbm=lb["rmse"],
                              dl=float(dl["rmse_mean"]) if dl is not None else None,
                              limit=lim, ok=bool(ok)))
    c2, c3 = True, True
    det["c2"], det["c3"] = [], []
    for key, dl_ev in ev_fam.items():
        cls = baselines["event"].get(key)
        recall = dl_ev.get("recall_mean", float("nan"))
        fd = dl_ev.get("false_day_mean", float("nan"))
        ok2 = cls is None or (not math.isnan(recall)
                              and recall >= cls["recall"] - 1e-9)
        ok3 = (not math.isnan(fd)) and fd <= 5.0
        c2 &= ok2
        c3 &= ok3
        det["c2"].append(dict(target=key, cls=(cls or {}).get("recall"),
                              dl=float(recall) if not math.isnan(recall) else None,
                              ok=bool(ok2)))
        det["c3"].append(dict(target=key, dl=float(fd) if not math.isnan(fd) else None,
                              ok=bool(ok3)))
    c4 = True
    if dlinear_fam:
        dl_mean = float(np.nanmean([v["rmse_mean"] for v in tbl_fam.values()]))
        lin_mean = float(np.nanmean([v["rmse_mean"] for v in dlinear_fam.values()]))
        better = sum(1 for k, v in tbl_fam.items()
                     if k in dlinear_fam and v["rmse_mean"] < dlinear_fam[k]["rmse_mean"])
        c4 = dl_mean < lin_mean and better >= 6
        det["c4"] = dict(dl_mean=dl_mean, dlinear_mean=lin_mean,
                         better_combos=better, total=len(tbl_fam), ok=bool(c4))
    else:
        c4 = False
        det["c4"] = dict(ok=False, note="无DLinear对照")
    if c1 and c2 and c3 and c4:
        verdict = "go"
    elif (not c1) and c2 and c3 and c4:
        verdict = "partial_event"   # 止损分支: 事件头单独立项, 回归留LGBM
    else:
        verdict = "no_go"
    return verdict, det


def main():
    ap = argparse.ArgumentParser(description="DL一期同协议评测+门禁")
    ap.add_argument("--runs", nargs="*", default=None,
                    help="run名列表(缺省=dl_runs下全部含best.pt的run)")
    a = ap.parse_args()
    names = a.runs
    if not names and RUNS.exists():
        names = sorted(p.name for p in RUNS.iterdir()
                       if (p / "best.pt").exists())
    if not names:
        raise SystemExit("dl_runs 下没有可评测的 run")

    from . import data as D
    cfg = D.load_config()
    data = D.prepare(cfg)
    data["_frames"] = D.load_frames(cfg)      # LGBM/cls对照用原宽表
    baselines = lgbm_baselines(cfg, data)

    all_rows, all_ev = [], []
    for name in names:
        rd = RUNS / name
        if not (rd / "best.pt").exists():
            print(f"[eval][skip] {name}: 无best.pt")
            continue
        rows, evs = eval_run(rd, data, baselines)
        all_rows.extend(rows)
        all_ev.extend(evs)
        print(f"[eval] {name}: {len(rows)}指标行, 事件 "
              + "; ".join(f"{e['target']} recall={e['recall']:.2f}"
                          f" fd={e['false_day']:.1f}/天" for e in evs))
    if not all_rows:
        raise SystemExit("没有产生任何评测行")

    tbl = pd.DataFrame(all_rows)
    tbl.to_csv(RUNS / "eval_table.csv", index=False, encoding="utf-8-sig")
    ev = pd.DataFrame(all_ev)

    agg = tbl.groupby(["fam", "target", "horizon"]).agg(
        rmse_mean=("rmse", "mean"), rmse_std=("rmse", "std"),
        picp_mean=("picp", "mean"), width_mean=("width", "mean"),
        seeds=("seed", "nunique")).reset_index()
    agg_ev = ev.groupby(["fam", "target"]).agg(
        recall_mean=("recall", "mean"), false_day_mean=("false_day", "mean"),
        lead_med_mean=("lead_med", "mean")).reset_index()

    fams = tbl[tbl["arch"].isin(["gru", "tcn"])]["fam"].unique()
    best_fam = None
    if len(fams):
        rank = tbl[tbl["fam"].isin(fams)].groupby("fam")["rmse"].mean()
        best_fam = str(rank.idxmin())
    lin_fams = tbl[tbl["arch"] == "dlinear"]["fam"].unique()
    lin_fam = str(lin_fams[0]) if len(lin_fams) else None

    tbl_fam = {(r["target"], int(r["horizon"])): r
               for _, r in agg[agg["fam"] == best_fam].iterrows()} if best_fam else {}
    ev_fam = {r["target"]: r for _, r in
              agg_ev[agg_ev["fam"] == best_fam].iterrows()} if best_fam else {}
    lin_tbl = {(r["target"], int(r["horizon"])): r
               for _, r in agg[agg["fam"] == lin_fam].iterrows()} if lin_fam else {}
    verdict, det = gate_verdict(tbl_fam, ev_fam, baselines, lin_tbl or None)

    write_report(RUNS / "eval_report.md", verdict, det, agg, agg_ev, ev, tbl,
                 baselines, best_fam, lin_fam)
    print(f"[gate] 判定={verdict} (best_fam={best_fam}) -> "
          f"{RUNS / 'eval_report.md'}")
    (RUNS / "gate.json").write_text(
        json.dumps(dict(verdict=verdict, best_fam=best_fam, detail=det),
                   ensure_ascii=False, indent=1, default=str), encoding="utf-8")


def write_report(path, verdict, det, agg, agg_ev, ev, tbl, baselines,
                 best_fam, lin_fam):
    L = []
    A = L.append
    A("# P1 深度学习一期 评测报告与 P2 门禁判定")
    A("")
    A(f"- 生成: {pd.Timestamp.now():%Y-%m-%d %H:%M}")
    A(f"- 判定: **{verdict}**"
      + ("（四条全过, 进P2: ONNX导出+现场adapter+影子运行）" if verdict == "go"
         else "（RMSE未过但事件头突出→事件头单独立项进P2, 回归留LGBM）"
         if verdict == "partial_event" else "（不满足门禁, P1到此为止, 结论落盘）"))
    A(f"- 胜者家族: {best_fam} | DLinear对照: {lin_fam}")
    A("")
    A("## 门禁四条")
    A("")
    A("### C1 温度目标各视野 RMSE ≤ LGBM×1.05")
    A("")
    A("| 目标 | 视野 | LGBM交付 | DL(胜者族均值) | 1.05线 | 过 |")
    A("|---|---|---|---|---|---|")
    for d in det.get("c1", []):
        dl = f"{d['dl']:.3f}" if d.get("dl") is not None else "-"
        A(f"| {d['target']} | h{d['horizon']} | {d['lgbm']:.3f} | "
          f"{dl} | {d['limit']:.3f} | {'✅' if d['ok'] else '❌'} |")
    A("")
    A("### C2 事件 recall ≥ cls0.65 现状")
    A("")
    A("| 目标 | cls部署口径 | DL(胜者族均值) | 过 |")
    A("|---|---|---|---|")
    for d in det.get("c2", []):
        c = f"{d['cls']:.2f}" if d.get("cls") is not None else "无cls对照(降级)"
        dl = f"{d['dl']:.2f}" if d.get("dl") is not None else "NaN"
        A(f"| {d['target']} | {c} | {dl} | {'✅' if d['ok'] else '❌'} |")
    A("")
    A("### C3 误报 ≤5 次/天")
    A("")
    for d in det.get("c3", []):
        dl = f"{d['dl']:.1f}" if d.get("dl") is not None else "NaN"
        A(f"- {d['target']}: DL {dl} 次/天 {'✅' if d['ok'] else '❌'}")
    A("")
    A("### C4 DL 全面优于 DLinear(试金石)")
    A("")
    d = det.get("c4") or {}
    if "dl_mean" in d:
        A(f"- DL均值RMSE {d['dl_mean']:.3f} vs DLinear {d['dlinear_mean']:.3f}, "
          f"逐组合胜 {d['better_combos']}/{d['total']} "
          f"{'✅' if d['ok'] else '❌'}")
    else:
        A(f"- {d.get('note', '未评')}")
    A("")
    A("## 家族聚合指标(mean±std, 种子间)")
    A("")
    A(agg.to_markdown(index=False, floatfmt=".3f"))
    A("")
    A("## 事件层(逐run)")
    A("")
    A(ev.to_markdown(index=False, floatfmt=".3f") if len(ev) else "(无)")
    A("")
    A("## LGBM 区间对照(现算, blend混合口径)")
    A("")
    if baselines["interval"]:
        A("| 目标 | 视野 | PICP | 宽度 | RMSE |")
        A("|---|---|---|---|---|")
        for (k, h), r in sorted(baselines["interval"].items()):
            A(f"| {k} | h{h} | {r['picp']:.1%} | {r['width']:.2f} | {r['rmse']:.3f} |")
    else:
        A("(区间模型缺失/计算失败, 已降级)")
    A("")
    A("## 附注")
    A("- rolling 14 天前向窗: 开发机 history/rolling.csv 不足 14 天, 本报告"
      "以测试周为唯一前向面(现场侧待影子运行补第二评测面)。")
    A("- 事件层口径: over_cls 部署口径 confirm=2/hyst=30, DL 阈值在 valid 段"
      "按 calibrate_threshold(误报≤4/天)标定; cls 用部署阈值。")
    path.write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
