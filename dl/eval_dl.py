# -*- coding: utf-8 -*-
"""同协议评测 + P2 门禁判定(P1 A5): python -m dl.eval_dl [--runs r1 r2 ..]

铁律: 与 train.py 同一测试周 + 同 persistence 基线 + 同负荷分段 + 同事件
episode 口径(confirm=2/hyst=30, over_cls 部署口径), 对照:
  - 点精度/分层: LGBM 交付值(reports/train_metrics.csv 的 ft_*, blend后口径)
  - 区间: LGBM 分位模型(models/*_p10/p90.txt, 同款 persistence 混合口径)
  - 事件: cls 部署模型(models/over_cls_*.txt + over_cls.json 部署阈值)
产出: dl_runs/eval_table.csv(逐run + family聚合 mean±std) +
dl_runs/eval_report.md(四条门禁判定, go/止损分支/no-go 三选一落盘)。

安全口径: 工件只含张量/原生数值(weights_only=True 加载), 不 pickle 任意对象。
对抗审查R1修复(2026-10-07): 按run的window分组装配数据(P1-1)/事件阈值标定
prob-y严格同长对齐(P1-2)/LGBM区间对照补__y_now有限掩码(P2-1)/基线缺失
fail-closed(P2-3)/止损分支不再要求胜DLinear(P2-4)/tags一致性断言(P3-6)/
valid推理提到目标循环外(P3-8)/gate.json NaN清洗(P3-13)/数据只装配一次(P3-14)。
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
                    false_day=float("nan"), n_fire=len(eps), days=days)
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
                false_day=n_false / days, n_fire=len(eps), days=days)


def calibrate_event_thr(y_series, prob, budget=4.0):
    """DL事件头阈值: 在valid上用 over_cls.calibrate_threshold 同规则标定.

    y_series 与 prob 必须严格同长同序(调用方负责对齐) —— 长度不齐时
    pd.Series 构造直接抛错, 不允许静默错位出指标。"""
    import over_cls as oc
    if len(y_series) != len(prob):
        raise ValueError(f"事件标定 prob/y 长度不齐({len(prob)} vs {len(y_series)})")
    p = pd.Series(np.asarray(prob, dtype=float), index=y_series.index)
    r = oc.calibrate_threshold(y_series, p, budget=budget, confirm=2, hyst=30)
    if r and r[0] is not None:
        return float(r[0]), f"calibrate_threshold标定({r[1]})"
    # 无可行解回退: 固定档里选误报达标(budget同4/天)且recall最高的
    best = None
    for thr in (0.3, 0.5, 0.7):
        st = event_eval(y_series, p.to_numpy(), thr)
        if math.isnan(st["recall"]):
            continue
        if st["false_day"] <= budget and (best is None or st["recall"] > best[1]):
            best = (thr, st["recall"])
    if best:
        return float(best[0]), f"固定档回退(recall={best[1]:.2f})"
    return 0.5, "默认0.5(标定与回退均无可行解)"


def _clean_nan(o):
    """递归把 float('nan') 换成 None —— gate.json 必须是严格JSON(P3-13)."""
    if isinstance(o, dict):
        return {k: _clean_nan(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean_nan(v) for v in o]
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


# ------------------------------------------------------------------ LGBM 对照
def lgbm_baselines(cfg, test_df):
    """LGBM 交付口径对照: 点精度取 reports/train_metrics.csv(ft_*), 区间/事件
    现算(与train.py同款 blend 混合)。返回 dict 或降级部分缺席。"""
    out = {"point": {}, "interval": {}, "event": {}}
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
    if len(out["point"]) < 8:
        raise SystemExit(
            f"[eval] LGBM点精度基线不完整(reports/train_metrics.csv 只读到"
            f"{len(out['point'])}/8组合) —— 门禁无从判定, fail-closed拒绝出结论")
    try:
        from model_io import load_booster
        from features import build_xy
        mdir = ROOT / cfg["paths"]["models_dir"]
        meta = json.loads((mdir / "meta.json").read_text(encoding="utf-8"))
        taglist = pd.read_csv(ROOT / cfg["paths"]["taglist"])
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
                # 掩码与 ft_*/DL 同口径: 标签与persistence都有限(P2-1)
                ok = np.isfinite(Yt[h]) & np.isfinite(Xt["__y_now"])
                yn = Xt[ok]["__y_now"].values
                ww = float(w.get(name, 1.0))
                q10 = ww * load_booster(f10).predict(Xt[ok]) + (1 - ww) * yn
                q90 = ww * load_booster(f90).predict(Xt[ok]) + (1 - ww) * yn
                pm = ww * load_booster(mdir / f"{name}.txt").predict(Xt[ok]) \
                    + (1 - ww) * yn
                yv = Yt[h][ok].values
                rows.append(dict(
                    target=key, horizon=int(h), n=int(ok.sum()),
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
        short = test_df.rename(columns={
            v: k for k, v in oc.short_tags(unit_prefix(cfg)).items()})
        jf = ROOT / cfg["paths"]["models_dir"] / "over_cls.json"
        jmeta = json.loads(jf.read_text(encoding="utf-8")) if jf.exists() else {}
        oc_cfg = cfg.get("over_cls") or {}
        for key in ("main", "reheat"):
            f = ROOT / cfg["paths"]["models_dir"] / f"over_cls_{key}.txt"
            if not f.exists():
                continue
            b = load_booster(f)
            X = oc.build_cls_features(short, key)
            xa = X.reindex(columns=b.feature_name())
            p = pd.Series(b.predict(xa), index=X.index)
            # 阈值链与 train.py 部署一致: over_cls.json -> config -> 0.8
            t = float((jmeta.get(key) or {}).get(
                "threshold", (oc_cfg.get("thresholds") or {}).get(key, 0.8)))
            yv = short[oc.TARGET_COLS[key]]
            ok = yv.notna()
            st = event_eval(yv[ok], p.reindex(yv.index)[ok].to_numpy(), t)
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
    # 列序一致性(P3-6): taglist变了列序静默错位比报错更危险
    if not (nz["tags"].astype(str) == np.array(data["tags"])).all():
        raise SystemExit(f"[eval] {run_dir.name}: norm.npz的tags与当前taglist"
                         "不一致(列序错位风险), 拒绝评测")
    for name in ("train", "valid", "test"):
        if data.get(name):
            data[name].set_norm(nz["mu"].astype(np.float32),
                                nz["sigma"].astype(np.float32))
            if "y_mu" in nz:      # 旧工件无标签统计量 -> 保守拒绝混评
                data[name].ymu = nz["y_mu"].astype(np.float32)
                data[name].ysig = nz["y_sig"].astype(np.float32)
    test = data["test"]
    if test is None:
        print(f"[eval][skip] {run_dir.name}: 无测试数据(test_csv缺失)")
        return [], []
    q, evp, y, mask, ynow, times = M.predict_split(model, test, device=device,
                                                   amp=device.startswith("cuda"))
    # valid 推理提到目标循环外(P3-8): 两个目标共用同一次前向
    valid = data["valid"]
    _, v_ev, _, _, _, v_times = M.predict_split(model, valid, device=device,
                                                amp=device.startswith("cuda"))
    rows, ev_rows = [], []
    load_col = data["tags"].index("01:GENMW") if "01:GENMW" in data["tags"] else None
    load_raw = test.raw[test.starts, load_col] if load_col is not None else None
    from train import LOAD_BINS
    for ti, tkey in enumerate(D.TARGET_KEYS):
        key = "main_steam_temp" if tkey == "main" else "reheat_steam_temp"
        # ---- 事件层: valid标定阈值 -> test评估; y/prob严格同长对齐(P1-2) ----
        def _aligned(col_arr, split_idx, split_starts, probs, split_times):
            yv = pd.Series(col_arr, index=split_idx).reindex(split_times)
            ok = yv.notna()
            return yv[ok], pd.Series(probs, index=split_times)[ok]

        v_col = valid.raw[:, data["tags"].index(D.EVENT_TAGS[tkey])] \
            if D.EVENT_TAGS[tkey] in data["tags"] \
            else np.full(len(valid.index), np.nan)
        y_cal, p_cal = _aligned(v_col, valid.index, valid.starts, v_ev[:, ti],
                                v_times)
        thr, how = calibrate_event_thr(y_cal, p_cal.to_numpy())

        ev_col = test.raw[:, data["tags"].index(D.EVENT_TAGS[tkey])] \
            if D.EVENT_TAGS[tkey] in data["tags"] \
            else np.full(len(test.index), np.nan)
        y_ev, p_ev = _aligned(ev_col, test.index, test.starts, evp[:, ti], times)
        st = event_eval(y_ev, p_ev.to_numpy(), thr)
        st.update(exp=run_dir.name, fam=family(run_dir.name), target=tkey,
                  threshold=thr, thr_how=how)
        ev_rows.append(st)
        # ---- 点精度/区间/分层 ----
        for hi, h in enumerate(D.HORIZONS):
            yv_ = y[:, ti, hi]
            m = mask[:, ti, hi]
            row = dict(exp=run_dir.name, fam=family(run_dir.name),
                       arch=cfg_run["arch"], seed=cfg_run["seed"],
                       target=key, horizon=h,
                       **rmse_mae(np.where(m, yv_, np.nan),
                                  np.where(m, q[:, ti, hi, 1], np.nan)),
                       rmse_persist=rmse_mae(np.where(m, yv_, np.nan),
                                             np.where(m, ynow[:, ti], np.nan))["rmse"],
                       picp=float(np.mean((q[m, ti, hi, 0] <= yv_[m])
                                          & (yv_[m] <= q[m, ti, hi, 2]))) if m.sum() else float("nan"),
                       width=float(np.mean(q[m, ti, hi, 2] - q[m, ti, hi, 0])) if m.sum() else float("nan"))
            rows.append(row)
            if load_raw is not None:      # 负荷分层(列名对齐 train.py 口径)
                for lo, hi_ in LOAD_BINS:
                    sel = m & np.isfinite(load_raw) & (load_raw >= lo) & (load_raw < hi_)
                    if sel.sum() >= 50:
                        seg = f"{lo:g}~{hi_:g}MW" if np.isfinite(hi_) else f">{lo:g}MW"
                        rows[-1][f"seg_{seg}_rmse"] = rmse_mae(
                            yv_[sel], q[sel, ti, hi, 1])["rmse"]
    return rows, ev_rows


# ------------------------------------------------------------------ 汇总/门禁/报告
def gate_verdict(tbl_fam, ev_fam, ev_detail, baselines, dlinear_fam=None):
    """四条门禁(A5): 返回(判定, 详情dict). 判定∈{go, partial_event, no_go}.

    止损分支(P2-4, 对齐A5原文): RMSE过不了但事件头突出 → partial_event,
    不要求打赢DLinear(回归弱正是"回归留LGBM"的原因); c4只约束go路径。
    测试周0事件的目标: C2/C3记"不可判"(na=True), 不计入否决也不算通过。"""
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
        one = [d for d in ev_detail if d.get("target") == key]
        no_data = bool(one) and all(d.get("n_events", 0) == 0 for d in one)
        cls = baselines["event"].get(key)
        recall = dl_ev.get("recall_mean", float("nan"))
        fd = dl_ev.get("false_day_mean", float("nan"))
        if no_data:
            ok2 = ok3 = None            # 不可判: 0事件的目标无法评recall
        else:
            # cls对照缺失 = 未验证, fail-closed不算过(P2-3)
            ok2 = (cls is not None and not math.isnan(recall)
                   and recall >= cls["recall"] - 1e-9)
            ok3 = (not math.isnan(fd)) and fd <= 5.0
        if ok2 is False:
            c2 = False
        if ok3 is False:
            c3 = False
        det["c2"].append(dict(target=key, cls=(cls or {}).get("recall"),
                              dl=float(recall) if not math.isnan(recall) else None,
                              na=no_data or cls is None,
                              ok=ok2, note="0事件不可判" if no_data
                              else ("cls对照缺失" if cls is None else "")))
        det["c3"].append(dict(target=key,
                              dl=float(fd) if not math.isnan(fd) else None,
                              na=no_data, ok=ok3))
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
    elif (not c1) and c2 and c3:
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
    # 数据按 run 的 window 分组装配(P1-1): 不同窗长的run各自正确的窗口;
    # 归档宽表只读一次(P3-14, prepare内部复用 _frames)
    groups = {}
    for name in names:
        rd = RUNS / name
        if not (rd / "best.pt").exists():
            print(f"[eval][skip] {name}: 无best.pt")
            continue
        w = int(json.loads((rd / "config.json").read_text(encoding="utf-8"))["window"])
        groups.setdefault(w, []).append(name)
    if not groups:
        raise SystemExit("没有可评测的 run")

    _, test_df = D.load_frames(cfg)
    if test_df is None:
        raise SystemExit("[eval] config test_csv 缺失, 无前向评测面, 拒绝出结论")
    baselines = lgbm_baselines(cfg, test_df)

    all_rows, all_ev = [], []
    for window, ws in sorted(groups.items()):
        data = D.prepare(cfg, window=window)
        for name in ws:
            rows, evs = eval_run(RUNS / name, data, baselines)
            all_rows.extend(rows)
            all_ev.extend(evs)
            print(f"[eval] {name}(w{window}): {len(rows)}指标行, 事件 "
                  + "; ".join(f"{e['target']} recall={e['recall']:.2f}"
                              f" fd={e['false_day']:.1f}/天"
                              + (f" (n_ev={e['n_events']})" if e["n_events"] else "")
                              for e in evs))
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
        lead_med_mean=("lead_med", "mean"), n_events=("n_events", "max")).reset_index()

    fams = tbl[tbl["arch"].isin(["gru", "tcn"])]["fam"].unique()
    best_fam = None
    if len(fams):
        # 胜者族过滤(R2 P3-2): 单种子家族(扫参/消融变体)不进主位 —— 门禁判定
        # 不落在一次抽样的数字上; 全部为单种子时回退取全部(不至于无胜者)
        fam_seeds = tbl[tbl["fam"].isin(fams)].groupby("fam")["seed"].nunique()
        multi = fam_seeds[fam_seeds >= 2].index.tolist()
        cand = multi if multi else fams.tolist()
        rank = tbl[tbl["fam"].isin(cand)].groupby("fam")["rmse"].mean()
        best_fam = str(rank.idxmin())
    lin_fams = tbl[tbl["arch"] == "dlinear"]["fam"].unique()
    lin_fam = str(lin_fams[0]) if len(lin_fams) else None

    tbl_fam = {(r["target"], int(r["horizon"])): r
               for _, r in agg[agg["fam"] == best_fam].iterrows()} if best_fam else {}
    ev_fam = {r["target"]: r for _, r in
              agg_ev[agg_ev["fam"] == best_fam].iterrows()} if best_fam else {}
    lin_tbl = {(r["target"], int(r["horizon"])): r
               for _, r in agg[agg["fam"] == lin_fam].iterrows()} if lin_fam else {}
    verdict, det = gate_verdict(tbl_fam, ev_fam, all_ev, baselines, lin_tbl or None)

    write_report(RUNS / "eval_report.md", verdict, det, agg, agg_ev, ev, tbl,
                 baselines, best_fam, lin_fam)
    print(f"[gate] 判定={verdict} (best_fam={best_fam}) -> "
          f"{RUNS / 'eval_report.md'}")
    (RUNS / "gate.json").write_text(
        json.dumps(_clean_nan(dict(verdict=verdict, best_fam=best_fam,
                                   detail=det)),
                   ensure_ascii=False, indent=1, allow_nan=False),
        encoding="utf-8")


def _md(df, floatfmt=".3f"):
    """to_markdown 依赖 tabulate; 缺失时回退 to_string(P2-7 双保险)."""
    try:
        return df.to_markdown(index=False, floatfmt=floatfmt)
    except Exception:
        return "```\n" + df.to_string(index=False) + "\n```"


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
    A("### C2 事件 recall ≥ cls 部署现状")
    A("")
    A("| 目标 | cls部署口径 | DL(胜者族均值) | 过 |")
    A("|---|---|---|---|")
    for d in det.get("c2", []):
        c = f"{d['cls']:.2f}" if d.get("cls") is not None else "无cls对照"
        dl = f"{d['dl']:.2f}" if d.get("dl") is not None else "NaN"
        mark = "➖" if d.get("na") else ("✅" if d["ok"] else "❌")
        note = f" ({d['note']})" if d.get("note") else ""
        A(f"| {d['target']} | {c} | {dl}{note} | {mark} |")
    A("")
    A("### C3 误报 ≤5 次/天")
    A("")
    for d in det.get("c3", []):
        dl = f"{d['dl']:.1f}" if d.get("dl") is not None else "NaN"
        mark = "➖ 不可判" if d.get("na") else ("✅" if d["ok"] else "❌")
        A(f"- {d['target']}: DL {dl} 次/天 {mark}")
    A("")
    A("### C4 DL 全面优于 DLinear(试金石)")
    A("")
    d = det.get("c4") or {}
    if "dl_mean" in d:
        A(f"- DL均值RMSE {d['dl_mean']:.3f} vs DLinear {d['dlinear_mean']:.3f}, "
          f"逐组合胜 {d['better_combos']}/{d['total']}(门槛≥6) "
          f"{'✅' if d['ok'] else '❌'}")
    else:
        A(f"- {d.get('note', '未评')}")
    A("")
    A("## 家族聚合指标(mean±std, 种子间)")
    A("")
    A(_md(agg))
    A("")
    A("## 事件层(逐run)")
    A("")
    A(_md(ev) if len(ev) else "(无)")
    A("")
    A("## LGBM 区间对照(现算, blend混合口径)")
    A("")
    if baselines["interval"]:
        A("| 目标 | 视野 | n | PICP | 宽度 | RMSE |")
        A("|---|---|---|---|---|---|")
        for (k, h), r in sorted(baselines["interval"].items()):
            A(f"| {k} | h{h} | {r['n']} | {r['picp']:.1%} | {r['width']:.2f} | {r['rmse']:.3f} |")
    else:
        A("(区间模型缺失/计算失败, 已降级)")
    A("")
    A("## 附注(口径细节, 对抗审查R1后修订)")
    A("- rolling 14 天前向窗: 开发机 history/rolling.csv 不足 14 天, 本报告"
      "以测试周为唯一前向面(现场侧待影子运行补第二评测面)。")
    A("- 事件层口径: over_cls 部署口径 confirm=2/hyst=30, DL 阈值在 valid 段"
      "按 calibrate_threshold(误报≤4/天)标定; cls 用部署阈值。")
    A("- DL 事件评估在窗末时刻集合上进行(测试周前120min预热+末15min标签"
      "保留被剔除, ~1.3%样本), cls 在整周逐分钟 —— 方向对 DL 不利(保守)。")
    A("- DLinear 实现为全窗口147通道 flatten 线性(强于规格文字的单变量线性), "
      "对 C4 是更严格的试金石。")
    A("- C4 容差: 逐组合胜≥6/8 且均值更低(抗单组合噪声), 与均值判据双保险。")
    path.write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
