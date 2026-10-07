# -*- coding: utf-8 -*-
"""训练 CLI(P1 A4): python -m dl.train_dl --exp gru_v1 --arch gru --seed 42.

dev 专用 venv 运行(python3.11 + torch cu121, requirements-dl.txt);
现场 requirements.txt 与 predict_live/live_ui/train 一行不改。

超参基线: AdamW lr=1e-3 / wd=1e-4 / batch=512 / AMP / 梯度裁剪1.0 /
早停 valid-pinball patience=8 / epochs≤60。
工件: dl_runs/<exp>/{config.json, norm.npz, best.pt, metrics.json}。
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "dl_runs"


def exp_name(a):
    if a.exp:
        return a.exp
    parts = [a.arch]
    if a.arch in ("gru",):
        parts.append(f"h{a.hidden}")
    parts.append(f"w{a.window}")
    parts.append(f"s{a.seed}")
    if abs(a.lambda_ev - 0.3) > 1e-9:
        parts.append(f"ev{a.lambda_ev:g}")
    return "_".join(parts)


def main():
    ap = argparse.ArgumentParser(description="DL一期训练(GRU/TCN/DLinear赛马)")
    ap.add_argument("--arch", choices=["gru", "tcn", "dlinear"], required=True)
    ap.add_argument("--exp", default="", help="实验名(缺省自动拼: arch_h192_w120_s42)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--window", type=int, default=120, help="窗内历史步数(不含t)")
    ap.add_argument("--hidden", type=int, default=192, help="GRU hidden(扫参用)")
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--lambda-ev", type=float, default=0.3, dest="lambda_ev")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--workers", type=int, default=0)
    a = ap.parse_args()

    import torch
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = a.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = RUNS / exp_name(a)
    out_dir.mkdir(parents=True, exist_ok=True)

    from . import data as D
    from . import models as M
    t0 = time.time()
    data = D.prepare(D.load_config(), window=a.window)
    print(f"[data] 装配 {time.time()-t0:.0f}s train={len(data['train'])} "
          f"valid={len(data['valid'])} test={len(data['test']) if data['test'] else 0}")
    tr, va = data["train"], data["valid"]

    model = M.build_model(a.arch, n_in=data["cols"], seq=a.window + 1,
                          hidden=a.hidden, dropout=a.dropout).to(device)
    n_par = sum(p.numel() for p in model.parameters())
    cfg_out = dict(arch=a.arch, seed=a.seed, window=a.window, hidden=a.hidden,
                   dropout=a.dropout, lambda_ev=a.lambda_ev, lr=a.lr, wd=a.wd,
                   batch=a.batch, epochs=a.epochs, patience=a.patience,
                   horizons=list(D.HORIZONS), quantiles=list(D.QUANTILES),
                   target_tags=D.TARGET_TAGS, event_tags=D.EVENT_TAGS,
                   cols=data["cols"], n_params=n_par, device=device)
    (out_dir / "config.json").write_text(
        json.dumps(cfg_out, ensure_ascii=False, indent=1), encoding="utf-8")
    np.savez(out_dir / "norm.npz", mu=data["train"].norm[0],
             sigma=data["train"].norm[1], tags=np.array(data["tags"]))
    print(f"[model] {a.arch} 参数量={n_par/1e6:.2f}M device={device}")

    pos_w = torch.tensor([data["pos_weight"][k] for k in D.TARGET_KEYS],
                         device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    use_amp = device.startswith("cuda")
    scaler = torch.amp.GradScaler(enabled=use_amp)

    def run_epoch(split, shuffle, train_mode):
        model.train(train_mode)
        tot, nb = 0.0, 0
        parts = {"pinball": 0.0, "mse": 0.0, "bce": 0.0}
        for x, y, mask, ynow, ev in split.batches(a.batch, shuffle=shuffle,
                                                  seed=a.seed):
            xt = torch.from_numpy(x).to(device, non_blocking=True)
            yt = torch.from_numpy(np.where(mask, y, 0.0)).to(device)
            mt = torch.from_numpy(mask).to(device)
            et = torch.from_numpy(ev).to(device)
            with torch.autocast(device_type=device.split(":")[0], enabled=use_amp):
                pred = model(xt)
                loss, det = M.loss_fn(pred, yt, mt, et, pos_w, a.lambda_ev)
            if train_mode:
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            tot += float(loss.detach())
            nb += 1
            for k in parts:
                parts[k] += det[k]
        return tot / max(nb, 1), {k: v / max(nb, 1) for k, v in parts.items()}

    best, best_ep, hist, t0 = float("inf"), -1, [], time.time()
    for ep in range(1, a.epochs + 1):
        trl, trd = run_epoch(tr, True, True)
        with torch.no_grad():
            val, vad = run_epoch(va, False, False)
        hist.append(dict(epoch=ep, train=round(trl, 4), valid=round(val, 4),
                         **{f"va_{k}": round(v, 4) for k, v in vad.items()}))
        mark = ""
        if val < best - 1e-4:
            best, best_ep = val, ep
            torch.save({"state_dict": model.state_dict(),
                        "config": cfg_out, "epoch": ep, "valid": val},
                       out_dir / "best.pt")
            mark = " *"
        print(f"[{ep:3d}] train={trl:.4f} valid_pinball={val:.4f}"
              f" (pin{vad['pinball']:.4f} mse{vad['mse']:.4f}"
              f" bce{vad['bce']:.4f}){mark}")
        if ep - best_ep >= a.patience:
            print(f"[early] patience={a.patience} 到期, 停在 epoch {ep}")
            break
    metrics = dict(best_valid_pinball=best, best_epoch=best_ep,
                   epochs_ran=len(hist), seconds=round(time.time() - t0),
                   n_params=n_par, pos_weight=data["pos_weight"],
                   n_train=len(tr), n_valid=len(va), hist=hist)
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[done] {exp_name(a)}: best valid_pinball={best:.4f} @epoch{best_ep}, "
          f"{metrics['seconds']}s -> {out_dir}")


if __name__ == "__main__":
    main()
