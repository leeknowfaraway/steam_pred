# -*- coding: utf-8 -*-
"""GRU/TCN/DLinear 三架构 + 分位数/事件多头(P1 A3).

统一接口: forward(x[B, W+1, C]) -> {"q": [B, 2目标, H视野, 3分位],
                                    "ev": [B, 2目标](logits)}
  - 分位数单调性由输出排序层保证: sort(p10,p50,p90) 恒有序;
  - 头直接预测原始工程量纲(℃), 归一化只作用于输入;
  - DLinear 为下界对照试金石: 窗口 flatten -> 每目标独立线性(无非线性)。
"""
import torch
import torch.nn as nn

from .data import HORIZONS, QUANTILES, TARGET_KEYS

N_T = len(TARGET_KEYS)     # 2 目标
N_H = len(HORIZONS)        # 4 视野
N_Q = len(QUANTILES)       # 3 分位


def _heads_from(trunk_dim: int):
    """共享头: 每目标×每视野 Linear(trunk→3分位) + 每目标事件 Linear(trunk→1)."""
    q = nn.Linear(trunk_dim, N_T * N_H * N_Q)
    e = nn.Linear(trunk_dim, N_T)
    return q, e


def _pack(q_out, ev_out):
    q = q_out.view(-1, N_T, N_H, N_Q)
    q = torch.sort(q, dim=-1).values          # p10 ≤ p50 ≤ p90 恒成立
    return {"q": q, "ev": ev_out.view(-1, N_T)}


class GRUNet(nn.Module):
    """GRU(hidden, 2层, dropout) → 末态 → trunk MLP(GELU) → 共享头. ~0.6M."""

    def __init__(self, n_in, hidden=192, layers=2, dropout=0.2, trunk=256):
        super().__init__()
        self.gru = nn.GRU(n_in, hidden, num_layers=layers, batch_first=True,
                          dropout=dropout if layers > 1 else 0.0)
        self.trunk = nn.Sequential(nn.Linear(hidden, trunk), nn.GELU(),
                                   nn.Dropout(dropout))
        self.q, self.ev = _heads_from(trunk)

    def forward(self, x):
        out, _ = self.gru(x)
        h = self.trunk(out[:, -1])
        return _pack(self.q(h), self.ev(h))


class TCNNet(nn.Module):
    """因果空洞卷积栈(channels 64/96/128/192/192/192/192, k=3, dilation 1..64,
    感受野255≥窗长121 —— 计划表里4层通道数给不出1..64空洞, 按感受野≥121补齐),
    残差+dropout, 取 t 时刻通道向量 → 同款 trunk/头. ~0.9M."""

    def __init__(self, n_in, seq=121, channels=(64, 96, 128, 192, 192, 192, 192),
                 kernel=3, dropout=0.2, trunk=256):
        super().__init__()
        blocks = []
        c_prev = n_in
        for i, c in enumerate(channels):
            blocks.append(self._block(c_prev, c, kernel, 2 ** i, dropout))
            c_prev = c
        self.blocks = nn.Sequential(*blocks)
        self.receptive = 1 + sum((kernel - 1) * 2 ** i
                                 for i in range(len(channels)))
        if self.receptive < seq:
            # 守卫在构造器里(对抗审查R1 P2-6): 不经build_model直接构造也要拦
            raise ValueError(f"TCN感受野{self.receptive} < 窗长{seq}, 需加层")
        self.trunk = nn.Sequential(nn.Linear(c_prev, trunk), nn.GELU(),
                                   nn.Dropout(dropout))
        self.q, self.ev = _heads_from(trunk)

    @staticmethod
    def _block(cin, cout, k, d, dropout):
        pad = (k - 1) * d                       # 两侧各补, 输出右端截断=因果
        conv = nn.Sequential(
            nn.Conv1d(cin, cout, k, dilation=d, padding=pad),
            nn.ReLU(), nn.Dropout(dropout),
            nn.Conv1d(cout, cout, k, dilation=d, padding=pad),
            nn.ReLU(), nn.Dropout(dropout))
        skip = nn.Identity() if cin == cout else nn.Conv1d(cin, cout, 1)
        return Residual(conv, skip)

    def forward(self, x):
        h = x.transpose(1, 2)                   # (B, C, T)
        h = self.blocks(h)
        h = self.trunk(h[:, :, -1])
        return _pack(self.q(h), self.ev(h))


class Residual(nn.Module):
    """因果残差块: body 输出比输入长(对称padding), 右端截回输入长度."""

    def __init__(self, body, skip):
        super().__init__()
        self.body, self.skip = body, skip

    def forward(self, x):
        y = self.body(x)
        return self.skip(x) + y[..., : x.shape[-1]]


class DLinearNet(nn.Module):
    """下界对照: 每目标独立 Linear(窗口flatten → H×3分位 + 1事件logit). ~0.2M.

    无非线性、无显式跨变量设计 —— "深度模型打不过线性就没有下文"的试金石。
    """

    def __init__(self, n_in, seq):
        super().__init__()
        self.seq = int(seq)
        d_in = self.seq * n_in
        self.q = nn.ModuleList(nn.Linear(d_in, N_H * N_Q) for _ in range(N_T))
        self.ev = nn.ModuleList(nn.Linear(d_in, 1) for _ in range(N_T))

    def forward(self, x):
        f = x.reshape(x.shape[0], -1)
        qs = torch.stack([lin(f).view(-1, N_H, N_Q) for lin in self.q], dim=1)
        qs = torch.sort(qs, dim=-1).values
        ev = torch.stack([lin(f).squeeze(-1) for lin in self.ev], dim=1)
        return {"q": qs, "ev": ev}


def build_model(arch, n_in, seq, **kw):
    if arch == "gru":
        return GRUNet(n_in, hidden=int(kw.get("hidden", 192)),
                      layers=int(kw.get("layers", 2)),
                      dropout=float(kw.get("dropout", 0.2)))
    if arch == "tcn":
        return TCNNet(n_in, seq=seq, dropout=float(kw.get("dropout", 0.2)))
    if arch == "dlinear":
        return DLinearNet(n_in, seq)
    raise ValueError(f"未知架构: {arch}")


def loss_fn(pred, y, ymask, ev, pos_weight, lambda_ev=0.3):
    """Σ 目标Σ视野Σ分位 pinball + 0.5·MSE(p50) + λ·BCE(事件, pos_weight).

    y/ymask (B,2,H) float32(非有限处 y 须先置0并靠 mask 屏蔽); ev (B,2);
    pos_weight: 每目标 pos_weight(torch.Tensor[2])。
    返回 (总损失, 分量表 dict)。
    """
    q = pred["q"]                                 # (B,2,H,3)
    qs = torch.as_tensor(QUANTILES, device=q.device,
                         dtype=torch.float32).view(1, 1, 1, N_Q)
    err = (y.unsqueeze(-1) - q)                   # (B,2,H,3)
    pin = torch.maximum(qs * err, (qs - 1.0) * err)
    m = ymask.unsqueeze(-1)
    denom = m.sum().clamp(min=1.0)
    pinball = (pin * m).sum() / denom             # 平均每"有效头×分位" pinball
    mid = QUANTILES.index(0.5)
    mse = (((q[..., mid] - y) ** 2) * ymask).sum() / denom
    pw = torch.as_tensor(pos_weight, device=q.device,
                         dtype=q.dtype).view(1, N_T)
    bce = nn.functional.binary_cross_entropy_with_logits(
        pred["ev"], ev, pos_weight=pw)
    total = pinball + 0.5 * mse + lambda_ev * bce
    return total, {"pinball": float(pinball.detach()),
                   "mse": float(mse.detach()), "bce": float(bce.detach())}


@torch.no_grad()
def predict_split(model, split, batch_size=2048, device="cpu", amp=False):
    """整切分推理: 返回 (q[N,2,H,3]工程量纲, evprob[N,2], y[N,2,H]原始,
    mask[N,2,H], ynow[N,2], times[N]) —— q已按split的标签统计量反归一化。"""
    model.eval()
    qs, evs, ys, ms, yns = [], [], [], [], []
    for x, y, mask, ynow, ev in split.batches(batch_size, shuffle=False):
        xt = torch.from_numpy(x).to(device)
        with torch.autocast(device_type=device.split(":")[0], enabled=amp):
            out = model(xt)
        qs.append(out["q"].float().cpu().numpy())
        evs.append(torch.sigmoid(out["ev"]).float().cpu().numpy())
        ys.append(y)
        ms.append(mask)
        yns.append(ynow)
    import numpy as np
    q = np.concatenate(qs) if qs else np.zeros((0, N_T, N_H, N_Q), np.float32)
    ev = np.concatenate(evs) if evs else np.zeros((0, N_T), np.float32)
    y = np.concatenate(ys) if ys else np.zeros((0, N_T, N_H), np.float32)
    m = np.concatenate(ms) if ms else np.zeros((0, N_T, N_H), bool)
    yn = np.concatenate(yns) if yns else np.zeros((0, N_T), np.float32)
    return split.denorm_q(q.astype(np.float32)), ev, y, m, yn, split.starts_times()
