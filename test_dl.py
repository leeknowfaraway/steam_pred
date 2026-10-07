# -*- coding: utf-8 -*-
"""深度学习一期(P1)单元测试: 窗口管线纪律 / 模型规格 / 损失 / 评测口径.

torch 相关用例在无 torch 环境自动跳过(现场机/CI); 数据管线用例只依赖
numpy/pandas(与 train.py 同栈)。全部用合成数据 —— 不依赖 ../data 归档。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from dl import data as D  # noqa: E402

try:
    import torch  # noqa: F401
    HAS_TORCH = True
except Exception:
    HAS_TORCH = False

WINDOW = 30          # 测试用小窗(与生产120同机制)


def make_wide(days=3, gap_after_day1=True):
    """合成1分钟宽表: 两段(中间停采大洞), 145列不必全 —— SplitData 只要求
    目标/事件列存在, 其余缺列自动NaN。炉侧再热列注入一段越线事件."""
    seg1 = pd.date_range("2026-06-01", periods=days * 1440, freq="1min")
    idxs = [seg1]
    if gap_after_day1:
        seg2 = pd.date_range(seg1[-1] + pd.Timedelta(days=10), periods=days * 1440,
                             freq="1min")
        idxs.append(seg2)
    idx = pd.DatetimeIndex(np.concatenate([i.values for i in idxs]))
    rng = np.random.default_rng(7)
    df = pd.DataFrame(
        {t: 500 + 20 * rng.random(len(idx)).astype(np.float32) for t in ("A", "B")},
        index=idx)
    # 机侧目标: 缓慢趋势 + 已知斜坡段(标签可对拍)
    trend = np.linspace(530, 540, len(idx)).astype(np.float32)
    df[D.TARGET_TAGS["main"]] = trend
    df[D.TARGET_TAGS["reheat"]] = 535 + 5 * np.sin(np.arange(len(idx)) / 60)
    # 炉侧事件源: 第二段开头后100分钟起, 545以上持续6分钟(显著事件)
    for tag in D.EVENT_TAGS.values():
        df[tag] = 530.0
    ev_start = len(seg1) + 100
    df.iloc[ev_start:ev_start + 6, df.columns.get_loc(D.EVENT_TAGS["reheat"])] = 547.0
    df.iloc[ev_start:ev_start + 6, df.columns.get_loc(D.EVENT_TAGS["main"])] = 546.0
    return df, ev_start


# ---------------- 窗口与标签纪律 ----------------
def test_segments():
    df, _ = make_wide()
    segs = D._segments(df.index)
    assert len(segs) == 2 and segs[0][0] == 0 and segs[1][1] == len(df)
    assert df.index[segs[1][0]] - df.index[segs[0][1] - 1] > pd.Timedelta(days=1)


def test_windows_never_cross_segment_and_labels_within():
    df, _ = make_wide()
    sd = D.SplitData("t", df, ["A", "B"], WINDOW)
    assert len(sd.starts) > 0
    segs = D._segments(df.index)
    # 每个窗末位置 t: [t-W, t] 与 [t, t+MAX_H] 全部落同一段
    for s in sd.starts:
        home = [a for a, b in segs if a <= s < b][0]
        _, b = [(a, b) for a, b in segs if a <= s < b][0]
        assert s - WINDOW >= home and s + D.MAX_H < b


def test_label_alignment():
    """y[t, h] 必须等于 df 目标列在 t+h 的原值; y_now = t 的原值."""
    df, _ = make_wide()
    sd = D.SplitData("t", df, ["A", "B"], WINDOW)
    for ti, tag in enumerate(D.TARGET_TAGS.values()):
        vals = df[tag].to_numpy(dtype=np.float32)
        for s in (sd.starts[0], sd.starts[len(sd.starts) // 2], sd.starts[-1]):
            for hi, h in enumerate(D.HORIZONS):
                assert sd.y[ti, s, hi] == pytest.approx(vals[s + h], rel=1e-5)
            assert sd.y_now[ti, s] == pytest.approx(vals[s], rel=1e-5)


def test_event_labels_match_over_cls_per_segment():
    """事件标签逐段生成: 第二段注入的事件在窗末位置产生[15,1,0,...]前导True."""
    import over_cls as oc
    df, ev_start = make_wide()
    sd = D.SplitData("t", df, ["A", "B"], WINDOW)
    # 直接对拍: 每段 build_labels 的输出与 SplitData.ev 一致
    segs = D._segments(df.index)
    for k, tag in enumerate(D.EVENT_TAGS.values()):
        for a, b in segs:
            ref = oc.build_labels(df[tag].iloc[a:b], D.MAX_H).to_numpy()
            np.testing.assert_array_equal(sd.ev[k, a:b], ref)


def test_norm_train_only_and_allnan_col():
    df, _ = make_wide()
    sd = D.SplitData("t", df, ["A"], WINDOW)
    mu = np.nanmean(sd.raw, axis=0)
    sd.set_norm(mu, np.nanstd(sd.raw, axis=0))
    # 全NaN列(缺测点) -> mu非有限被兜底为0/sigma1 -> 恒0输入(含时间特征3列)
    sd2 = D.SplitData("t2", df, ["NOPE"], WINDOW)
    sd2.set_norm(np.array([np.nan] * sd2.raw.shape[1]),
                 np.array([np.nan] * sd2.raw.shape[1]))
    assert np.isfinite(sd2.arr).all()
    np.testing.assert_allclose(sd2.arr[:, 0], 0.0)
    # norm后无NaN, 且train的mu约等于原值均值
    assert np.isfinite(sd.arr).all()
    assert sd.norm[0][0] == pytest.approx(float(np.nanmean(sd.raw[:, 0])),
                                          abs=1e-2)   # float32累加序差容差


def test_batches_shapes_mask_and_seed_determinism():
    df, _ = make_wide()
    sd = D.SplitData("t", df, ["A", "B"], WINDOW)
    sd.set_norm(np.zeros(sd.raw.shape[1]), np.ones(sd.raw.shape[1]))
    got = list(sd.batches(64, shuffle=False))
    x, y, m, yn, ev = got[0]
    assert x.shape == (min(64, len(sd)), WINDOW + 1, 4)   # 2tag+2时间特征
    assert y.shape[:2] == (x.shape[0], 2) and y.shape[2] == len(D.HORIZONS)
    assert m.dtype == bool and m.shape == y.shape
    # 人工制造一个NaN标签行(在首个窗末位置): 掩码必须为False
    sd.y[0, sd.starts[0], 0] = np.nan
    x2, y2, m2, *_ = next(iter(sd.batches(8, shuffle=False)))
    assert not m2[0, 0, 0]
    # 种子洗牌可复现
    a = [b[0] for b in sd.batches(32, shuffle=True, seed=3)]
    b = [b[0] for b in sd.batches(32, shuffle=True, seed=3)]
    for u, v in zip(a, b):
        np.testing.assert_array_equal(u, v)


# ---------------- 模型与损失(torch) ----------------
@pytest.mark.skipif(not HAS_TORCH, reason="无torch(dev venv外跳过)")
class TestModels:
    def _model(self, arch, seq=WINDOW + 1):
        from dl import models as M
        return M.build_model(arch, n_in=4, seq=seq)

    @pytest.mark.parametrize("arch", ["gru", "tcn", "dlinear"])
    def test_forward_shapes_and_quantile_monotonic(self, arch):
        from dl import models as M
        net = self._model(arch)
        x = torch.randn(8, WINDOW + 1, 4)
        out = net(x)
        assert out["q"].shape == (8, 2, 4, 3)
        assert out["ev"].shape == (8, 2)
        q = out["q"]
        assert torch.all(q[..., 0] <= q[..., 1]) and torch.all(q[..., 1] <= q[..., 2])

    def test_tcn_receptive_field_guard(self):
        from dl import models as M
        with pytest.raises(ValueError):
            M.TCNNet(n_in=4, channels=(64,))            # 感受野31<窗长
        m = M.TCNNet(n_in=4, channels=(64, 96, 128, 192, 192, 192, 192))
        assert m.receptive >= 121

    def test_tcn_causal_shape(self):
        """因果性: 扰动位置j的输入只影响>=j的输出位置(空洞卷积左侧padding纪律)."""
        from dl import models as M
        blk = M.TCNNet._block(4, 8, 3, 4, 0.0)
        blk.eval()
        x = torch.randn(2, 4, 20)
        with torch.no_grad():
            a = blk(x)
            x2 = x.clone()
            x2[:, :, 15:] += 100.0                    # 扰动位置15..19
            b = blk(x2)
        assert torch.allclose(a[..., :15], b[..., :15], atol=1e-4), \
            "扰动未来位置改变了过去位置的输出=非因果"
        assert not torch.allclose(a[..., 15:], b[..., 15:], atol=1e-4)
        # 整网信息通路: 扰动窗口末步必须影响输出
        net = self._model("tcn")
        net.eval()
        with torch.no_grad():
            y0 = net(x.transpose(1, 2))["ev"]
            x3 = x.clone()
            x3[:, :, -1] += 100.0
            y1 = net(x3.transpose(1, 2))["ev"]
        assert not torch.allclose(y0, y1, atol=1e-4)

    def test_loss_zero_for_perfect_and_mask(self):
        from dl import models as M
        y = torch.tensor([[[1.0, 2.0, 3.0, 4.0]] * 2])          # (1,2,4)
        m = torch.ones(1, 2, 4, dtype=torch.bool)
        ev = torch.zeros(1, 2)
        pred = {"q": y.unsqueeze(-1).repeat(1, 1, 1, 3),        # 完美且有序
                "ev": torch.full((1, 2), -1e4)}                 # ev=0, logit->-inf
        pw = torch.ones(2)
        loss, det = M.loss_fn(pred, y, m, ev, pw, 0.3)
        assert loss.item() < 1e-3 and det["mse"] < 1e-6
        # mask: 被掩目标即使预测离谱也不计入(只偏移目标0, 目标1保持完美)
        q2 = pred["q"].clone()
        q2[:, 0, :, :] += 1000.0
        pred2 = {"q": q2, "ev": pred["ev"]}
        m2 = m.clone()
        m2[0, 0, :] = False
        _, det2 = M.loss_fn(pred2, y, m2, ev, pw, 0.3)
        assert det2["mse"] < 1e-6 and det2["pinball"] < 1e-6

    @pytest.mark.parametrize("arch", ["gru", "tcn", "dlinear"])
    def test_one_step_overfit(self, arch):
        """三架构可训练性冒烟: 一步优化应显著降低批内损失."""
        from dl import models as M
        torch.manual_seed(0)
        net = self._model(arch)
        x = torch.randn(16, WINDOW + 1, 4)
        y = torch.randn(16, 2, 4)
        m = torch.ones(16, 2, 4, dtype=torch.bool)
        ev = (torch.rand(16, 2) > 0.5).float()
        opt = torch.optim.Adam(net.parameters(), lr=5e-3)
        pw = torch.ones(2)
        l0 = M.loss_fn(net(x), y, m, ev, pw)[0].item()
        for _ in range(30):
            opt.zero_grad()
            loss, _ = M.loss_fn(net(x), y, m, ev, pw)
            loss.backward()
            opt.step()
        l1 = M.loss_fn(net(x), y, m, ev, pw)[0].item()
        assert l1 < l0 * 0.7, f"{arch}: 30步过拟合未降损({l0:.3f}->{l1:.3f})"


# ---------------- 评测口径 ----------------
class TestEvalUtils:
    def test_rmse_mae(self):
        from dl.eval_dl import rmse_mae
        r = rmse_mae(np.array([1.0, 2.0, np.nan]), np.array([1.5, 2.0, 99.0]))
        assert r["n"] == 2 and r["rmse"] == pytest.approx(0.3535534)

    def test_event_eval_recall_and_false(self):
        from dl.eval_dl import event_eval
        idx = pd.date_range("2026-06-01", periods=2880, freq="1min")
        y = pd.Series(530.0, index=idx)
        y.iloc[1000:1006] = 547.0                     # 一个显著事件
        p = np.zeros(len(idx))
        p[985:1000] = 0.9                             # 提前15分钟开始报
        st = event_eval(y, p, thr=0.5)
        assert st["n_events"] == 1 and st["recall"] == 1.0
        assert st["false_day"] == 0.0 and st["lead_med"] >= 10
        # 误报: 远离事件的高概率段
        p2 = np.zeros(len(idx))
        p2[200:240] = 0.9
        st2 = event_eval(y, p2, thr=0.5)
        assert st2["recall"] == 0.0 and st2["false_day"] > 0

    def test_family_and_gate(self):
        from dl.eval_dl import family, gate_verdict
        assert family("gru_h192_w120_s42") == "gru_h192_w120"
        assert family("dlinear_w120_s10") == "dlinear_w120"
        assert family("tcn_s2026") == "tcn"
        # 门禁四条: 全过=go
        point = {("main_steam_temp", h): {"rmse": 1.0} for h in (3, 5, 10, 15)}
        point.update({("reheat_steam_temp", h): {"rmse": 2.0}
                      for h in (3, 5, 10, 15)})
        tbl = {k: {"rmse_mean": v["rmse"]} for k, v in point.items()}
        evd = [{"target": "main", "n_events": 2},
               {"target": "reheat", "n_events": 5}]
        evf = {"main": {"recall_mean": 0.8, "false_day_mean": 1.0},
               "reheat": {"recall_mean": 0.7, "false_day_mean": 2.0}}
        base = {"point": point, "event": {"main": {"recall": 0.5},
                                          "reheat": {"recall": 0.6}}}
        lin = {k: {"rmse_mean": v["rmse"] * 2} for k, v in point.items()}
        v, _ = gate_verdict(tbl, evf, evd, base, lin)
        assert v == "go"
        tbl_bad = {k: {"rmse_mean": v["rmse"] * 2} for k, v in point.items()}
        # RMSE不过但事件全绿: 对齐A5的止损分支(不要求胜DLinear)
        v2, _ = gate_verdict(tbl_bad, evf, evd, base, lin)
        assert v2 == "partial_event"
        # RMSE不过 且事件也失败 -> no_go
        evf_bad = {"main": {"recall_mean": 0.1, "false_day_mean": 1.0},
                   "reheat": {"recall_mean": 0.7, "false_day_mean": 9.0}}
        v2b, _ = gate_verdict(tbl_bad, evf_bad, evd, base, lin)
        assert v2b == "no_go"
        # 止损分支(P2-4对齐A5): RMSE不过但事件全绿即进 partial_event,
        # 不要求打赢 DLinear(回归弱正是回归留LGBM的原因)
        v3, det = gate_verdict(tbl_bad, evf, evd, base, None)
        assert v3 == "partial_event" and det["c4"]["ok"] is False
        # cls对照缺失 = 未验证, C2 fail-closed(对抗审查R1 P2-3)
        v4, det4 = gate_verdict(tbl, evf, evd, {"point": point, "event": {}}, lin)
        assert det4["c2"][0]["ok"] is False and v4 == "no_go"
        # 测试周0事件 = 不可判(➖), 不计入否决
        evd0 = [{"target": "main", "n_events": 0},
                {"target": "reheat", "n_events": 5}]
        v5, det5 = gate_verdict(tbl, evf, evd0, base, lin)
        assert det5["c2"][0]["na"] is True and v5 == "go"
