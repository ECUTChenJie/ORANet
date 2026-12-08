"""Shape, gradient, ablation-variant and module-property tests for PHCR-Net."""
import itertools
import math
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from phcr import PHCRConfig, PHCRNet  # noqa: E402
from phcr.modules import WindowCrossAttention  # noqa: E402
from phcr.operators import HSIOperator  # noqa: E402

SMALL = dict(num_bands=31, msi_bands=[0, 10, 20, 30], channels=16, heads=2, window=4,
             rwdi_hidden=8, data_scale=1.0)


def _inputs(cfg, N=2, H=32, W=32, dtype=torch.float32, seed=0):
    g = torch.Generator().manual_seed(seed)
    s, B = cfg.scale, cfg.num_bands
    x = torch.rand(N, B, H, W, generator=g, dtype=dtype)
    op = HSIOperator((H, W), s, cfg.psf_ksize, cfg.psf_sigma)
    y_h = op(x)
    y_m = x[:, list(cfg.msi_bands)]
    return x, y_h, y_m


def test_forward_shapes_various_sizes():
    cases = [
        dict(num_bands=31, msi_bands=[0, 10, 20, 30], scale=4, H=32, W=32),
        dict(num_bands=144, msi_bands=[0, 36, 72, 108, 143], scale=4, H=32, W=64),
        dict(num_bands=20, msi_bands=[1, 5, 9], scale=2, H=24, W=40),   # window padding path
        dict(num_bands=17, msi_bands=[0, 16], scale=8, H=64, W=48),
    ]
    for c in cases:
        H, W = c.pop("H"), c.pop("W")
        cfg = PHCRConfig(**{**SMALL, **c})
        net = PHCRNet(cfg).eval()
        x, y_h, y_m = _inputs(cfg, H=H, W=W)
        with torch.no_grad():
            out = net(y_h, y_m)
        for k in ("X_hat", "X_f", "X_c", "X_up", "X_corr"):
            assert out[k].shape == x.shape, (k, out[k].shape, x.shape)
            assert torch.isfinite(out[k]).all()


def test_backward_all_params_get_gradients():
    cfg = PHCRConfig(**SMALL)
    net = PHCRNet(cfg)
    x, y_h, y_m = _inputs(cfg)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for step in range(2):  # zero-initialised GSM last layer blocks fc1 grads on step 0 only
        opt.zero_grad()
        out = net(y_h, y_m)
        loss = (out["X_hat"] - x).abs().mean() + (out["X_c"] - x).abs().mean()
        loss.backward()
        missing = [n for n, p in net.named_parameters() if p.grad is None]
        assert not missing, f"no gradient: {missing}"
        nonfinite = [n for n, p in net.named_parameters() if not torch.isfinite(p.grad).all()]
        assert not nonfinite, f"non-finite gradient: {nonfinite}"
        zero = [n for n, p in net.named_parameters() if p.grad.abs().max() == 0]
        if step == 0:
            assert set(zero) <= {"gsm.fc1.weight", "gsm.fc1.bias"}, zero
        else:
            assert not zero, f"zero gradient after one step: {zero}"
        opt.step()


def test_all_ablation_variants_run():
    grid = dict(sogd_projection=[True, False], sogd_compensation=[True, False], use_gsm=[True, False],
                lsci_mode=["attn_gate", "attn", "concat"], rwdi_mode=["none", "direct", "residual", "residual_gate"],
                ocur_mode=["none", "fixed", "learned"])
    keys = list(grid)
    # one-factor-at-a-time around the full model + the minimal core
    variants = [{}]
    for k in keys:
        for v in grid[k]:
            variants.append({k: v})
    variants.append(dict(sogd_projection=False, sogd_compensation=False, use_gsm=False,
                         lsci_mode="concat", rwdi_mode="none", ocur_mode="none"))
    for v in variants:
        cfg = PHCRConfig(**{**SMALL, **v})
        net = PHCRNet(cfg)
        x, y_h, y_m = _inputs(cfg, N=1)
        out = net(y_h, y_m)
        loss = (out["X_hat"] - x).abs().mean()
        loss.backward()
        assert torch.isfinite(loss), v
    fixed = PHCRNet(PHCRConfig(**{**SMALL, "ocur_mode": "fixed"}))
    assert not any("ocur" in n for n, _ in fixed.named_parameters()), "fixed OCUR must not train eta"


def test_identity_like_initialisation():
    """At init X_c ~ X_up (small IHRM output) and the GSM gate is exactly 1."""
    cfg = PHCRConfig(**SMALL)
    net = PHCRNet(cfg).eval()
    x, y_h, y_m = _inputs(cfg)
    with torch.no_grad():
        out = net(y_h, y_m)
    rel = (out["X_c"] - out["X_up"]).abs().mean() / out["X_up"].abs().mean()
    assert rel < 1e-3, rel
    rel = (out["X_f"] - out["X_c"]).abs().mean() / out["X_c"].abs().mean()
    assert rel < 1e-3, rel
    assert torch.allclose(out["aux"]["gsm_g_mean"], torch.tensor(1.0))


def test_sogd_full_step_hits_msi_observation():
    """With alpha = 1/||R||^2 and orthonormal-row R, R X_corr == Y_M exactly."""
    cfg = PHCRConfig(**{**SMALL, "sogd_alpha_init": 0.9999})
    net = PHCRNet(cfg).double()
    with torch.no_grad():
        net.sogd.alpha.p.fill_(40.0)  # sigmoid -> 1
    x, y_h, y_m = _inputs(cfg, dtype=torch.float64)
    out = net(y_h, y_m)
    assert (net.msi_op(out["X_corr"]) - y_m).abs().max() < 1e-12
    # the null-space component of X_corr is untouched by the compensation
    assert (net.msi_op.project_null(out["X_corr"] - out["X_up"])).abs().max() < 1e-12


def test_ocur_fixed_point_and_bounds():
    cfg = PHCRConfig(**{**SMALL, "rwdi_mode": "none"})
    net = PHCRNet(cfg).double()
    x, y_h, y_m = _inputs(cfg, dtype=torch.float64)
    op = net.hsi_op(32, 32, x.device)
    x_hat, aux = net.ocur(x, y_h, y_m, op)  # consistent input -> unchanged
    assert (x_hat - x).abs().max() < 1e-12
    assert 0 < aux["eta_H"] < 1 / op.op_norm_sq and 0 < aux["eta_M"] < 1 / net.msi_op.op_norm_sq
    # non-expansive linear part: ||(I - eH A*A - eM R^T R) d|| <= ||d||
    d = torch.randn_like(x)
    lin = d - aux["eta_H"] * op.adjoint(op(d)) - aux["eta_M"] * net.msi_op.adjoint(net.msi_op(d))
    assert lin.norm() <= d.norm() * (1 + 1e-12)


def _naive_window_attention(m, fq, fkv):
    """Reference: loop over windows, only valid (unpadded) keys, explicit softmax."""
    N, C, H, W = fq.shape
    ws, nh = m.ws, m.heads
    hd = C // nh
    q_all = m.q(m.norm_q(fq).permute(0, 2, 3, 1))
    kv_all = m.kv(m.norm_kv(fkv).permute(0, 2, 3, 1))
    out = torch.zeros(N, H, W, C, dtype=fq.dtype)
    bias_full = m.rpb[m.rp_index.view(-1)].view(ws * ws, ws * ws, nh)
    for n in range(N):
        for y0 in range(0, H, ws):
            for x0 in range(0, W, ws):
                ys, xs = range(y0, min(y0 + ws, H)), range(x0, min(x0 + ws, W))
                pos = [(y, x) for y in ys for x in xs]
                loc = [(y - y0) * ws + (x - x0) for y, x in pos]
                q = torch.stack([q_all[n, y, x] for y, x in pos]).view(len(pos), nh, hd)
                kv = torch.stack([kv_all[n, y, x] for y, x in pos]).view(len(pos), 2, nh, hd)
                k, v = kv[:, 0], kv[:, 1]
                logits = torch.einsum("qhd,khd->hqk", q, k) / math.sqrt(hd)
                logits = logits + bias_full[loc][:, loc].permute(2, 0, 1)
                o = torch.einsum("hqk,khd->qhd", logits.softmax(-1), v).reshape(len(pos), C)
                o = m.proj(o)
                for i, (y, x) in enumerate(pos):
                    out[n, y, x] = o[i]
    return out.permute(0, 3, 1, 2)


def test_window_cross_attention_matches_reference_with_padding():
    torch.manual_seed(0)
    m = WindowCrossAttention(8, window=4, heads=2).double()
    for H, W in ((8, 8), (6, 10)):
        fq = torch.randn(2, 8, H, W, dtype=torch.float64)
        fkv = torch.randn(2, 8, H, W, dtype=torch.float64)
        a = m(fq, fkv)
        b = _naive_window_attention(m, fq, fkv)
        assert (a - b).abs().max() < 1e-10, ((a - b).abs().max(), H, W)


def test_physical_operator_shared_with_losses():
    """Model, OCUR and losses use the same operator objects (single source of truth)."""
    net = PHCRNet(PHCRConfig(**SMALL))
    assert net.sogd.msi_op is net.msi_op and net.rwdi.msi_op is net.msi_op and net.ocur.msi_op is net.msi_op
    assert net.hsi_op(32, 32, "cpu") is net.hsi_op(32, 32, "cpu")


if __name__ == "__main__":
    from run_all import run_module
    sys.exit(run_module(sys.modules[__name__]))
