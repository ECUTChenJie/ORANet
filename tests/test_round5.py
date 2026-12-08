"""CPU tests for round 5 (Null-space Spectral Borrowing, phcr/model_n.py).

    python tests/test_round5.py
"""
from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from phcr.model_n import NSB, PHCRNetN, high_pass, count_parameters_n   # noqa: E402
from phcr.model_x import PHCRNetX, PHCRXConfig, octave_split            # noqa: E402
from phcr.model_z import region_error_decomposition                     # noqa: E402

R3 = dict(ihrm_msi_skip=True, sogd_alpha_init=0.9, ocur_eta_h_init=0.9,
          ocur_eta_m_init=0.9, scalar_param_mult=10.0)
LITE = dict(R3, arch_lite=True)
X2 = dict(LITE, rwdi_levels=2)


def lgct_bands(n_bands: int, n_select: int = 5):
    gap = n_bands / (n_select - 1.0)
    return [0] + [int(gap * i) for i in range(1, n_select - 1)] + [n_bands - 1]


def _inputs(B, H, s, seed=0):
    g = torch.Generator().manual_seed(seed)
    yh = torch.rand(1, B, H // s, H // s, generator=g, dtype=torch.float64) * 255
    ym = torch.rand(1, 5, H, H, generator=g, dtype=torch.float64) * 255
    return yh, ym


def _randomize_(model, seed=1, std=0.05):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn(p.shape, generator=g, dtype=p.dtype) * std)


def _pair(cfg_extra, nsb_extra=None, seed=0):
    torch.manual_seed(seed)
    base = PHCRNetX(PHCRXConfig.from_dict(dict(cfg_extra))).double()
    torch.manual_seed(seed)
    net = PHCRNetN(dict(cfg_extra, **{"nsb": True, **(nsb_extra or {})})).double()
    return base, net


def test_step0_bit_identical_to_x2_and_shared_init():
    for extra in (X2, dict(LITE, scale=8, rwdi_levels=3)):
        base, net = _pair(extra)
        sb, sn = base.state_dict(), net.state_dict()
        assert set(sn) - set(sb) == {k for k in sn if k.startswith("nsb.")}
        assert set(sb) <= set(sn)
        for k, v in sb.items():
            assert torch.equal(v, sn[k]), k
        s = extra.get("scale", 4)
        yh, ym = _inputs(144, 64, s)
        with torch.no_grad():
            ob, on = base.eval()(yh, ym), net.eval()(yh, ym)
        assert torch.equal(ob["X_hat"], on["X_hat"])
        assert torch.equal(on["X_n"], on["X_f"])


def test_increment_confined_to_region_R3():
    for extra in (X2, dict(LITE, scale=8, rwdi_levels=3)):
        s = extra.get("scale", 4)
        L = {4: 2, 8: 3}[s]
        _, net = _pair(extra)
        _randomize_(net, seed=3)
        with torch.no_grad():
            net.nsb.p_gamma.fill_(0.05)                 # gamma = 0.5 with mult 10
        yh, ym = _inputs(144, 64, s, seed=1)
        with torch.no_grad():
            out = net.eval()(yh, ym)
        inc = (out["X_n"] - out["X_f"]) / 255
        assert inc.abs().max() > 1e-4                    # the module does something
        assert net.msi_op(inc).abs().max() < 1e-10 * inc.abs().max() + 1e-12   # invisible to the MSI
        assert (inc - high_pass(inc, L)).abs().max() < 1e-10 * inc.abs().max() + 1e-12  # no LL_L part
        gt = torch.rand(out["X_f"].shape, generator=torch.Generator().manual_seed(5), dtype=torch.float64) * 255
        P = net.msi_op.P_obs64
        df = region_error_decomposition(out["X_f"], gt, P, levels=L)
        dn = region_error_decomposition(out["X_n"], gt, P, levels=L)
        for key in ("R1_low", "R2_high_obs"):
            assert abs(df[key] - dn[key]) <= 1e-9 * max(df[key], 1.0), (key, df[key], dn[key])
        assert abs(df["R3_high_null"] - dn["R3_high_null"]) > 1e-6


def test_noproj_ablation_is_not_confined():
    _, net = _pair(X2, dict(nsb_project=False))
    _randomize_(net, seed=3)
    with torch.no_grad():
        net.nsb.p_gamma.fill_(0.05)
    yh, ym = _inputs(144, 64, 4, seed=1)
    with torch.no_grad():
        out = net.eval()(yh, ym)
    inc = (out["X_n"] - out["X_f"]) / 255
    assert net.msi_op(inc).abs().max() > 1e-4


def test_high_pass_matches_octave_split():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(2, 3, 64, 64, generator=g, dtype=torch.float64)
    for L in (1, 2, 3):
        low = octave_split(x, L)[-1]
        assert torch.allclose(high_pass(x, L), x - low, rtol=0, atol=1e-12)


def _nsb_weights(nsb, y_h, y_m):
    """Re-run the weight computation of NSB.forward (for inspection)."""
    captured = {}
    orig = torch.softmax

    def spy(t, dim=None, **kw):
        out = orig(t, dim=dim, **kw)
        captured["w"] = out
        return out
    torch.softmax = spy
    try:
        nsb(torch.zeros(y_h.shape[0], y_h.shape[1], *y_m.shape[-2:], dtype=y_h.dtype), y_h, y_m)
    finally:
        torch.softmax = orig
    return captured["w"]


def test_weights_convex_and_masked():
    _, net = _pair(X2)
    nsb = net.nsb.eval()
    yh, ym = _inputs(144, 32, 4, seed=2)
    w = _nsb_weights(nsb, yh / 255, ym / 255)              # [1, K, h, s, w, s]
    assert torch.allclose(w.sum(1), torch.ones_like(w.sum(1)), atol=1e-12)
    assert (w >= 0).all()
    k_up_left = nsb.offsets.index((-1, -1))
    assert (w[:, k_up_left, 0] == 0).all() and (w[:, k_up_left, :, :, 0] == 0).all()   # outside the image


def test_physical_similarity_finds_matching_neighbour():
    """If Y_M(p) equals R Y_H of the own LR cell, the own cell gets the largest weight."""
    _, net = _pair(X2, dict(nsb_sigma_init=100.0, nsb_tau_init=0.05))
    nsb = net.nsb.eval()
    yh, _ = _inputs(144, 32, 4, seed=4)
    yh = yh / 255
    ym = torch.repeat_interleave(torch.repeat_interleave(net.msi_op(yh), 4, -2), 4, -1)
    w = _nsb_weights(nsb, yh, ym)
    centre = nsb.offsets.index((0, 0))
    assert (w.argmax(1) == centre).all()


def test_gradients_reach_every_nsb_parameter():
    for extra in (dict(), dict(nsb_phys=False), dict(nsb_project=False)):
        _, net = _pair(X2, extra)
        _randomize_(net, seed=7)
        net.train()
        yh, ym = _inputs(144, 64, 4, seed=3)
        out = net(yh, ym)
        out["X_hat"].abs().mean().backward()
        dead = [n for n, p in net.nsb.named_parameters() if p.grad is None or p.grad.abs().sum() == 0]
        if not extra.get("nsb_phys", True):
            dead = [n for n in dead if n != "p_tau"]        # tau only scales the physical term
        assert not dead, (extra, dead)


def test_new_datasets_and_x8_build_and_count():
    for B in (144, 103, 128):
        cfg = dict(X2, num_bands=B, msi_bands=lgct_bands(B), nsb=True)
        torch.manual_seed(0)
        net = PHCRNetN(cfg).double().eval()
        yh, ym = _inputs(B, 64, 4)
        with torch.no_grad():
            out = net(yh, ym)
        assert out["X_hat"].shape == (1, B, 64, 64) and torch.isfinite(out["X_hat"]).all()
    c = count_parameters_n(PHCRNetN(dict(X2, nsb=True)))
    base = sum(p.numel() for p in PHCRNetX(PHCRXConfig.from_dict(X2)).parameters())
    print("params x2:", base, " x2+NSB:", c["total"], " NSB:", c["nsb"])
    assert c["total"] == base + c["nsb"] and 0 < c["nsb"] < 5000


NST = dict(nsb=True, nsb_variant="nst")


def test_nst_step0_identical_and_confined_to_R3():
    for extra in (X2, dict(LITE, scale=8, rwdi_levels=3)):
        s = extra.get("scale", 4)
        L = {4: 2, 8: 3}[s]
        base, net = _pair(extra, NST)
        sb, sn = base.state_dict(), net.state_dict()
        for k, v in sb.items():
            assert torch.equal(v, sn[k]), k
        yh, ym = _inputs(144, 64, s, seed=1)
        with torch.no_grad():
            assert torch.equal(base.eval()(yh, ym)["X_hat"], net.eval()(yh, ym)["X_hat"])
        _randomize_(net, seed=3)
        with torch.no_grad():
            net.nsb.p_gamma.fill_(0.05)
            out = net.eval()(yh, ym)
        inc = (out["X_n"] - out["X_f"]) / 255
        assert inc.abs().max() > 1e-4
        assert net.msi_op(inc).abs().max() < 1e-10 * inc.abs().max() + 1e-12
        assert (inc - high_pass(inc, L)).abs().max() < 1e-10 * inc.abs().max() + 1e-12
        assert 0 < float(out["aux"]["nst_refine_share"]) < 1


def test_nst_gradients_and_count():
    for extra in (dict(NST), dict(NST, nsb_phys=False), dict(NST, nst_refine_blocks=0)):
        _, net = _pair(X2, extra)
        _randomize_(net, seed=7)
        net.train()
        yh, ym = _inputs(144, 64, 4, seed=3)
        net(yh, ym)["X_hat"].abs().mean().backward()
        dead = [n for n, p in net.nsb.named_parameters() if p.grad is None or p.grad.abs().sum() == 0]
        if not extra.get("nsb_phys", True):
            dead = [n for n in dead if n != "p_tau"]
        assert not dead, (extra, dead)
    for B in (144, 103, 128):
        torch.manual_seed(0)
        net = PHCRNetN(dict(X2, num_bands=B, msi_bands=lgct_bands(B), **NST)).double().eval()
        assert net.nsb is not None and type(net.nsb).__name__ == "NST"
        yh, ym = _inputs(B, 64, 4)
        with torch.no_grad():
            assert torch.isfinite(net(yh, ym)["X_hat"]).all()
    for extra in (dict(NST), dict(NST, nst_refine_blocks=0)):
        c = count_parameters_n(PHCRNetN(dict(X2, **extra)))
        print("params x2+NST", extra, c["total"], " module:", c["nsb"])


SUT = dict(nsb=True, nsb_variant="sut")


def test_sut_step0_identical_and_confined_to_R3():
    for extra in (X2, dict(LITE, scale=8, rwdi_levels=3)):
        s = extra.get("scale", 4)
        L = {4: 2, 8: 3}[s]
        base, net = _pair(extra, SUT)
        sb, sn = base.state_dict(), net.state_dict()
        for k, v in sb.items():
            assert torch.equal(v, sn[k]), k
        yh, ym = _inputs(144, 64, s, seed=1)
        with torch.no_grad():
            assert torch.equal(base.eval()(yh, ym)["X_hat"], net.eval()(yh, ym)["X_hat"])
        _randomize_(net, seed=3)
        with torch.no_grad():
            net.nsb.p_gamma.fill_(0.05)
            out = net.eval()(yh, ym)
        inc = (out["X_n"] - out["X_f"]) / 255
        assert inc.abs().max() > 1e-4
        assert net.msi_op(inc).abs().max() < 1e-10 * inc.abs().max() + 1e-12
        assert (inc - high_pass(inc, L)).abs().max() < 1e-10 * inc.abs().max() + 1e-12
        a = out["aux"]
        assert 0 < float(a["sut_refine_share"]) < 1 and 0 <= float(a["sut_bank_mass"]) <= 1
        assert float(a["sut_mean_borrow_dist"]) > 0
        assert not net.ocur.__dict__["_ctx"]          # F_l is not kept after the forward


def test_sut_uses_backbone_feature_and_global_tokens():
    """F_l reaches the query (ctx) and tokens far from p get weight (global attention)."""
    _, net = _pair(X2, SUT)
    _randomize_(net, seed=5)
    yh, ym = _inputs(144, 64, 4, seed=2)
    seen = {}
    h = net.nsb.q_enc.register_forward_hook(lambda m, i, o: seen.__setitem__("cin", i[0].shape[1]))
    with torch.no_grad():
        out = net.eval()(yh, ym)
    h.remove()
    assert seen["cin"] == 5 + 144 + net.cfg.channels
    assert float(out["aux"]["sut_mean_borrow_dist"]) > 1.0


def test_sut_gradients_ablations_and_count():
    for extra in (dict(SUT), dict(SUT, nsb_phys=False), dict(SUT, sut_ctx=False), dict(SUT, sut_iters=1),
                  dict(SUT, sut_bank=0), dict(SUT, sut_blocks=0)):
        _, net = _pair(X2, extra)
        _randomize_(net, seed=7)
        net.train()
        yh, ym = _inputs(144, 64, 4, seed=3)
        net(yh, ym)["X_hat"].abs().mean().backward()
        dead = [n for n, p in net.nsb.named_parameters() if p.grad is None or p.grad.abs().sum() == 0]
        if not extra.get("nsb_phys", True):
            dead = [n for n in dead if n != "p_tau"]
        assert not dead, (extra, dead)
    for B in (144, 103, 128):
        torch.manual_seed(0)
        net = PHCRNetN(dict(X2, num_bands=B, msi_bands=lgct_bands(B), **SUT)).double().eval()
        yh, ym = _inputs(B, 64, 4)
        with torch.no_grad():
            assert torch.isfinite(net(yh, ym)["X_hat"]).all()
    for extra in (dict(SUT), dict(SUT, sut_bank=0, sut_iters=1, sut_blocks=0)):
        c = count_parameters_n(PHCRNetN(dict(X2, **extra)))
        print("params x2+SUT", extra, c["total"], " module:", c["nsb"])


def test_sut_full_size_float32_forward_backward():
    """128x128 crop, float32, as in training (timing printed, CPU)."""
    import time
    torch.manual_seed(0)
    net = PHCRNetN(dict(X2, **SUT)).train()
    _randomize_(net, seed=9, std=0.01)
    g = torch.Generator().manual_seed(0)
    yh = torch.rand(1, 144, 32, 32, generator=g) * 255
    ym = torch.rand(1, 5, 128, 128, generator=g) * 255
    t = time.time()
    out = net(yh, ym)
    out["X_hat"].abs().mean().backward()
    print(f"SUT 128x128 fwd+bwd CPU: {time.time() - t:.1f}s")
    assert torch.isfinite(out["X_hat"]).all()


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok", t.__name__)
    print(f"{len(tests)} tests passed")
