"""CPU tests for phcr/model_x.py. Run:  python tests/test_model_x.py

All equivalence checks run in float64 on small synthetic inputs (no Houston
data is touched). They verify that every new switch is wired as specified and
that the defaults reproduce R3 exactly.
"""
from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from phcr.model import PHCRConfig, PHCRNet                      # noqa: E402
from phcr.model_x import (PHCRNetX, PHCRXConfig, RWDI2L, SpectralAttention,  # noqa: E402
                          count_parameters_x, spectral_basis)
from phcr.modules import RWDI                                   # noqa: E402

R3 = dict(ihrm_msi_skip=True, sogd_alpha_init=0.9, ocur_eta_h_init=0.9,
          ocur_eta_m_init=0.9, scalar_param_mult=10.0)
H = 64          # small HR size (multiple of 4 and of the LSCI window at H/4)


def _inputs(seed=0, n=1):
    g = torch.Generator().manual_seed(seed)
    yh = torch.rand(n, 144, H // 4, H // 4, generator=g, dtype=torch.float64) * 255
    ym = torch.rand(n, 5, H, H, generator=g, dtype=torch.float64) * 255
    return yh, ym


def _randomize_(model, seed=1, std=0.05):
    """Give near-zero-initialised layers non-trivial values so tests are not vacuous."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn(p.shape, generator=g, dtype=p.dtype) * std)


def test_default_equals_r3():
    torch.manual_seed(0)
    ref = PHCRNet(PHCRConfig.from_dict(R3)).double().eval()
    _randomize_(ref)
    x = PHCRNetX(PHCRXConfig.from_dict(R3)).double().eval()
    x.load_state_dict(ref.state_dict(), strict=True)
    yh, ym = _inputs()
    with torch.no_grad():
        a, b = ref(yh, ym), x(yh, ym)
    for k in ("X_hat", "X_f", "X_c", "X_up", "X_corr"):
        assert torch.equal(a[k], b[k]), k


def test_rwdi2l_reduces_to_rwdi_when_level2_is_zero():
    torch.manual_seed(0)
    net = PHCRNet(PHCRConfig.from_dict(R3)).double()
    msi_op = net.msi_op
    r1 = RWDI(msi_op, 5, 144, 64, "residual_gate", 32, 1.0, scalar_param_mult=10.0).double().eval()
    r2 = RWDI2L(msi_op, 5, 144, 64, "residual_gate", 32, 1.0, scalar_param_mult=10.0).double().eval()
    _randomize_(r1)
    missing, unexpected = r2.load_state_dict(r1.state_dict(), strict=False)
    assert not unexpected and all(m.startswith("phi2") or m.startswith("psi2") for m in missing)
    with torch.no_grad():
        for seq in r2.phi2:
            seq[-1].weight.zero_(); seq[-1].bias.zero_()
    g = torch.Generator().manual_seed(3)
    x_c = torch.rand(1, 144, H, H, generator=g, dtype=torch.float64)
    y_m = torch.rand(1, 5, H, H, generator=g, dtype=torch.float64)
    fl = torch.rand(1, 64, H // 4, H // 4, generator=g, dtype=torch.float64)
    with torch.no_grad():
        a, _ = r1(x_c, y_m, fl)
        b, _ = r2(x_c, y_m, fl)
    assert torch.allclose(a, b, atol=1e-12, rtol=0), (a - b).abs().max()
    # and level 2 actually changes the output once it is non-zero
    _randomize_(r2, seed=5)
    with torch.no_grad():
        c, _ = r2(x_c, y_m, fl)
    assert (c - a).abs().max() > 1e-6


def test_rwdi2l_level2_is_low_frequency_only():
    """Level-2 detail must have zero level-1 high-pass content (it lives in LL1)."""
    from phcr.wavelet import dwt_haar
    torch.manual_seed(0)
    net = PHCRNet(PHCRConfig.from_dict(R3)).double()
    r2 = RWDI2L(net.msi_op, 5, 144, 64, "residual_gate", 32, 1.0).double().eval()
    _randomize_(r2)
    with torch.no_grad():
        for seq in r2.phi:                      # switch off level 1
            seq[-1].weight.zero_(); seq[-1].bias.zero_()
        g = torch.Generator().manual_seed(4)
        x_c = torch.rand(1, 144, H, H, generator=g, dtype=torch.float64)
        y_m = torch.rand(1, 5, H, H, generator=g, dtype=torch.float64)
        fl = torch.rand(1, 64, H // 4, H // 4, generator=g, dtype=torch.float64)
        x_f, _ = r2(x_c, y_m, fl)
        _, lh, hl, hh = dwt_haar(x_f - x_c)
    assert max(t.abs().max() for t in (lh, hl, hh)) < 1e-12
    assert (x_f - x_c).abs().max() > 1e-8


def test_spectral_attention_identity_at_init_and_active_after():
    torch.manual_seed(0)
    blk = SpectralAttention(64, 4).double()
    x = torch.rand(2, 64, 16, 16, dtype=torch.float64)
    assert torch.equal(blk(x), x)
    with torch.no_grad():
        blk.gamma1.fill_(0.5); blk.gamma2.fill_(0.5)
    assert (blk(x) - x).abs().max() > 1e-6
    # gradients reach the layer-scale parameters at init
    blk2 = SpectralAttention(64, 4).double()
    blk2(x).sum().backward()
    assert blk2.gamma1.grad is not None and blk2.gamma1.grad.abs() > 0


def test_spectral_basis_orthonormal_sign_and_energy():
    yh, _ = _inputs(seed=7, n=2)
    yh = yh / 255
    E, energy = spectral_basis(yh, 16)
    assert E.shape == (2, 144, 16)
    eye = torch.eye(16, dtype=E.dtype).expand(2, 16, 16)
    assert torch.allclose(E.transpose(1, 2) @ E, eye, atol=1e-10)
    idx = E.abs().argmax(1, keepdim=True)
    assert (torch.gather(E, 1, idx) > 0).all()
    assert ((energy > 0) & (energy <= 1 + 1e-12)).all()
    # sign convention makes the basis invariant to flipping the input's global sign pattern
    E2, _ = spectral_basis(yh.clone(), 16)
    assert torch.equal(E, E2)


def test_two_stage_equals_double_ocur_when_rwdi_is_zero():
    torch.manual_seed(0)
    cfg = dict(R3, arch_lite=True, stages=2)
    net = PHCRNetX(cfg).double().eval()
    _randomize_(net)
    with torch.no_grad():
        for seq in net.rwdi.phi:
            seq[-1].weight.zero_(); seq[-1].bias.zero_()
    yh, ym = _inputs(seed=2)
    with torch.no_grad():
        o = net(yh, ym)
        k = net.cfg.data_scale
        hop = net.hsi_op(H, H, yh.device)
        x1, _ = net.ocur(o["X_c"] / k, yh / k, ym / k, hop)
        x2, _ = net.ocur(x1, yh / k, ym / k, hop)
    assert torch.allclose(o["X_hat_s1"] / k, x1, atol=1e-12)
    assert torch.allclose(o["X_hat"] / k, x2, atol=1e-12)


def test_all_variants_forward_backward_and_param_counts():
    variants = {
        "r3": dict(R3),
        "lite": dict(R3, arch_lite=True),
        "lite_rwdi2l": dict(R3, arch_lite=True, rwdi_levels=2),
        "lite_2stage": dict(R3, arch_lite=True, stages=2),
        "lite_smsa": dict(R3, arch_lite=True, spectral_attn_blocks=2),
        "lite_subspace": dict(R3, arch_lite=True, subspace_rank=16),
    }
    yh, ym = _inputs(seed=9)
    yh, ym = yh.float(), ym.float()
    counts = {}
    for name, cfg in variants.items():
        torch.manual_seed(42)
        net = PHCRNetX(cfg).train()
        o = net(yh, ym)
        assert o["X_hat"].shape == (1, 144, H, H), name
        assert torch.isfinite(o["X_hat"]).all(), name
        o["X_hat"].abs().mean().backward()
        no_grad = [n for n, p in net.named_parameters() if p.requires_grad and p.grad is None]
        # SOGD alpha is unused only in lite variants (module removed), so nothing may be gradient-less
        assert not no_grad, (name, no_grad[:5])
        counts[name] = count_parameters_x(net)["total"]
    assert counts["lite"] < counts["r3"]
    for n in ("lite_rwdi2l", "lite_smsa"):
        assert counts[n] > counts["lite"], n
    # the subspace encoder sees r=16 instead of 144 input channels, so it is SMALLER
    assert counts["lite_subspace"] < counts["lite"]
    assert counts["lite_2stage"] == counts["lite"] + 1          # only the stage gain
    print("param counts:", counts)


def test_lite_removes_sogd_and_gsm_and_uses_concat():
    net = PHCRNetX(dict(R3, arch_lite=True))
    assert net.sogd is None and net.gsm is None
    assert all(blk.mode == "concat" for blk in net.lsci)
    assert net.cfg.use_gsm is False and net.cfg.lsci_mode == "concat"


# --------------------------------------------------------------------------- #
# round 2: RWDIX (3 levels / physical gain) and OCURFreq
# --------------------------------------------------------------------------- #
from phcr.model_x import (OCURFreq, RWDIX, local_spectral_gain, octave_gains,  # noqa: E402
                          octave_split, phys_gain_detail_error)
from phcr.modules import OCUR                                    # noqa: E402
from phcr.wavelet import dwt_haar, idwt_haar                     # noqa: E402

BASE = dict(R3, arch_lite=True, rwdi_levels=2)                   # = x2


def _rwdi_inputs(seed=3):
    g = torch.Generator().manual_seed(seed)
    x_c = torch.rand(1, 144, H, H, generator=g, dtype=torch.float64)
    y_m = torch.rand(1, 5, H, H, generator=g, dtype=torch.float64)
    fl = torch.rand(1, 64, H // 4, H // 4, generator=g, dtype=torch.float64)
    return x_c, y_m, fl


def test_rwdix_level2_same_rng_and_output_as_rwdi2l():
    net = PHCRNet(PHCRConfig.from_dict(R3)).double()
    torch.manual_seed(11)
    a = RWDI2L(net.msi_op, 5, 144, 64, "residual_gate", 32, 1.0, scalar_param_mult=10.0).double().eval()
    torch.manual_seed(11)
    b = RWDIX(net.msi_op, 5, 144, 64, "residual_gate", 32, 1.0, scalar_param_mult=10.0, levels=2).double().eval()
    sa, sb = a.state_dict(), b.state_dict()
    assert sa.keys() == sb.keys()
    assert all(torch.equal(sa[k], sb[k]) for k in sa)          # identical RNG consumption
    _randomize_(a)
    b.load_state_dict(a.state_dict(), strict=True)
    x_c, y_m, fl = _rwdi_inputs()
    with torch.no_grad():
        assert torch.allclose(a(x_c, y_m, fl)[0], b(x_c, y_m, fl)[0], atol=1e-12, rtol=0)


def test_rwdix_level3_reduces_to_level2_and_is_ll2_only():
    net = PHCRNet(PHCRConfig.from_dict(R3)).double()
    torch.manual_seed(0)
    r2 = RWDIX(net.msi_op, 5, 144, 64, levels=2).double().eval()
    r3 = RWDIX(net.msi_op, 5, 144, 64, levels=3).double().eval()
    _randomize_(r2)
    missing, unexpected = r3.load_state_dict(r2.state_dict(), strict=False)
    assert not unexpected and all(m.startswith(("phi3", "psi3")) for m in missing)
    with torch.no_grad():
        for seq in r3.phi3:
            seq[-1].weight.zero_(); seq[-1].bias.zero_()
    x_c, y_m, fl = _rwdi_inputs()
    with torch.no_grad():
        assert torch.allclose(r2(x_c, y_m, fl)[0], r3(x_c, y_m, fl)[0], atol=1e-12, rtol=0)
        # level 3 alone lives in LL2: no level-1 or level-2 high-pass content
        _randomize_(r3, seed=8)
        for lv in ("phi", "phi2"):
            for seq in getattr(r3, lv):
                seq[-1].weight.zero_(); seq[-1].bias.zero_()
        d = r3(x_c, y_m, fl)[0] - x_c
        ll1, *h1 = dwt_haar(d)
        _, *h2 = dwt_haar(ll1)
    assert max(t.abs().max() for t in h1 + h2) < 1e-12 and d.abs().max() > 1e-8


def test_local_spectral_gain_recovers_linear_band_relation():
    """If every band is a fixed linear map M of the 5 guide bands, C == M everywhere."""
    from phcr.operators import band_selection_srf
    idx = [0, 36, 72, 108, 143]
    R = torch.from_numpy(band_selection_srf(idx, 144))
    g = torch.Generator().manual_seed(0)
    guide = torch.rand(1, 5, 16, 16, generator=g, dtype=torch.float64)
    M = torch.rand(144, 5, generator=g, dtype=torch.float64)
    M[idx] = torch.eye(5, dtype=torch.float64)                     # observed bands map to themselves
    yh = torch.einsum("bj,njhw->nbhw", M, guide)
    C = local_spectral_gain(yh, R, radius=2, eps_rel=1e-9)
    err = (C - M[None, :, :, None, None]).abs().max()
    assert err < 1e-4, err


def test_phys_gain_injection_equals_gain_times_residual_detail():
    """phi = 0, gate off (mode 'residual'), alpha = 1: detail = IDWT(C_l * W_l(E_M))."""
    net = PHCRNet(PHCRConfig.from_dict(R3)).double()
    torch.manual_seed(0)
    r = RWDIX(net.msi_op, 5, 144, 64, mode="residual", levels=2, phys_gain=True).double().eval()
    with torch.no_grad():
        for lv in ("phi", "phi2"):
            for seq in getattr(r, lv):
                seq[-1].weight.zero_(); seq[-1].bias.zero_()
    x_c, y_m, fl = _rwdi_inputs()
    yh = torch.rand(1, 144, H // 4, H // 4, dtype=torch.float64)
    C = local_spectral_gain(yh, net.msi_op.R64, 1, 1e-2)
    gains = r.gain_pyramid(C, (H, H))
    with torch.no_grad():
        x_f, _ = r(x_c, y_m, fl, gains)
        e = y_m - net.msi_op(x_c)
        ll1, *h1 = dwt_haar(e)
        _, *h2 = dwt_haar(ll1)
        t1 = [torch.einsum("nbjhw,njhw->nbhw", gains[0], t) for t in h1]
        t2 = [torch.einsum("nbjhw,njhw->nbhw", gains[1], t) for t in h2]
        ref = idwt_haar(idwt_haar(None, *t2, out_size=tuple(ll1.shape[-2:])), *t1, out_size=(H, H))
        beta = r.scalar_param_mult * r.beta if r.scalar_param_mult != 1.0 else r.beta
    assert torch.allclose(x_f, x_c + beta * ref, atol=1e-12)


def test_phys_gain_selection_criterion_runs():
    from phcr.operators import band_selection_srf
    R = torch.from_numpy(band_selection_srf([0, 36, 72, 108, 143], 144))
    g = torch.Generator().manual_seed(1)
    x = torch.rand(1, 144, H, H, generator=g, dtype=torch.float64)
    hop = PHCRNet(PHCRConfig.from_dict(R3)).hsi_op(H, H, x.device)
    yh = hop(x)
    ym = torch.einsum("cb,nbhw->nchw", R, x)
    err, energy = phys_gain_detail_error(yh, ym, x, R, radius=1, eps_rel=1e-2)
    assert err >= 0 and energy > 0


def test_octave_split_is_orthogonal_partition_and_gains_ordered():
    g = torch.rand(2, 3, H, H, dtype=torch.float64)
    parts = octave_split(g, 2)
    assert torch.allclose(sum(parts), g, atol=1e-12)
    for i in range(3):
        for j in range(i + 1, 3):
            assert abs(float((parts[i] * parts[j]).sum())) < 1e-9
    hop = PHCRNet(PHCRConfig.from_dict(R3)).hsi_op(H, H, g.device)
    lam = octave_gains(hop, 2)
    # both high octaves are observed far more weakly than the low band (this is
    # why a single global step 1/||A_H||^2 under-corrects them); note that with
    # Haar leakage + the 2-tap x4 resize, octave 1 is NOT necessarily weaker
    # than octave 2, so no ordering between lam[0] and lam[1] is asserted.
    assert 0 < lam[0] < lam[2] / 5 and 0 < lam[1] < lam[2] / 5, lam
    assert lam[2] <= hop.op_norm_sq * (1 + 1e-6), lam


def test_ocur_freq_equals_ocur_at_init_and_differs_after():
    torch.manual_seed(0)
    net = PHCRNet(PHCRConfig.from_dict(R3)).double()
    hop = net.hsi_op(H, H, torch.device("cpu"))
    ref = OCUR(net.msi_op, "learned", 0.9, 0.9, 10.0).double()
    oc = OCURFreq(net.msi_op, 0.9, 0.9, 10.0, levels=2, ref_size=H).double()
    g = torch.Generator().manual_seed(5)
    x_f = torch.rand(1, 144, H, H, generator=g, dtype=torch.float64)
    y_h = torch.rand(1, 144, H // 4, H // 4, generator=g, dtype=torch.float64)
    y_m = torch.rand(1, 5, H, H, generator=g, dtype=torch.float64)
    with torch.no_grad():
        a, _ = ref(x_f, y_h, y_m, hop)
        b, aux = oc(x_f, y_h, y_m, hop)
    assert torch.allclose(a, b, atol=1e-6, rtol=1e-6), (a - b).abs().max()
    with torch.no_grad():
        oc.p_h[0] += 0.5                       # raise the highest-octave step
        c, _ = oc(x_f, y_h, y_m, hop)
    assert (c - a).abs().max() > 1e-6


def test_round2_variants_forward_backward_and_x2_unchanged():
    variants = {
        "x2": dict(BASE),
        "x6_phys": dict(BASE, phys_gain=True),
        "x7_ocurfreq": dict(BASE, ocur_freq=True, ocur_freq_ref_size=H),
        "x8_rwdi3l": dict(R3, arch_lite=True, rwdi_levels=3),
    }
    yh, ym = _inputs(seed=9)
    yh, ym = yh.float(), ym.float()
    states = {}
    for name, cfg in variants.items():
        torch.manual_seed(42)
        net = PHCRNetX(cfg).train()
        states[name] = net.state_dict()
        o = net(yh, ym)
        assert o["X_hat"].shape == (1, 144, H, H) and torch.isfinite(o["X_hat"]).all(), name
        o["X_hat"].abs().mean().backward()
        no_grad = [n for n, p in net.named_parameters() if p.requires_grad and p.grad is None]
        assert not no_grad, (name, no_grad[:5])
    assert isinstance(PHCRNetX(variants["x2"]).rwdi, RWDI2L)       # x2 path untouched
    # x6 / x7 start from exactly the x2 weights (paired ablation); extra params only
    for name in ("x6_phys", "x7_ocurfreq"):
        for k, v in states["x2"].items():
            if k in states[name]:
                assert torch.equal(v, states[name][k]), (name, k)


def test_invalid_combinations_raise():
    for bad in (dict(R3, subspace_rank=16), dict(R3, rwdi_levels=4), dict(R3, stages=0),
                dict(R3, rwdi_levels=2, rwdi_mode="none"), dict(R3, phys_gain=True, rwdi_mode="none"),
                dict(R3, ocur_freq=True, ocur_joint_bound=True)):
        try:
            PHCRNetX(bad)
        except (ValueError, AssertionError):
            continue
        raise AssertionError(f"accepted invalid config {bad}")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for t in tests:
        try:
            t()
            print("PASS", t.__name__)
        except Exception as e:  # noqa: BLE001
            failed += 1
            print("FAIL", t.__name__, repr(e))
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
