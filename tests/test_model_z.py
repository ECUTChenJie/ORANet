"""CPU tests for phcr/model_z.py (round 3). Run:  python tests/test_model_z.py

float64, small synthetic inputs, no Houston data. They check that
  * every z model shares x2's initial weights bit for bit and outputs exactly
    x2's result at step 0 (also with randomised shared weights);
  * every new zero-initialised layer receives a gradient at step 0, so the new
    paths start learning immediately;
  * the region decomposition is an exact orthogonal split.
"""
from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from phcr.model_x import PHCRNetX, PHCRXConfig                       # noqa: E402
from phcr.model_z import (PHCRNetZ, PHCRZConfig, count_parameters_z,  # noqa: E402
                          octave_split, region_error_decomposition, residual_energy)

R3 = dict(ihrm_msi_skip=True, sogd_alpha_init=0.9, ocur_eta_h_init=0.9,
          ocur_eta_m_init=0.9, scalar_param_mult=10.0)
X2 = dict(R3, arch_lite=True, rwdi_levels=2)
Z = {
    "z1_featpath": dict(X2, z_route=True, z_specmap=True),
    "z2_attn_learned": dict(X2, z_route=True, z_specmap=True, z_backbone="attn", z_gate="learned"),
    "z3_attn_residual": dict(X2, z_route=True, z_specmap=True, z_backbone="attn", z_gate="residual"),
    "z4_conv_residual": dict(X2, z_route=True, z_specmap=True, z_backbone="conv", z_gate="residual"),
}
H = 64
KEYS = ("X_hat", "X_f", "X_c", "X_up")


def _inputs(seed=0, n=1):
    g = torch.Generator().manual_seed(seed)
    yh = torch.rand(n, 144, H // 4, H // 4, generator=g, dtype=torch.float64) * 255
    ym = torch.rand(n, 5, H, H, generator=g, dtype=torch.float64) * 255
    return yh, ym


def _randomize_(model, seed=1, std=0.05, only=None):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if only is None or only(name):
                p.add_(torch.randn(p.shape, generator=g, dtype=p.dtype) * std)


def _x2(seed=0):
    torch.manual_seed(seed)
    return PHCRNetX(PHCRXConfig.from_dict(X2)).double()


def _z(name, seed=0):
    torch.manual_seed(seed)
    return PHCRNetZ(PHCRZConfig.from_dict(Z[name])).double()


def test_shared_initial_weights_equal_x2():
    ref = _x2().state_dict()
    for name in Z:
        sd = _z(name).state_dict()
        for k, v in ref.items():
            assert k in sd, (name, k)
            assert torch.equal(sd[k], v), (name, k)
        # the RNG stream after construction is also unchanged
        torch.manual_seed(0); PHCRNetX(PHCRXConfig.from_dict(X2)); a = torch.rand(3)
        torch.manual_seed(0); PHCRNetZ(PHCRZConfig.from_dict(Z[name])); b = torch.rand(3)
        assert torch.equal(a, b), name


def test_step0_output_equals_x2():
    yh, ym = _inputs()
    for randomize in (False, True):
        ref = _x2().eval()
        if randomize:
            _randomize_(ref)
        with torch.no_grad():
            a = ref(yh, ym)
        for name in Z:
            z = _z(name).eval()
            missing, unexpected = z.load_state_dict(ref.state_dict(), strict=False)
            assert not unexpected, unexpected
            with torch.no_grad():
                b = z(yh, ym)
            for k in KEYS:
                assert torch.equal(a[k], b[k]), (name, randomize, k)


def test_new_zero_layers_get_gradient_at_step0():
    yh, ym = _inputs()
    x2_keys = set(_x2().state_dict())
    for name in Z:
        z = _z(name).train()
        out = z(yh, ym)
        (out["X_hat"] - 100.0).abs().mean().backward()
        new = [(n, p) for n, p in z.named_parameters() if n not in x2_keys]
        assert new, name
        # zero-initialised last layers of every new branch must already have a gradient
        must = [n for n, _ in new if n.endswith((
            "hsi_inject.weight", "map_net.0.2.weight", "map_net.1.2.weight", "psi_f1z.0.weight",
            "msi_blocks.0.mixer.attn.proj.weight", "msi_blocks.0.mixer.pw2.weight",
            "fuse1.mix.proj.weight", "fuse2.mix.proj.weight", "fuse1.mix.pw2.weight", "fuse2.mix.pw2.weight"))]
        assert must, name
        grads = dict(z.named_parameters())
        for n in must:
            g = grads[n].grad
            assert g is not None and g.abs().sum() > 0, (name, n)


def test_all_parameters_train_once_new_branches_are_active():
    yh, ym = _inputs()
    for name in Z:
        z = _z(name).train()
        _randomize_(z, seed=3)
        out = z(yh, ym)
        (out["X_hat"] - 100.0).abs().mean().backward()
        dead = [n for n, p in z.named_parameters() if p.grad is None or p.grad.abs().sum() == 0]
        assert not dead, (name, dead)
        assert all(torch.isfinite(out[k]).all() for k in KEYS)
        with torch.no_grad():
            ref = _x2().eval()
            assert not torch.equal(z.eval()(yh, ym)["X_hat"], ref(yh, ym)["X_hat"]), name


def test_specmap_is_a_per_pixel_low_rank_spectral_matrix():
    z = _z("z1_featpath").eval()
    rw = z.rwdi
    g = torch.Generator().manual_seed(5)
    r, b = rw.z_rank, rw.z_b
    A = torch.randn(2, r * b, 8, 8, generator=g, dtype=torch.float64)
    e = torch.randn(2, b, 8, 8, generator=g, dtype=torch.float64)
    with torch.no_grad():
        got = rw._mapped(A, e)
        K = torch.einsum("Br,nrbhw->nBbhw", rw.map_U.weight[:, :, 0, 0], A.view(2, r, b, 8, 8))
        want = torch.einsum("nBbhw,nbhw->nBhw", K, e)
    assert torch.allclose(got, want, rtol=1e-12, atol=1e-12)


def test_residual_gate_uses_only_the_residual():
    z = _z("z3_attn_residual").eval()
    _randomize_(z, seed=4)
    g = torch.Generator().manual_seed(6)
    fq = torch.randn(1, 64, 16, 16, generator=g, dtype=torch.float64)
    fkv = torch.randn(1, 64, 16, 16, generator=g, dtype=torch.float64)
    rho = torch.rand(1, 15, 16, 16, generator=g, dtype=torch.float64)
    f = z.fuse2
    with torch.no_grad():
        g1 = torch.sigmoid(f.gate(rho))
        out, _ = f(fq, fkv, rho)
        assert torch.allclose(out, fq + g1 * f.mix(fq, fkv), rtol=1e-12, atol=1e-12)
        r1, r2 = residual_energy(torch.randn(1, 5, 64, 64, generator=g, dtype=torch.float64))
    assert r1.shape == (1, 15, 32, 32) and r2.shape == (1, 15, 16, 16)
    assert torch.allclose(r2.pow(2).mean((2, 3)), torch.ones(1, 15, dtype=torch.float64))


def test_region_decomposition_is_exact():
    z = _z("z1_featpath")
    P = z.msi_op.P_obs64
    g = torch.Generator().manual_seed(7)
    x = torch.randn(2, 144, 32, 32, generator=g, dtype=torch.float64)
    gt = torch.randn(2, 144, 32, 32, generator=g, dtype=torch.float64)
    d = region_error_decomposition(x, gt, P)
    assert abs(d["split_check"]) < 1e-9 * d["total"]
    assert abs(sum(d["cells"].values()) - d["total"]) < 1e-9 * d["total"]
    # an error that is high-frequency AND in the SRF null space is entirely R3
    noise = torch.randn(1, 144, 32, 32, generator=g, dtype=torch.float64)
    hi = sum(octave_split(noise, 2)[:2])
    null = hi - torch.einsum("cb,nbhw->nchw", P, hi)
    d3 = region_error_decomposition(null, torch.zeros_like(null), P)
    assert d3["R3_frac"] > 1 - 1e-10
    # a band-selection SRF observes exactly the 5 selected bands
    assert abs(float(torch.trace(P)) - 5) < 1e-10


def test_param_counts_and_capacity_control():
    counts = {"x2": sum(p.numel() for p in _x2().parameters())}
    for name in Z:
        z = _z(name)
        counts[name] = count_parameters_z(z)["total"]
    print("param counts:", counts)
    assert counts["x2"] < counts["z1_featpath"] < counts["z2_attn_learned"]
    rel = abs(counts["z4_conv_residual"] - counts["z3_attn_residual"]) / counts["z3_attn_residual"]
    assert rel < 0.03, rel


def test_invalid_combinations_raise():
    bad = [dict(R3, z_route=True),                                       # not lite
           dict(X2, rwdi_levels=3, z_route=True),
           dict(X2, z_backbone="transformer"),
           dict(X2, z_gate="both"),
           dict(X2, phys_gain=True)]
    for cfg in bad:
        try:
            PHCRNetZ(PHCRZConfig.from_dict(cfg))
        except ValueError:
            continue
        raise AssertionError(f"accepted invalid config {cfg}")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok", t.__name__)
    print(f"{len(tests)} tests passed")
