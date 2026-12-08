"""Haar DWT/IDWT: perfect reconstruction, orthonormality, adjointness, HF-only path."""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from phcr.wavelet import dwt_haar, idwt_haar  # noqa: E402


def test_perfect_reconstruction():
    for H, W in ((128, 128), (64, 32), (33, 47), (1, 6), (7, 1)):
        x = torch.randn(2, 5, H, W, dtype=torch.float64)
        sb = dwt_haar(x)
        assert all(t.shape == (2, 5, (H + 1) // 2, (W + 1) // 2) for t in sb)
        y = idwt_haar(*sb, out_size=(H, W))
        assert y.shape == x.shape
        assert (y - x).abs().max() < 1e-12, f"reconstruction error at {(H, W)}"


def test_orthonormal_and_adjoint():
    x = torch.randn(1, 3, 32, 48, dtype=torch.float64)
    sb = dwt_haar(x)
    assert abs(sum((t ** 2).sum() for t in sb) - (x ** 2).sum()) < 1e-9  # Parseval
    c = [torch.randn_like(t) for t in sb]
    lhs = sum((a * b).sum() for a, b in zip(sb, c))
    rhs = (x * idwt_haar(*c)).sum()
    assert abs(lhs - rhs) / abs(lhs) < 1e-12, "IDWT is not the adjoint of DWT"


def test_high_frequency_only():
    """IDWT(0, LH, HL, HH): correct size, zero LL, and HF subbands recovered."""
    x = torch.randn(2, 4, 64, 64, dtype=torch.float64)
    _, lh, hl, hh = dwt_haar(x)
    d = idwt_haar(None, lh, hl, hh, out_size=(64, 64))
    assert d.shape == x.shape
    ll2, lh2, hl2, hh2 = dwt_haar(d)
    assert ll2.abs().max() < 1e-12
    assert max((a - b).abs().max() for a, b in ((lh, lh2), (hl, hl2), (hh, hh2))) < 1e-12
    # HF-only increment has zero mean in every 2x2 block
    assert d.view(2, 4, 32, 2, 32, 2).sum((3, 5)).abs().max() < 1e-12


def test_subband_orientation():
    """LH responds to horizontal edges (variation along height), HL to vertical."""
    x = torch.zeros(1, 1, 8, 8)
    x[..., ::2, :] = 1.0  # rows alternate -> variation along height only
    _, lh, hl, hh = dwt_haar(x)
    assert lh.abs().sum() > 0 and hl.abs().sum() == 0 and hh.abs().sum() == 0
    x = x.transpose(-1, -2)
    _, lh, hl, hh = dwt_haar(x)
    assert hl.abs().sum() > 0 and lh.abs().sum() == 0


if __name__ == "__main__":
    from run_all import run_module
    sys.exit(run_module(sys.modules[__name__]))
