"""One-level orthonormal 2-D Haar DWT / IDWT (pure reshaping, no conv kernels).

For each 2x2 block [[a, b], [c, d]] (rows = height, cols = width):
    LL = (a + b + c + d) / 2
    LH = (a + b - c - d) / 2   low-pass along width, high-pass along height
                               (horizontal edges; pywt "cH" semantics)
    HL = (a - b + c - d) / 2   high-pass along width, low-pass along height
                               (vertical edges; pywt "cV" semantics)
    HH = (a - b - c + d) / 2   diagonal
The 4x4 block transform is orthogonal and symmetric, so IDWT == DWT^T == DWT^{-1}.

Odd sizes: the input is padded by one row/column (reflect, or replicate when the
size is 1) before the transform; ``idwt`` crops back to ``out_size``.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

SUBBANDS = ("LL", "LH", "HL", "HH")


def _pad_even(x: torch.Tensor) -> torch.Tensor:
    H, W = x.shape[-2:]
    ph, pw = H % 2, W % 2
    if ph == 0 and pw == 0:
        return x
    mode = "reflect" if min(H, W) > 1 else "replicate"
    return F.pad(x, (0, pw, 0, ph), mode=mode)


def dwt_haar(x: torch.Tensor):
    """x: [N, C, H, W] -> (LL, LH, HL, HH), each [N, C, ceil(H/2), ceil(W/2)]."""
    x = _pad_even(x)
    a = x[..., 0::2, 0::2]
    b = x[..., 0::2, 1::2]
    c = x[..., 1::2, 0::2]
    d = x[..., 1::2, 1::2]
    ll = (a + b + c + d) * 0.5
    lh = (a + b - c - d) * 0.5
    hl = (a - b + c - d) * 0.5
    hh = (a - b - c + d) * 0.5
    return ll, lh, hl, hh


def idwt_haar(ll, lh, hl, hh, out_size: tuple[int, int] | None = None) -> torch.Tensor:
    """Inverse of :func:`dwt_haar`. Any subband may be ``None`` (treated as zero)."""
    ref = next(t for t in (ll, lh, hl, hh) if t is not None)
    z = torch.zeros_like(ref)
    ll, lh, hl, hh = [z if t is None else t for t in (ll, lh, hl, hh)]
    a = (ll + lh + hl + hh) * 0.5
    b = (ll + lh - hl - hh) * 0.5
    c = (ll - lh + hl - hh) * 0.5
    d = (ll - lh - hl + hh) * 0.5
    N, C, h, w = ll.shape
    out = torch.stack((a, b, c, d), dim=-1).view(N, C, h, w, 2, 2)
    out = out.permute(0, 1, 2, 4, 3, 5).reshape(N, C, 2 * h, 2 * w)
    if out_size is not None:
        out = out[..., : out_size[0], : out_size[1]]
    return out


def high_bands(x: torch.Tensor):
    """(LH, HL, HH) of a one-level Haar DWT."""
    _, lh, hl, hh = dwt_haar(x)
    return lh, hl, hh
