"""PHCR-Net-X: R3 backbone with optional structural changes, one switch each.

This file only ADDS code. ``PHCRNet`` (R3) in ``model.py`` is untouched, and
``PHCRNetX`` with every new switch at its default reproduces R3 exactly
(see tests/test_model_x.py::test_default_equals_r3).

Switches (all default = R3 behaviour):
  arch_lite             : drop SOGD and GSM, LSCI -> 'concat'; a plain conv
                          encoder on X_up replaces SOGD.
  rwdi_levels  (1|2)    : 2 = two-level Haar RWDI (both octaves of x4).
  stages       (1|2|..) : unrolled RWDI -> OCUR stages with SHARED weights;
                          each stage recomputes the MSI residual.
  spectral_attn_blocks  : number of spectral-wise (channel) self-attention
                          blocks on the HSI feature F_0 (Restormer/MST style).
  subspace_rank (0|r)   : per-image spectral basis E (top-r eigenvectors of
                          Y_H Y_H^T): encoder input = E^T X_up, and IHRM gets an
                          extra low-rank head E * dZ. Requires arch_lite.
  --- round 2 (x6-x8) ---
  rwdi_levels  (3)      : three-level RWDI (ablation of octave matching).
  phys_gain             : observation-derived local spectral injection gain.
                          C (B x b per LR pixel) = local ridge regression of
                          Y_H on R*Y_H; each RWDI branch injects
                          gate * ( phi(E) + alpha_l * C_l E ).
  ocur_freq             : per-octave HSI step sizes in OCUR (Haar split of
                          A_H^*(r_H)); identical to OCUR at initialisation.
  --- round 4 (x8) ---
  scale != 4            : RWDIX is used for every level count (1..log2(s)+1,
                          at most 4); x4 code paths are unchanged.
  With rwdi_levels=2 and phys_gain=False the x2 class RWDI2L is used
  unchanged, so x2 is reproduced bit for bit.

Tensor sizes for Houston: B=144, b=5, H=W=128, s=4, C=64, h=w=32.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import PHCRConfig, PHCRNet
from .modules import (DWFFN, IHRM, RWDI, LayerNorm2d, conv_encoder,
                      upsample2x_bilinear)
from .operators import HSIOperator
from .wavelet import dwt_haar, idwt_haar


# --------------------------------------------------------------------------- #
# config
# --------------------------------------------------------------------------- #
@dataclass
class PHCRXConfig(PHCRConfig):
    arch_lite: bool = False
    rwdi_levels: int = 1
    stages: int = 1
    spectral_attn_blocks: int = 0
    spectral_attn_heads: int = 4
    subspace_rank: int = 0
    # round 2
    phys_gain: bool = False
    phys_gain_radius: int = 1
    phys_gain_eps_rel: float = 1e-2
    ocur_freq: bool = False
    ocur_freq_ref_size: int = 128


# --------------------------------------------------------------------------- #
# improvement 3: spectral-wise (channel) self-attention block
# --------------------------------------------------------------------------- #
class SpectralAttention(nn.Module):
    """Channel ("transposed") self-attention + depth-wise FFN.

    Tokens are feature channels; the attention map is (C/h x C/h) per head, so
    the cost is linear in the number of pixels. Both residual branches are
    scaled by layer-scale parameters initialised to 0, so the block is the
    identity at step 0 (the network starts exactly as without the block).
    """

    def __init__(self, C: int, heads: int = 4, ffn_expand: int = 2):
        super().__init__()
        assert C % heads == 0
        self.heads = heads
        self.norm1 = LayerNorm2d(C)
        self.qkv = nn.Conv2d(C, 3 * C, 1)
        self.qkv_dw = nn.Conv2d(3 * C, 3 * C, 3, padding=1, groups=3 * C)
        self.temperature = nn.Parameter(torch.ones(heads, 1, 1))
        self.proj = nn.Conv2d(C, C, 1)
        self.norm2 = LayerNorm2d(C)
        self.ffn = DWFFN(C, ffn_expand)
        self.gamma1 = nn.Parameter(torch.zeros(1))
        self.gamma2 = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        N, C, H, W = x.shape
        q, k, v = self.qkv_dw(self.qkv(self.norm1(x))).chunk(3, dim=1)
        hd = C // self.heads
        q = F.normalize(q.reshape(N, self.heads, hd, H * W), dim=-1)
        k = F.normalize(k.reshape(N, self.heads, hd, H * W), dim=-1)
        v = v.reshape(N, self.heads, hd, H * W)
        attn = (q @ k.transpose(-2, -1)) * self.temperature        # [N, h, hd, hd]
        out = (attn.softmax(-1) @ v).reshape(N, C, H, W)
        x = x + self.gamma1 * self.proj(out)
        x = x + self.gamma2 * self.ffn(self.norm2(x))
        return x


# --------------------------------------------------------------------------- #
# improvement 1: two-level residual-guided wavelet detail injection
# --------------------------------------------------------------------------- #
class RWDI2L(RWDI):
    """Two-level RWDI. Level 1 (H/2) re-uses the R3 RWDI parameters (phi,
    psi_f, psi_e, psi_out, beta) with identical code; level 2 (H/4) has its
    own branch (phi2, psi2_*), whose last layer starts near zero.

        E_M = Y_M - R X_c
        (LL1, LH1, HL1, HH1) = DWT(E_M);   (LL2, LH2, HL2, HH2) = DWT(LL1)
        T1_s = G1_s * phi_s(E1_s),  T2_s = G2_s * phi2_s(E2_s)
        D    = IDWT( IDWT(0, T2_LH, T2_HL, T2_HH),  T1_LH, T1_HL, T1_HH )
        X_f  = X_c + beta * D
    LL2 (lowest frequencies of the residual) is left to OCUR, as LL1 was in R3.
    If every phi2 output is zero, D equals the R3 one-level detail exactly.
    """

    def __init__(self, msi_op, b: int, B: int, C: int, mode: str = "residual_gate",
                 hidden: int = 32, beta_init: float = 1.0, out_init_std: float = 1e-5,
                 scalar_param_mult: float = 1.0, capture_maps: bool = False):
        super().__init__(msi_op, b, B, C, mode, hidden, beta_init, out_init_std,
                         scalar_param_mult, capture_maps)
        if mode == "direct":
            raise ValueError("RWDI2L is defined on the observation residual only")
        self.phi2 = nn.ModuleList([nn.Sequential(nn.Conv2d(b, hidden, 3, padding=1), nn.GELU(),
                                                 nn.Conv2d(hidden, B, 1)) for _ in range(3)])
        for seq in self.phi2:
            nn.init.normal_(seq[-1].weight, std=out_init_std)
            nn.init.zeros_(seq[-1].bias)
        if self.use_gate:
            self.psi2_f = nn.ModuleList([nn.Conv2d(C, hidden, 1) for _ in range(3)])
            self.psi2_e = nn.ModuleList([nn.Conv2d(b, hidden, 1, bias=False) for _ in range(3)])
            self.psi2_out = nn.ModuleList([nn.Conv2d(hidden, B, 3, padding=1) for _ in range(3)])

    def _branch(self, e, fl, phi, psi_f, psi_e, psi_out):
        t = phi(e)
        if not self.use_gate:
            return t
        size = e.shape[-2:]
        f = psi_f(fl)
        if f.shape[-2:] != size:
            if (2 * f.shape[-2], 2 * f.shape[-1]) == tuple(size):
                f = upsample2x_bilinear(f)          # deterministic backward (as R3)
            else:
                f = F.interpolate(f, size=size, mode="bilinear", align_corners=False)
        g = torch.sigmoid(psi_out(F.gelu(f + psi_e(e))))
        return g * t

    def forward(self, x_c, y_m, fl):
        H, W = x_c.shape[-2:]
        src = y_m - self.msi_op(x_c)
        ll1, lh1, hl1, hh1 = dwt_haar(src)
        _, lh2, hl2, hh2 = dwt_haar(ll1)
        t1, t2 = [], []
        for i, e in enumerate((lh1, hl1, hh1)):
            t1.append(self._branch(e, fl, self.phi[i],
                                   self.psi_f[i] if self.use_gate else None,
                                   self.psi_e[i] if self.use_gate else None,
                                   self.psi_out[i] if self.use_gate else None))
        for i, e in enumerate((lh2, hl2, hh2)):
            t2.append(self._branch(e, fl, self.phi2[i],
                                   self.psi2_f[i] if self.use_gate else None,
                                   self.psi2_e[i] if self.use_gate else None,
                                   self.psi2_out[i] if self.use_gate else None))
        d_ll1 = idwt_haar(None, *t2, out_size=tuple(ll1.shape[-2:]))
        detail = idwt_haar(d_ll1, *t1, out_size=(H, W))
        beta = self.beta if self.scalar_param_mult == 1.0 else self.scalar_param_mult * self.beta
        x_f = x_c + beta * detail
        aux = {"beta": beta.detach()}
        if not self.training:
            aux["rwdi_increment_mean_abs"] = (beta * detail).detach().abs().mean()
            aux["rwdi_l2_share"] = ((beta * idwt_haar(d_ll1, None, None, None, out_size=(H, W))).detach().abs().mean()
                                    / (beta * detail).detach().abs().mean().clamp_min(1e-12))
        return x_f, aux


# --------------------------------------------------------------------------- #
# improvement 4: per-image spectral subspace
# --------------------------------------------------------------------------- #
@torch.no_grad()
def spectral_basis(yh: torch.Tensor, r: int):
    """Top-r eigenvectors of the (uncentred) band Gram matrix Y_H Y_H^T.

    yh: [N, B, h, w] (normalised units). Returns E [N, B, r] with orthonormal
    columns (sign fixed: largest-|.| entry of each column is positive) and the
    captured energy fraction [N]. The 144x144 eigen-decomposition runs on CPU
    in float64 (small, deterministic); nothing here receives gradients.
    """
    N, B = yh.shape[:2]
    Y = yh.detach().reshape(N, B, -1).double().cpu()
    G = Y @ Y.transpose(1, 2)
    evals, evecs = torch.linalg.eigh(G)                  # ascending
    evals, evecs = evals.flip(-1), evecs.flip(-1)
    E = evecs[..., :r]
    idx = E.abs().argmax(1, keepdim=True)
    sign = torch.sign(torch.gather(E, 1, idx))
    sign[sign == 0] = 1
    E = E * sign
    energy = evals[..., :r].clamp_min(0).sum(-1) / evals.clamp_min(0).sum(-1).clamp_min(1e-30)
    return E.to(device=yh.device, dtype=yh.dtype), energy.to(yh.device)


class IHRMSub(IHRM):
    """IHRM with an extra low-rank output head:
        Delta X_c = Conv^{C_r->B}(trunk) + E * Conv^{C_r->r}(trunk)
    The extra head starts near zero (std 1e-5), like the R3 output conv.
    """

    def __init__(self, C: int, B: int, scale: int, rank: int, c_r: int | None = None,
                 upsample: str = "pixelshuffle", gn_groups: int = 8, out_init_std: float = 1e-5,
                 msi_skip: bool = False):
        super().__init__(C, B, scale, c_r, upsample, gn_groups, out_init_std, msi_skip)
        c_r = c_r or C
        self.out_sub = nn.Conv2d(c_r, rank, 3, padding=1)
        nn.init.normal_(self.out_sub.weight, std=out_init_std)
        nn.init.zeros_(self.out_sub.bias)

    def _trunk(self, fl, skips=None):
        if not self.msi_skip:
            return self.up(fl)
        if skips is None or len(skips) != len(self.stage_ends) + 1:
            raise ValueError("MSI skip pyramid is required")
        x, start = fl, 0
        for i, end in enumerate(self.stage_ends):
            for j in range(start, end):
                x = self.up[j](x)
            x = x + self.skip_proj[i](skips[-2 - i])
            start = end
        return x

    def forward(self, fl, skips=None, E=None):
        x = self._trunk(fl, skips)
        out = self.out(x)
        if E is not None:
            out = out + torch.einsum("nbr,nrhw->nbhw", E, self.out_sub(x))
        return out


# --------------------------------------------------------------------------- #
# round 2 helpers
# --------------------------------------------------------------------------- #
def _resize_like(t: torch.Tensor, size) -> torch.Tensor:
    """Resize [N, K, h, w] to `size` with deterministic ops for power-of-two
    ratios (repeated x2 bilinear / 2x2 mean; a single step for x2 / x0.5, as
    before). Other ratios fall back to bilinear interpolation."""
    h, w = t.shape[-2:]
    size = tuple(int(v) for v in size)
    if (h, w) == size:
        return t
    for _ in range(6):                       # up to 64x
        h, w = t.shape[-2:]
        if (h, w) == size:
            return t
        if size[0] >= 2 * h and size[1] >= 2 * w and size[0] % (2 * h) == 0 and size[1] % (2 * w) == 0 \
                and size[0] // h == size[1] // w:
            t = upsample2x_bilinear(t)
        elif h >= 2 * size[0] and w >= 2 * size[1] and h % (2 * size[0]) == 0 and w % (2 * size[1]) == 0 \
                and h // size[0] == w // size[1]:
            N, K = t.shape[:2]
            t = t.reshape(N, K, h // 2, 2, w // 2, 2).mean((3, 5))
        else:
            break
    if tuple(t.shape[-2:]) == size:
        return t
    return F.interpolate(t, size=size, mode="bilinear", align_corners=False)


def _box(t: torch.Tensor, r: int) -> torch.Tensor:
    """(2r+1)^2 mean filter with reflect padding; t: [N, K, h, w]."""
    if r <= 0:
        return t
    return F.avg_pool2d(F.pad(t, (r, r, r, r), mode="reflect"), 2 * r + 1, stride=1)


# --------------------------------------------------------------------------- #
# round 2, innovation: observation-derived local spectral injection gain
# --------------------------------------------------------------------------- #
@torch.no_grad()
def local_spectral_gain(yh: torch.Tensor, R: torch.Tensor, radius: int = 1, eps_rel: float = 1e-2):
    """Local ridge regression of every HSI band on the observed bands, at LR.

    yh: [N, B, h, w] normalised LR-HSI;  R: [b, B] SRF.
    Guide G = R Y_H  ([N, b, h, w]); for every LR pixel p, in a (2r+1)^2 window:
        C(p) = S_TG (S_GG + eps I)^-1        (B x b),   T = Y_H
    eps = eps_rel * (mean over the image of tr(S_GG)/b), so eps_rel is unit-free.
    The coefficients are then box-averaged once more (guided-filter style).
    C(p) is the local linear map 'detail of observed bands -> detail of all
    bands'; it depends on the local endmember composition and is estimated from
    the observations only (no ground truth, no learnable parameters).
    Computed on CPU in float64 (1k tiny systems per image; deterministic).
    Returns C: [N, B, b, h, w] on yh's device/dtype.
    """
    Y = yh.detach().double().cpu()
    Rm = R.detach().double().cpu()
    N, B, h, w = Y.shape
    b = Rm.shape[0]
    G = torch.einsum("cb,nbhw->nchw", Rm, Y)
    muG, muT = _box(G, radius), _box(Y, radius)
    GG = (G[:, :, None] * G[:, None]).reshape(N, b * b, h, w)
    S_GG = (_box(GG, radius).reshape(N, b, b, h, w) - muG[:, :, None] * muG[:, None])
    TG = (Y[:, :, None] * G[:, None]).reshape(N, B * b, h, w)
    S_TG = (_box(TG, radius).reshape(N, B, b, h, w) - muT[:, :, None] * muG[:, None])
    tr = torch.diagonal(S_GG, dim1=1, dim2=2).sum(-1) / b            # [N, h, w]
    eps = (eps_rel * tr.mean((1, 2))).clamp_min(1e-12)               # [N]
    A = S_GG.permute(0, 3, 4, 1, 2) + eps[:, None, None, None, None] * torch.eye(b, dtype=Y.dtype)
    Bt = S_TG.permute(0, 3, 4, 2, 1)                                  # [N, h, w, b, B]
    Ct = torch.linalg.solve(A, Bt)                                    # A symmetric -> C^T
    C = Ct.permute(0, 4, 3, 1, 2).contiguous()                        # [N, B, b, h, w]
    C = _box(C.reshape(N, B * b, h, w), radius).reshape(N, B, b, h, w)
    return C.to(device=yh.device, dtype=yh.dtype)


@torch.no_grad()
def phys_gain_detail_error(yh, ym, x_gt, R, radius: int, eps_rel: float, levels: int = 2):
    """Training-crop selection criterion for (radius, eps_rel), no network involved.

    Predicts the Haar high bands of the HR target from those of Y_M through the
    local gain (pred_l = C_l * W_l(Y_M)) and returns
        (sum_l MSE(pred_l, W_l(X)),  sum_l mean(W_l(X)^2))
    for levels 1..`levels`. All inputs normalised; x_gt only from TRAINING crops.
    """
    C = local_spectral_gain(yh, R, radius, eps_rel)
    N, B, b, h, w = C.shape
    err, energy = 0.0, 0.0
    a_m, a_x = ym, x_gt
    for _ in range(levels):
        ll_m, *hm = dwt_haar(a_m)
        ll_x, *hx = dwt_haar(a_x)
        Cl = _resize_like(C.reshape(N, B * b, h, w), hm[0].shape[-2:]).reshape(N, B, b, *hm[0].shape[-2:])
        for em, ex in zip(hm, hx):
            pred = torch.einsum("nbjhw,njhw->nbhw", Cl, em)
            err += float(((pred - ex) ** 2).mean())
            energy += float((ex ** 2).mean())
        a_m, a_x = ll_m, ll_x
    return err, energy


class RWDIX(RWDI):
    """Generalised RWDI: 1-4 Haar levels, optional physical gain path.

    Parameter creation order for levels=2 is identical to RWDI2L (same RNG
    stream), and with phys_gain=False the forward pass equals RWDI2L exactly.
    Level l branch:  T_l,s = G_l,s * ( phi_l,s(E_l,s) + alpha_l * C_l E_l,s )
    D = IDWT(... IDWT(IDWT(0, T_L), T_{L-1}) ..., T_1);  X_f = X_c + beta * D
    """

    def __init__(self, msi_op, b: int, B: int, C: int, mode: str = "residual_gate",
                 hidden: int = 32, beta_init: float = 1.0, out_init_std: float = 1e-5,
                 scalar_param_mult: float = 1.0, levels: int = 2, phys_gain: bool = False):
        super().__init__(msi_op, b, B, C, mode, hidden, beta_init, out_init_std,
                         scalar_param_mult, False)
        if mode == "direct":
            raise ValueError("RWDIX is defined on the observation residual only")
        if levels not in (1, 2, 3, 4):
            raise ValueError("levels must be 1, 2, 3 or 4")
        self.levels, self.phys = levels, phys_gain
        for lv in range(2, levels + 1):          # same creation order as RWDI2L for lv=2
            phi = nn.ModuleList([nn.Sequential(nn.Conv2d(b, hidden, 3, padding=1), nn.GELU(),
                                               nn.Conv2d(hidden, B, 1)) for _ in range(3)])
            for seq in phi:
                nn.init.normal_(seq[-1].weight, std=out_init_std)
                nn.init.zeros_(seq[-1].bias)
            setattr(self, f"phi{lv}", phi)
            if self.use_gate:
                setattr(self, f"psi{lv}_f", nn.ModuleList([nn.Conv2d(C, hidden, 1) for _ in range(3)]))
                setattr(self, f"psi{lv}_e", nn.ModuleList([nn.Conv2d(b, hidden, 1, bias=False) for _ in range(3)]))
                setattr(self, f"psi{lv}_out", nn.ModuleList([nn.Conv2d(hidden, B, 3, padding=1) for _ in range(3)]))
        self.phys_alpha = nn.Parameter(torch.ones(levels)) if phys_gain else None

    def _mods(self, lv: int, i: int):
        sfx = "" if lv == 1 else str(lv)
        phi = getattr(self, f"phi{sfx}")[i]
        if not self.use_gate:
            return phi, None, None, None
        return (phi, getattr(self, f"psi{sfx}_f" if lv > 1 else "psi_f")[i],
                getattr(self, f"psi{sfx}_e" if lv > 1 else "psi_e")[i],
                getattr(self, f"psi{sfx}_out" if lv > 1 else "psi_out")[i])

    def gain_pyramid(self, C: torch.Tensor, hr_size):
        """C [N,B,b,h,w] -> list (one per level) of gains at the subband resolutions."""
        N, B, b, h, w = C.shape
        flat = C.reshape(N, B * b, h, w)
        out, (H, W) = [], hr_size
        for lv in range(1, self.levels + 1):
            size = (-(-H // 2 ** lv), -(-W // 2 ** lv))
            out.append(_resize_like(flat, size).reshape(N, B, b, *size))
        return out

    def _branch(self, e, fl, mods, gain=None, alpha=None):
        phi, psi_f, psi_e, psi_out = mods
        t = phi(e)
        if gain is not None:
            t = t + alpha * torch.einsum("nbjhw,njhw->nbhw", gain, e)
        if psi_f is None:
            return t
        f = _resize_like(psi_f(fl), e.shape[-2:])
        g = torch.sigmoid(psi_out(F.gelu(f + psi_e(e))))
        return g * t

    def forward(self, x_c, y_m, fl, gains=None):
        if self.phys and gains is None:
            raise ValueError("phys_gain=True requires the gain pyramid")
        H, W = x_c.shape[-2:]
        a = y_m - self.msi_op(x_c)
        lls, ts = [], []
        for lv in range(1, self.levels + 1):
            ll, lh, hl, hh = dwt_haar(a)
            t = []
            for i, e in enumerate((lh, hl, hh)):
                gain = gains[lv - 1] if self.phys else None
                alpha = self.phys_alpha[lv - 1] if self.phys else None
                t.append(self._branch(e, fl, self._mods(lv, i), gain, alpha))
            lls.append(ll)
            ts.append(t)
            a = ll
        d = None
        for lv in range(self.levels, 0, -1):
            size = (H, W) if lv == 1 else tuple(lls[lv - 2].shape[-2:])
            d = idwt_haar(d, *ts[lv - 1], out_size=size)
        beta = self.beta if self.scalar_param_mult == 1.0 else self.scalar_param_mult * self.beta
        aux = {"beta": beta.detach()}
        if self.phys:
            aux["phys_alpha"] = self.phys_alpha.detach()
        if not self.training:
            aux["rwdi_increment_mean_abs"] = (beta * d).detach().abs().mean()
            # share of each level in |D| (each level's detail lifted to HR alone)
            tot = d.detach().abs().mean().clamp_min(1e-12)
            for lv in range(1, self.levels + 1):
                part = None
                for k in range(lv, 0, -1):             # levels above lv contribute nothing
                    size = (H, W) if k == 1 else tuple(lls[k - 2].shape[-2:])
                    coeffs = ts[k - 1] if k == lv else (None, None, None)
                    part = idwt_haar(part, *coeffs, out_size=size)
                aux[f"rwdi_l{lv}_share"] = part.detach().abs().mean() / tot
        return x_c + beta * d, aux


# --------------------------------------------------------------------------- #
# round 2, option: per-octave HSI step sizes in OCUR
# --------------------------------------------------------------------------- #
def octave_split(g: torch.Tensor, levels: int = 2):
    """Orthogonal Haar split g = sum(parts): [high_1, ..., high_L, low_L]."""
    H, W = g.shape[-2:]
    parts, lls, a = [], [], g
    for _ in range(levels):
        ll, lh, hl, hh = dwt_haar(a)
        lls.append((a.shape[-2:], ll, (lh, hl, hh)))
        a = ll
    def lift(t, from_lv):          # bring a level-`from_lv` approximation back to HR
        for lv in range(from_lv, 0, -1):
            t = idwt_haar(t, None, None, None, out_size=tuple(lls[lv - 1][0]))
        return t
    for lv in range(1, levels + 1):
        size, _, highs = lls[lv - 1]
        comp = idwt_haar(None, *highs, out_size=tuple(size))
        parts.append(lift(comp, lv - 1) if lv > 1 else comp)
    parts.append(lift(lls[-1][1], levels))
    return parts


@torch.no_grad()
def octave_gains(hsi_op: HSIOperator, levels: int = 2, iters: int = 300):
    """lambda_l = ||A_H P_l||^2 for each part of octave_split (power iteration, float64)."""
    H, W = hsi_op.hr_size
    gen = torch.Generator().manual_seed(0)
    out = []
    for l in range(levels + 1):
        v = torch.randn(1, 1, H, W, generator=gen, dtype=torch.float64).to(hsi_op.My64.device)
        P = lambda x: octave_split(x, levels)[l]  # noqa: E731
        v = P(v)
        for _ in range(iters):
            v = P(hsi_op.adjoint(hsi_op(P(v))))
            v = v / v.norm().clamp_min(1e-300)
        out.append(float(hsi_op(P(v)).pow(2).sum()))
    return out


class OCURFreq(nn.Module):
    """OCUR with one HSI step per octave of the HSI gradient A_H^*(r_H):

        X_hat = X_f + sum_l eta_l P_l A_H^*(Y_H - A_H X_f) + eta_M R^T (Y_M - R X_f)
        eta_l = ratio_l / lambda_l,  ratio_l = sigmoid(mult * p_l) in (0, 1),
        lambda_l = ||A_H P_l||^2  (each octave step is bounded by its own gain).
    Initialisation: eta_l = eta_H_init / ||A_H||^2 for every l, i.e. exactly the
    R3 OCUR step (the parts sum to the identity). Training can then raise the
    steps of weakly observed (high) octaves above the global bound 1/||A_H||^2,
    which the R3 step ratio (0.996 in every run) shows to be binding.
    """

    def __init__(self, msi_op, eta_h_init: float, eta_m_init: float, scalar_param_mult: float = 1.0,
                 levels: int = 2, ref_size: int = 128, scale: int = 4, ksize: int = 7, sigma: float = 2.0):
        super().__init__()
        from .modules import BoundedStep
        self.msi_op, self.levels, self.mult = msi_op, levels, float(scalar_param_mult)
        ref = HSIOperator((ref_size, ref_size), scale, ksize, sigma)
        lam = octave_gains(ref, levels)
        p = []
        for lam_l in lam:
            ratio = min(max(eta_h_init * lam_l / ref.op_norm_sq, 1e-12), 1 - 1e-7)
            p.append(math.log(ratio / (1 - ratio)) / self.mult)
        self.p_h = nn.Parameter(torch.tensor(p, dtype=torch.float32))
        self.eta_m = BoundedStep(1.0, eta_m_init, True, scalar_param_mult)
        self._lam = {}

    def lam(self, hsi_op: HSIOperator, device):
        key = (hsi_op.hr_size, str(device))
        if key not in self._lam:
            self._lam[key] = torch.tensor(octave_gains(hsi_op, self.levels), dtype=torch.float64, device=device)
        return self._lam[key]

    def forward(self, x_f, y_h, y_m, hsi_op: HSIOperator):
        r_h = y_h - hsi_op(x_f)
        r_m = y_m - self.msi_op(x_f)
        lam = self.lam(hsi_op, x_f.device)
        ratio = torch.sigmoid(self.mult * self.p_h)
        eta = ratio / lam.to(ratio.dtype)
        parts = octave_split(hsi_op.adjoint(r_h), self.levels)
        upd = sum(eta[l] * parts[l] for l in range(len(parts)))
        em = self.eta_m() / self.msi_op.op_norm_sq
        x_hat = x_f + upd + em * self.msi_op.adjoint(r_m)
        aux = {f"eta_H_oct{l}": eta[l].detach() for l in range(len(parts))}
        aux.update({f"eta_H_oct{l}_ratio": ratio[l].detach() for l in range(len(parts))})
        aux.update({"eta_M": em.detach(), "eta_M_ratio": self.eta_m().detach()})
        return x_hat, aux


# --------------------------------------------------------------------------- #
# network
# --------------------------------------------------------------------------- #
class PHCRNetX(PHCRNet):
    def __init__(self, cfg: PHCRXConfig | dict | None = None):
        cfg = PHCRXConfig() if cfg is None else (PHCRXConfig.from_dict(cfg) if isinstance(cfg, dict) else cfg)
        max_levels = int(round(math.log2(cfg.scale))) + 1
        if not (1 <= cfg.rwdi_levels <= min(max_levels, 4)):
            raise ValueError(f"rwdi_levels must be in 1..{min(max_levels, 4)} for scale {cfg.scale}")
        if cfg.ocur_freq and (cfg.ocur_mode != "learned" or cfg.ocur_joint_bound):
            raise ValueError("ocur_freq requires ocur_mode='learned' and ocur_joint_bound=False")
        if cfg.stages < 1:
            raise ValueError("stages must be >= 1")
        if cfg.subspace_rank and not cfg.arch_lite:
            raise ValueError("subspace_rank requires arch_lite (it replaces the SOGD encoder)")
        if cfg.arch_lite:
            cfg = replace(cfg, use_gsm=False, lsci_mode="concat")
        super().__init__(cfg)
        B, C, s = cfg.num_bands, cfg.channels, cfg.scale
        b = len(cfg.msi_bands)

        if cfg.arch_lite:
            del self.sogd
            self.sogd = None
            self.enc = conv_encoder(cfg.subspace_rank or B, C, s)
        self.sattn = (nn.Sequential(*[SpectralAttention(C, cfg.spectral_attn_heads)
                                      for _ in range(cfg.spectral_attn_blocks)])
                      if cfg.spectral_attn_blocks > 0 else None)
        if (cfg.rwdi_levels > 1 or cfg.phys_gain) and self.rwdi is None:
            raise ValueError("rwdi_levels>1 / phys_gain need RWDI enabled")
        if cfg.scale != 4:                                  # round 4 (x8): generic RWDIX, any level count
            if self.rwdi is None:
                raise ValueError("scale != 4 needs RWDI enabled")
            if cfg.phys_gain or cfg.rwdi_mode == "direct":
                raise ValueError("scale != 4 supports the residual RWDI without phys_gain only")
            self.rwdi = RWDIX(self.msi_op, b, B, C, cfg.rwdi_mode, cfg.rwdi_hidden, cfg.rwdi_beta_init,
                              scalar_param_mult=cfg.scalar_param_mult, levels=cfg.rwdi_levels,
                              phys_gain=False)
        elif cfg.rwdi_levels == 2 and not cfg.phys_gain:      # x2 path, unchanged
            self.rwdi = RWDI2L(self.msi_op, b, B, C, cfg.rwdi_mode, cfg.rwdi_hidden, cfg.rwdi_beta_init,
                               scalar_param_mult=cfg.scalar_param_mult)
        elif cfg.rwdi_levels == 3 or cfg.phys_gain:
            self.rwdi = RWDIX(self.msi_op, b, B, C, cfg.rwdi_mode, cfg.rwdi_hidden, cfg.rwdi_beta_init,
                              scalar_param_mult=cfg.scalar_param_mult, levels=cfg.rwdi_levels,
                              phys_gain=cfg.phys_gain)
        if cfg.ocur_freq:
            if self.ocur is None:
                raise ValueError("ocur_freq needs OCUR enabled")
            self.ocur = OCURFreq(self.msi_op, cfg.ocur_eta_h_init, cfg.ocur_eta_m_init, cfg.scalar_param_mult,
                                 levels=2, ref_size=cfg.ocur_freq_ref_size, scale=s,
                                 ksize=cfg.psf_ksize, sigma=cfg.psf_sigma)
        if cfg.subspace_rank:
            self.ihrm = IHRMSub(C, B, s, cfg.subspace_rank, cfg.ihrm_cr or C, cfg.ihrm_upsample,
                                msi_skip=cfg.ihrm_msi_skip)
        self.stage_gain = nn.Parameter(torch.ones(cfg.stages - 1)) if cfg.stages > 1 else None

    def forward(self, y_h: torch.Tensor, y_m: torch.Tensor) -> dict:
        cfg = self.cfg
        k, s = cfg.data_scale, cfg.scale
        N, B, h, w = y_h.shape
        H, W = y_m.shape[-2:]
        if (H, W) != (h * s, w * s):
            raise ValueError(f"inconsistent sizes: Y_H {tuple(y_h.shape)}, Y_M {tuple(y_m.shape)}, s={s}")
        yh, ym = y_h / k, y_m / k
        aux = {}
        x_up = self.upsample(yh)

        E = None
        if cfg.subspace_rank:
            E, energy = spectral_basis(yh, cfg.subspace_rank)
            aux["subspace_energy"] = energy.mean()

        # ---- HSI feature F_0 -------------------------------------------------
        if cfg.arch_lite:
            z = x_up if E is None else torch.einsum("nbr,nbhw->nrhw", E, x_up)
            fg = self.enc(z)
            x_corr = x_up
        else:  # identical to PHCRNet.forward
            f0, f_obs, f_null, x_corr, a = self.sogd(x_up, ym)
            aux.update(a)
            if self.gsm is not None:
                fg, g = self.gsm(f0, f_obs, f_null)
                aux["gsm_g_mean"], aux["gsm_g_std"] = g.mean(), g.std()
            else:
                fg = f0
        if self.sattn is not None:
            fg = self.sattn(fg)

        # ---- MSI feature, interaction, coarse reconstruction ------------------
        skips = None
        if cfg.ihrm_msi_skip:
            fm, skips = self.msi_enc(ym, return_pyramid=True)
        else:
            fm = self.msi_enc(ym)
        fl = fg
        for i, blk in enumerate(self.lsci):
            fl, a = blk(fl, fm)
            aux.update({f"{kk}_{i}" if len(self.lsci) > 1 else kk: v for kk, v in a.items()})
        delta = self.ihrm(fl, skips, E) if cfg.subspace_rank else self.ihrm(fl, skips)
        x_c = x_up + delta

        # ---- unrolled RWDI -> OCUR stages (shared weights) --------------------
        hop = self.hsi_op(H, W, y_h.device)
        gains = None
        if cfg.phys_gain:
            Cg = local_spectral_gain(yh, self.msi_op.R64, cfg.phys_gain_radius, cfg.phys_gain_eps_rel)
            gains = self.rwdi.gain_pyramid(Cg, (H, W))
        x, x_f = x_c, x_c
        out = {}
        for st in range(cfg.stages):
            if self.rwdi is not None:
                xf_st, a = (self.rwdi(x, ym, fl, gains) if isinstance(self.rwdi, RWDIX)
                            else self.rwdi(x, ym, fl))
                if st > 0:
                    xf_st = x + self.stage_gain[st - 1] * (xf_st - x)
                aux.update(a if st == 0 else {f"{kk}_s{st + 1}": v for kk, v in a.items()})
            else:
                xf_st = x
            if self.ocur is not None:
                x, a = self.ocur(xf_st, yh, ym, hop)
                aux.update(a if st == 0 else {f"{kk}_s{st + 1}": v for kk, v in a.items()})
            else:
                x = xf_st
            x_f = xf_st
            if cfg.stages > 1 and st < cfg.stages - 1:
                out[f"X_hat_s{st + 1}"] = x * k
        if self.stage_gain is not None:
            aux["stage_gain"] = self.stage_gain.detach()
        out.update({"X_hat": x * k, "X_f": x_f * k, "X_c": x_c * k, "X_up": x_up * k,
                    "X_corr": x_corr * k, "aux": aux})
        return out


def count_parameters_x(model: nn.Module) -> dict:
    out = {"total": sum(p.numel() for p in model.parameters() if p.requires_grad)}
    for name in ("sogd", "enc", "gsm", "sattn", "msi_enc", "lsci", "ihrm", "rwdi", "ocur"):
        m = getattr(model, name, None)
        out[name] = sum(p.numel() for p in m.parameters()) if m is not None else 0
    out["stage_gain"] = model.stage_gain.numel() if getattr(model, "stage_gain", None) is not None else 0
    rw = getattr(model, "rwdi", None)
    out["phys_alpha"] = rw.phys_alpha.numel() if getattr(rw, "phys_alpha", None) is not None else 0
    return out
