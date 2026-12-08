"""PHCR-Net-Z (round 3): a sensor-aware backbone for the x2 network.

Built on x2 = R3-lite + two-level RWDI + OCUR (PHCRNetX with arch_lite=True,
rwdi_levels=2). This file only ADDS code; model.py / model_x.py are unchanged.

Motivation (frequency x spectrum partition of the unknown HR-HSI X):
  (1) low spatial frequencies, all bands       -> observed by Y_H   (OCUR H-step)
  (2) high frequencies, range of R^T (5 dims)  -> observed by Y_M   (RWDI residual,
                                                                     OCUR M-step)
  (3) high frequencies, null space of R        -> observed by NEITHER sensor:
                                                  only learned features can fill it.
In x2 the backbone features reach the output only through X_c (later rewritten
by RWDI/OCUR) and through the RWDI gates; the RWDI detail generator phi(E) sees
no feature at all. Round 3 therefore (z1) opens a feature path into RWDI and
(z2-z4) strengthens the backbone that feeds it.

Switches (all default False / 'none' = x2 exactly):
  z_route      : octave-aligned feature routing. The level-1 RWDI branch (H/2
                 subbands) also receives the H/2 decoder feature d1 of IHRM
                 (which already contains the MSI H/2 skip); before, it only had
                 F_l (H/4) upsampled.
  z_specmap    : feature-conditioned spectral mapping inside RWDI:
                     T = G * ( phi(E) + U ( A_l(F) E ) )
                 A_l(F) is a per-pixel r x b matrix predicted from the level's
                 feature (d1 for level 1, F_l for level 2); U (B x r) is a
                 learned spectral basis shared by both levels and all subbands
                 (the 5 -> 144 band relation depends on the scene content, not
                 on the wavelet orientation or octave).
  z_backbone   : 'none' | 'attn' | 'conv'
                 'attn': HSI stream = spectral (channel) self-attention on Y_H at
                         its native resolution, injected into F_0;
                         MSI stream = window self-attention on the MSI pyramid
                         (H/2, H/4);
                         octave fusion = window cross-attention HSI->MSI at H/4
                         (on F_l) and at H/2 (inside the IHRM decoder, on d1).
                 'conv': same insertion points, every attention operator is
                         replaced by a convolutional mixer of (almost) the same
                         parameter count (capacity control).
  z_gate       : 'learned'  : fusion gate from the features  sigma(psi([F_q; F_kv]))
                 'residual' : fusion gate from the observation residual of the
                              bicubic estimate in the SAME octave:
                              rho_l = |W_l(Y_M - R X_up)| (RMS-normalised),
                              G_l = sigma(psi(rho_l)).
                              Large residual = the HSI-only estimate is wrong
                              there, at that octave -> let MSI information in.

Every new branch ends in a zero-initialised layer, so at step 0 every z model
outputs exactly what x2 outputs with the same shared weights, and the shared
weights are initialised bit-identically to x2 (new modules are created inside
torch.random.fork_rng, which does not consume the RNG stream).

Only scale 4 with rwdi_levels=2 is supported (fl and the level-2 subbands share
the H/4 grid; the level-1 subbands and d1 share the H/2 grid).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .modules import DWFFN, LayerNorm2d, WindowCrossAttention, upsample2x_bilinear
from .model_x import (PHCRNetX, PHCRXConfig, RWDI2L, _resize_like, count_parameters_x,
                      octave_split)
from .wavelet import dwt_haar, idwt_haar


@dataclass
class PHCRZConfig(PHCRXConfig):
    z_route: bool = False
    z_specmap: bool = False
    z_map_rank: int = 16
    z_backbone: str = "none"          # 'none' | 'attn' | 'conv'
    z_gate: str = "residual"          # 'learned' | 'residual'
    z_hsi_blocks: int = 2
    z_heads: int = 4


def _zero_(m: nn.Module):
    nn.init.zeros_(m.weight)
    if getattr(m, "bias", None) is not None:
        nn.init.zeros_(m.bias)


# --------------------------------------------------------------------------- #
# token mixers (all: [N, C, H, W] -> [N, C_out, H, W], normalisation inside)
# --------------------------------------------------------------------------- #
class SpectralMixer(nn.Module):
    """Channel ('transposed') self-attention, Restormer MDTA style."""

    def __init__(self, C: int, heads: int = 4):
        super().__init__()
        assert C % heads == 0
        self.heads = heads
        self.norm = LayerNorm2d(C)
        self.qkv = nn.Conv2d(C, 3 * C, 1)
        self.qkv_dw = nn.Conv2d(3 * C, 3 * C, 3, padding=1, groups=3 * C)
        self.temperature = nn.Parameter(torch.ones(heads, 1, 1))
        self.proj = nn.Conv2d(C, C, 1)

    def last(self):
        return self.proj

    def forward(self, x):
        N, C, H, W = x.shape
        q, k, v = self.qkv_dw(self.qkv(self.norm(x))).chunk(3, dim=1)
        hd = C // self.heads
        q = F.normalize(q.reshape(N, self.heads, hd, H * W), dim=-1)
        k = F.normalize(k.reshape(N, self.heads, hd, H * W), dim=-1)
        v = v.reshape(N, self.heads, hd, H * W)
        attn = (q @ k.transpose(-2, -1)) * self.temperature
        return self.proj((attn.softmax(-1) @ v).reshape(N, C, H, W))


class WindowSelfMixer(nn.Module):
    """Window self-attention = R3's WindowCrossAttention with Q = K/V source."""

    def __init__(self, C: int, window: int = 8, heads: int = 4):
        super().__init__()
        self.attn = WindowCrossAttention(C, window, heads)

    def last(self):
        return self.attn.proj

    def forward(self, x):
        return self.attn(x, x)


class ConvMixer(nn.Module):
    """LN -> 1x1 (cin->m) -> DW3x3 -> GELU -> 1x1 (m->cout). Capacity control."""

    def __init__(self, cin: int, cout: int, hidden: int):
        super().__init__()
        self.norm = LayerNorm2d(cin)
        self.pw1 = nn.Conv2d(cin, hidden, 1)
        self.dw = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden)
        self.pw2 = nn.Conv2d(hidden, cout, 1)

    def last(self):
        return self.pw2

    def forward(self, x):
        return self.pw2(F.gelu(self.dw(self.pw1(self.norm(x)))))


class MixBlock(nn.Module):
    """x + mixer(x);  x + FFN(LN(x)).  zero_init -> identity at step 0."""

    def __init__(self, C: int, mixer: nn.Module, zero_init: bool):
        super().__init__()
        self.mixer = mixer
        self.norm = LayerNorm2d(C)
        self.ffn = DWFFN(C, 2)
        if zero_init:
            _zero_(self.mixer.last())
            _zero_(self.ffn.fc2)

    def forward(self, x):
        x = x + self.mixer(x)
        return x + self.ffn(self.norm(x))


class OctaveFusion(nn.Module):
    """F_q + G * Mix(F_q, F_kv). Mix = window cross-attention or conv mixer.

    G is a one-channel spatial map: from [F_q; F_kv] ('learned') or from the
    octave's observation residual energy rho ('residual'). The last layer of Mix
    is zero-initialised, so the module is the identity at step 0.
    """

    def __init__(self, C: int, b: int, kind: str, gate: str, window: int, heads: int):
        super().__init__()
        self.kind, self.gate_kind = kind, gate
        if kind == "attn":
            self.mix = WindowCrossAttention(C, window, heads)
            _zero_(self.mix.proj)
        else:
            # 3*C*m + 11*m + 5*C  ~=  4*C^2 + 8*C + (2w-1)^2*heads  for m = 4C/3
            self.mix = ConvMixer(2 * C, C, (4 * C + 2) // 3)
            _zero_(self.mix.pw2)
        gin = 2 * C if gate == "learned" else 3 * b
        self.gate = nn.Sequential(nn.Conv2d(gin, C // 2, 1), nn.GELU(), nn.Conv2d(C // 2, 1, 3, padding=1))

    def forward(self, fq, fkv, rho):
        m = self.mix(fq, fkv) if self.kind == "attn" else self.mix(torch.cat([fq, fkv], 1))
        gin = torch.cat([fq, fkv], 1) if self.gate_kind == "learned" else rho
        g = torch.sigmoid(self.gate(gin))
        return fq + g * m, g.detach().mean()


@torch.no_grad()
def residual_energy(e0: torch.Tensor):
    """Octave-wise observation-residual energy of the bicubic estimate.

    e0 = Y_M - R X_up  [N, b, H, W]. Returns (rho_1 at H/2, rho_2 at H/4), each
    [N, 3b, ., .] = |LH|,|HL|,|HH| of that Haar level, divided per image and
    channel by its RMS (scale-free; no parameter is involved).
    """
    ll1, lh1, hl1, hh1 = dwt_haar(e0)
    _, lh2, hl2, hh2 = dwt_haar(ll1)

    def nrm(cs):
        t = torch.cat([c.abs() for c in cs], 1)
        return t / t.pow(2).mean((2, 3), keepdim=True).sqrt().clamp_min(1e-12)
    return nrm((lh1, hl1, hh1)), nrm((lh2, hl2, hh2))


# --------------------------------------------------------------------------- #
# RWDI with feature routing / feature-conditioned spectral mapping
# --------------------------------------------------------------------------- #
class RWDIZ(RWDI2L):
    """RWDI2L + optional z_route / z_specmap. Created by ``extend`` from an
    existing RWDI2L so that all x2 parameters (names and values) are kept."""

    @classmethod
    def extend(cls, rw: RWDI2L, C: int, B: int, b: int, hidden: int, route: bool, rank: int):
        rw.__class__ = cls
        rw.z_route, rw.z_rank, rw.z_b = route, rank, b
        rw.psi_f1z = None
        if route:
            if not rw.use_gate:
                raise ValueError("z_route needs the gated RWDI (rwdi_mode='residual_gate')")
            rw.psi_f1z = nn.ModuleList([nn.Conv2d(C, hidden, 1) for _ in range(3)])
            for m in rw.psi_f1z:
                _zero_(m)
        rw.map_net, rw.map_U = None, None
        if rank > 0:
            rw.map_net = nn.ModuleList([nn.Sequential(nn.Conv2d(C, C, 3, padding=1), nn.GELU(),
                                                      nn.Conv2d(C, rank * b, 1)) for _ in range(2)])
            for seq in rw.map_net:
                _zero_(seq[-1])
            rw.map_U = nn.Conv2d(rank, B, 1, bias=False)
        return rw

    def _mapped(self, A, e):
        N, _, h, w = e.shape
        z = (A.view(N, self.z_rank, self.z_b, h, w) * e.unsqueeze(1)).sum(2)
        return self.map_U(z)

    def _zbranch(self, e, fl, phi, psi_f, psi_e, psi_out, route_feat, route_conv, A, stats):
        t = phi(e)
        if A is not None:
            extra = self._mapped(A, e)
            if stats is not None:
                stats.append((extra.detach().abs().mean(), t.detach().abs().mean()))
            t = t + extra
        if not self.use_gate:
            return t
        size = e.shape[-2:]
        f = psi_f(fl)
        if f.shape[-2:] != size:
            if (2 * f.shape[-2], 2 * f.shape[-1]) == tuple(size):
                f = upsample2x_bilinear(f)          # deterministic backward (as R3)
            else:
                f = F.interpolate(f, size=size, mode="bilinear", align_corners=False)
        if route_conv is not None:
            f = f + route_conv(route_feat)
        g = torch.sigmoid(psi_out(F.gelu(f + psi_e(e))))
        return g * t

    def forward(self, x_c, y_m, fl, d1=None):
        H, W = x_c.shape[-2:]
        src = y_m - self.msi_op(x_c)
        ll1, lh1, hl1, hh1 = dwt_haar(src)
        _, lh2, hl2, hh2 = dwt_haar(ll1)
        A1 = A2 = None
        if self.z_rank:
            A1 = self.map_net[0](_resize_like(d1, lh1.shape[-2:]))
            A2 = self.map_net[1](_resize_like(fl, lh2.shape[-2:]))
        stats = [] if not self.training else None
        t1, t2 = [], []
        g = self.use_gate
        for i, e in enumerate((lh1, hl1, hh1)):
            t1.append(self._zbranch(e, fl, self.phi[i], self.psi_f[i] if g else None,
                                    self.psi_e[i] if g else None, self.psi_out[i] if g else None,
                                    d1, self.psi_f1z[i] if self.psi_f1z is not None else None, A1, stats))
        for i, e in enumerate((lh2, hl2, hh2)):
            t2.append(self._zbranch(e, fl, self.phi2[i], self.psi2_f[i] if g else None,
                                    self.psi2_e[i] if g else None, self.psi2_out[i] if g else None,
                                    None, None, A2, stats))
        d_ll1 = idwt_haar(None, *t2, out_size=tuple(ll1.shape[-2:]))
        detail = idwt_haar(d_ll1, *t1, out_size=(H, W))
        beta = self.beta if self.scalar_param_mult == 1.0 else self.scalar_param_mult * self.beta
        x_f = x_c + beta * detail
        aux = {"beta": beta.detach()}
        if not self.training:
            aux["rwdi_increment_mean_abs"] = (beta * detail).detach().abs().mean()
            aux["rwdi_l2_share"] = ((beta * idwt_haar(d_ll1, None, None, None, out_size=(H, W))).detach().abs().mean()
                                    / (beta * detail).detach().abs().mean().clamp_min(1e-12))
            if stats:
                aux["z_map_share"] = (torch.stack([s[0] for s in stats]).mean()
                                      / torch.stack([s[1] for s in stats]).mean().clamp_min(1e-12))
        return x_f, aux


# --------------------------------------------------------------------------- #
# network
# --------------------------------------------------------------------------- #
class PHCRNetZ(PHCRNetX):
    def __init__(self, cfg: PHCRZConfig | dict | None = None):
        cfg = PHCRZConfig() if cfg is None else (PHCRZConfig.from_dict(cfg) if isinstance(cfg, dict) else cfg)
        if cfg.z_backbone not in ("none", "attn", "conv"):
            raise ValueError("z_backbone must be 'none', 'attn' or 'conv'")
        if cfg.z_gate not in ("learned", "residual"):
            raise ValueError("z_gate must be 'learned' or 'residual'")
        if not (cfg.arch_lite and cfg.rwdi_levels == 2 and cfg.scale == 4):
            raise ValueError("PHCRNetZ is defined on x2: arch_lite=True, rwdi_levels=2, scale=4")
        if cfg.phys_gain or cfg.stages != 1 or cfg.subspace_rank or cfg.spectral_attn_blocks:
            raise ValueError("PHCRNetZ does not combine with phys_gain / stages / subspace / spectral_attn")
        if not cfg.ihrm_msi_skip:
            raise ValueError("PHCRNetZ needs ihrm_msi_skip=True (d1 contains the MSI H/2 skip)")
        if cfg.z_map_rank < 1:
            raise ValueError("z_map_rank must be >= 1")
        super().__init__(cfg)                         # builds x2 exactly (same RNG use)
        B, C = cfg.num_bands, cfg.channels
        b = len(cfg.msi_bands)
        if not isinstance(self.rwdi, RWDI2L):
            raise ValueError("expected the x2 RWDI2L")
        with torch.random.fork_rng(devices=[]):      # new modules: no RNG consumed
            RWDIZ.extend(self.rwdi, C, B, b, cfg.rwdi_hidden, cfg.z_route,
                         cfg.z_map_rank if cfg.z_specmap else 0)
            self.hsi_embed = self.hsi_stream = self.hsi_inject = None
            self.msi_blocks = self.fuse1 = self.fuse2 = None
            kind = cfg.z_backbone
            if kind != "none":
                def hsi_mixer():
                    return SpectralMixer(C, cfg.z_heads) if kind == "attn" else ConvMixer(C, C, 2 * C)

                def msi_mixer():
                    return WindowSelfMixer(C, cfg.window, cfg.z_heads) if kind == "attn" else ConvMixer(C, C, 2 * C)
                self.hsi_embed = nn.Conv2d(B, C, 1)
                self.hsi_stream = nn.Sequential(*[MixBlock(C, hsi_mixer(), zero_init=False)
                                                  for _ in range(cfg.z_hsi_blocks)])
                self.hsi_inject = nn.Conv2d(C, C, 1)
                _zero_(self.hsi_inject)
                self.msi_blocks = nn.ModuleList([MixBlock(C, msi_mixer(), zero_init=True) for _ in range(2)])
                self.fuse1 = OctaveFusion(C, b, kind, cfg.z_gate, cfg.window, cfg.z_heads)   # H/2, in IHRM
                self.fuse2 = OctaveFusion(C, b, kind, cfg.z_gate, cfg.window, cfg.z_heads)   # H/4, on F_l

    # ---- helpers that reproduce MSIEncoder / IHRM op-for-op ------------------
    def _msi_pyramid(self, ym):
        enc = self.msi_enc
        x = F.gelu(enc.head(ym))
        pyr = [x]
        for j, i in enumerate(range(0, len(enc.body), 2)):
            x = enc.body[i + 1](enc.body[i](x))
            if self.msi_blocks is not None:
                x = self.msi_blocks[j](x)
            pyr.append(x)
        return x, pyr

    def _ihrm(self, fl, skips, rho1, aux):
        ih = self.ihrm
        x, start, d1 = fl, 0, None
        for i, end in enumerate(ih.stage_ends):
            for j in range(start, end):
                x = ih.up[j](x)
            skip = skips[-2 - i]
            x = x + ih.skip_proj[i](skip)
            if i == 0:
                if self.fuse1 is not None:
                    x, aux["z_gate1_mean"] = self.fuse1(x, skip, rho1)
                d1 = x
            start = end
        return ih.out(x), d1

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

        fg = self.enc(x_up)                                       # as x2
        if self.hsi_stream is not None:                           # HSI stream on Y_H (native grid = H/4)
            inj = self.hsi_inject(self.hsi_stream(self.hsi_embed(yh)))
            if not self.training:
                aux["z_hsi_inject_mean_abs"] = inj.detach().abs().mean()
            fg = fg + inj
        fm, skips = self._msi_pyramid(ym)
        fl = fg
        for i, blk in enumerate(self.lsci):
            fl, a = blk(fl, fm)
            aux.update({f"{kk}_{i}" if len(self.lsci) > 1 else kk: v for kk, v in a.items()})
        rho1 = rho2 = None
        if self.fuse2 is not None:
            rho1, rho2 = residual_energy(ym - self.msi_op(x_up))
            fl, aux["z_gate2_mean"] = self.fuse2(fl, fm, rho2)
        delta, d1 = self._ihrm(fl, skips, rho1, aux)
        x_c = x_up + delta

        x_f, a = self.rwdi(x_c, ym, fl, d1)
        aux.update(a)
        x_hat, a = self.ocur(x_f, yh, ym, self.hsi_op(H, W, y_h.device))
        aux.update(a)
        return {"X_hat": x_hat * k, "X_f": x_f * k, "X_c": x_c * k, "X_up": x_up * k,
                "X_corr": x_up * k, "aux": aux}


def count_parameters_z(model: nn.Module) -> dict:
    out = count_parameters_x(model)
    for name in ("hsi_embed", "hsi_stream", "hsi_inject", "msi_blocks", "fuse1", "fuse2"):
        m = getattr(model, name, None)
        out[name] = sum(p.numel() for p in m.parameters()) if m is not None else 0
    rw = model.rwdi
    out["rwdi_route"] = sum(p.numel() for p in rw.psi_f1z.parameters()) if getattr(rw, "psi_f1z", None) is not None else 0
    out["rwdi_specmap"] = (sum(p.numel() for p in rw.map_net.parameters()) + rw.map_U.weight.numel()
                           if getattr(rw, "map_net", None) is not None else 0)
    return out


# --------------------------------------------------------------------------- #
# diagnostic: error in the three observation regions
# --------------------------------------------------------------------------- #
@torch.no_grad()
def region_error_decomposition(x: torch.Tensor, gt: torch.Tensor, P_obs: torch.Tensor, levels: int = 2) -> dict:
    """Exact orthogonal split of the squared error ||x - gt||^2 (float64).

    Spatial: Haar octave_split -> [high_1, ..., high_L, low_L] (low_L = the grid
    of Y_H for scale 2^L). Spectral: P_obs = R^+ R (row space of the SRF) and
    P_null = I - P_obs. The two projectors act on different axes, commute and
    are orthogonal, so the 2(L+1) energies sum to the total.

    Regions:  R1 = low_L (both spectral parts)      observed by Y_H
              R2 = high_* x obs                     observed by Y_M
              R3 = high_* x null                    observed by neither
    Inputs are [N, B, H, W] in any common unit; energies are sums of squares in
    that unit. P_obs: [B, B].
    """
    d = (x.double() - gt.double())
    P = P_obs.to(device=d.device, dtype=torch.float64)
    names = [f"high{l + 1}" for l in range(levels)] + [f"low{levels}"]
    e = {}
    for name, part in zip(names, octave_split(d, levels)):
        obs = torch.einsum("cb,nbhw->nchw", P, part)
        e[f"{name}_obs"] = float(obs.pow(2).sum())
        e[f"{name}_null"] = float((part - obs).pow(2).sum())
    total = float(d.pow(2).sum())
    r1 = e[f"low{levels}_obs"] + e[f"low{levels}_null"]
    r2 = sum(e[f"high{l + 1}_obs"] for l in range(levels))
    r3 = sum(e[f"high{l + 1}_null"] for l in range(levels))
    out = {"total": total, "cells": e, "R1_low": r1, "R2_high_obs": r2, "R3_high_null": r3,
           "split_check": (r1 + r2 + r3) - total}
    if total > 0:
        out.update({"R1_frac": r1 / total, "R2_frac": r2 / total, "R3_frac": r3 / total})
    return out
