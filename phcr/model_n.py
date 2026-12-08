"""PHCR-Net-N: x2 (any scale / level count of PHCRNetX) + Null-space Spectral
Borrowing (NSB), inserted between RWDI and OCUR.

Why
---
Region R3 = (spatial high frequencies) x (SRF null space) is observed by
neither sensor and holds 85-97 % of the final error of every model we tested
(LGCT included). It can only be filled from a prior. NSB uses the simplest
physical one: the materials at an HR pixel also occur in the LR-HSI pixels
around it, and the LR-HSI pixels carry their FULL spectrum (also the part the
MSI cannot see).

What
----
For HR pixel p and its K = (2r+1)^2 LR-HSI neighbours q (around the LR cell of p):

    w_pq = softmax_q( - D_pq / tau  -  d_pq^2 / (2 sigma^2)  +  <Q(p), K(q)> / sqrt(d) )
        D_pq   = || Y_M(p) - R Y_H(q) ||^2 / mean(D)       (what the MSI sees at p vs.
                                                        what the MSI would see at q)
        d_pq   = distance HR pixel -> LR pixel centre, in LR pixels
        Q, K   = small learned embeddings of Y_M and R Y_H (Q starts at 0)
    Z(p)   = sum_q w_pq P_null Y_H(q)                    (borrowed unseen spectrum)
    Delta  = P_high P_null ( gamma * g(p) * (Z - X_f) )  (confined to region R3)
    X_n    = X_f + Delta,        then OCUR as before.

Properties (tests/test_round5.py):
  * gamma starts at 0, all other weights are created inside fork_rng, so at
    step 0 the network is bit-identical to the model without NSB;
  * with nsb_project=True, R Delta = 0 and LL_L(Delta) = 0 exactly: NSB cannot
    change regions R1 / R2 at all, only R3;
  * Z is a convex combination of observed LR-HSI spectra: the borrowed
    spectrum cannot be amplified (unlike regressions from MSI detail, which
    have to amplify the 5-band detail into B bands, e.g. x6 / z1).

Switches (default = off):
  nsb          : enable the module.
  nsb_radius   : r, LR neighbourhood radius (K = (2r+1)^2).
  nsb_dim      : d, embedding width of Q / K.
  nsb_tau_init, nsb_sigma_init : initial temperature / spatial width (LR px).
  nsb_phys     : keep the physical similarity term D (ablation: False).
  nsb_project  : confine Delta to R3 (ablation: False -> Delta = gamma g (Z' - X_f),
                 Z' borrowing the full spectrum, no projections).
  nsb_variant  : 'nsb' (above) | 'nst' (local multi-head Transformer, class NST)
                 | 'sut' (Spectral Unmixing Transformer, class SUT: global scene
                 tokens + learned spectral memory, backbone context in the query,
                 unrolled abundance updates, window/channel attention refinement).
  nst_* / sut_* : sizes and ablation switches of NST / SUT (see the classes).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model_x import PHCRNetX, PHCRXConfig, count_parameters_x
from .modules import OCUR
from .wavelet import dwt_haar, idwt_haar


@dataclass
class PHCRNConfig(PHCRXConfig):
    nsb: bool = False
    nsb_radius: int = 2
    nsb_dim: int = 16
    nsb_tau_init: float = 0.2
    nsb_sigma_init: float = 1.0
    nsb_phys: bool = True
    nsb_project: bool = True
    nsb_variant: str = "nsb"          # 'nsb' | 'nst' (local Transformer) | 'sut' (unmixing Transformer)
    nst_heads: int = 4
    nst_radius: int = 3
    nst_channels: int = 32
    nst_refine_blocks: int = 2
    nst_window: int = 8
    sut_heads: int = 4
    sut_dim: int = 64
    sut_iters: int = 2
    sut_bank: int = 32
    sut_channels: int = 48
    sut_blocks: int = 2
    sut_ctx: bool = True


def _zero_(m: nn.Module):
    nn.init.zeros_(m.weight)
    if getattr(m, "bias", None) is not None:
        nn.init.zeros_(m.bias)


def high_pass(x: torch.Tensor, levels: int) -> torch.Tensor:
    """x - (Haar LL_levels lifted back to x's grid): the orthogonal high part."""
    a, sizes = x, []
    for _ in range(levels):
        sizes.append(tuple(a.shape[-2:]))
        a = dwt_haar(a)[0]
    for lv in range(levels - 1, -1, -1):
        a = idwt_haar(a, None, None, None, out_size=sizes[lv])
    return x - a


class NSB(nn.Module):
    """Null-space spectral borrowing (see module docstring)."""

    def __init__(self, msi_op, b: int, scale: int, radius: int = 2, dim: int = 16,
                 tau_init: float = 0.2, sigma_init: float = 1.0, phys: bool = True,
                 project: bool = True, scalar_param_mult: float = 1.0, gate_hidden: int = 16):
        super().__init__()
        if radius < 1:
            raise ValueError("nsb_radius must be >= 1")
        self.msi_op = msi_op                      # shared, no persistent state
        self.s, self.r, self.d = int(scale), int(radius), int(dim)
        self.levels = int(round(math.log2(scale)))
        if 2 ** self.levels != self.s:
            raise ValueError("NSB needs a power-of-two scale")
        self.phys, self.project = phys, project
        self.mult = float(scalar_param_mult)
        self.q_net = nn.Sequential(nn.Conv2d(b, dim, 3, padding=1), nn.GELU(), nn.Conv2d(dim, dim, 1))
        self.k_net = nn.Sequential(nn.Conv2d(b, dim, 3, padding=1), nn.GELU(), nn.Conv2d(dim, dim, 1))
        _zero_(self.q_net[-1])                    # learned similarity starts at 0
        self.gate_net = nn.Sequential(nn.Conv2d(b + 1, gate_hidden, 3, padding=1), nn.GELU(),
                                      nn.Conv2d(gate_hidden, 1, 1))
        _zero_(self.gate_net[-1])                 # g = 0.5 everywhere at step 0
        m = self.mult
        self.p_gamma = nn.Parameter(torch.zeros(1))                      # gamma = m * p, starts at 0
        self.p_tau = nn.Parameter(torch.tensor([math.log(tau_init) / m]))    # tau = exp(m * p)
        self.p_sigma = nn.Parameter(torch.tensor([math.log(sigma_init) / m]))
        offs = [(dy, dx) for dy in range(-radius, radius + 1) for dx in range(-radius, radius + 1)]
        self.offsets = offs
        s = self.s
        sub = (torch.arange(s, dtype=torch.float64) + 0.5) / s - 0.5          # HR sub-position in LR px
        dist2 = torch.stack([(sub[:, None] - dy) ** 2 + (sub[None, :] - dx) ** 2 for dy, dx in offs])
        self.register_buffer("dist2", dist2.view(1, len(offs), 1, s, 1, s), persistent=False)

    # -- helpers --------------------------------------------------------------
    def _nbr(self, t: torch.Tensor) -> torch.Tensor:
        """[N, C, h, w] -> [N, C, K, h, w], zero padding (masked later).
        Slicing only: deterministic forward and backward on CUDA."""
        r = self.r
        h, w = t.shape[-2:]
        tp = F.pad(t, (r, r, r, r))
        return torch.stack([tp[..., r + dy: r + dy + h, r + dx: r + dx + w] for dy, dx in self.offsets], 2)

    def scalars(self):
        m = self.mult
        return m * self.p_gamma, torch.exp(m * self.p_tau), torch.exp(m * self.p_sigma)

    # -- forward --------------------------------------------------------------
    def forward(self, x_f, y_h, y_m):
        """All tensors in normalised units. x_f, y_m: HR; y_h: LR."""
        N, B, h, w = y_h.shape
        s, K = self.s, len(self.offsets)
        H, W = h * s, w * s
        if tuple(x_f.shape[-2:]) != (H, W) or tuple(y_m.shape[-2:]) != (H, W):
            raise ValueError("NSB: inconsistent sizes")
        b = y_m.shape[1]
        gamma, tau, sigma = self.scalars()
        dt = x_f.dtype
        m_lr = self.msi_op(y_h)                                         # R Y_H   [N, b, h, w]
        valid = self._nbr(torch.ones(1, 1, h, w, device=y_h.device, dtype=dt))[:, 0] > 0.5   # [1, K, h, w]
        valid6 = valid[:, :, :, None, :, None]                         # [1, K, h, 1, w, 1]

        logit = -self.dist2.to(dt) / (2 * sigma.to(dt) ** 2)           # [1, K, 1, s, 1, s]
        if self.phys:
            with torch.no_grad():
                ym6 = y_m.reshape(N, b, h, s, w, s)
                mk = self._nbr(m_lr)                                    # [N, b, K, h, w]
                D = ((ym6 ** 2).sum(1, keepdim=True)
                     - 2 * torch.einsum("nchawb,nckhw->nkhawb", ym6, mk)
                     + (mk ** 2).sum(1)[:, :, :, None, :, None]).clamp_min(0)
                vm = valid6.expand_as(D).to(dt)
                Dm = (D * vm).sum((1, 2, 3, 4, 5)) / vm.sum((1, 2, 3, 4, 5))
                Dn = D / Dm.clamp_min(1e-12).view(N, 1, 1, 1, 1, 1)
            logit = logit - Dn / tau.to(dt)
        q = self.q_net(y_m).reshape(N, self.d, h, s, w, s)
        kk = self._nbr(self.k_net(m_lr))                                # [N, d, K, h, w]
        logit = logit + torch.einsum("ndhawb,ndkhw->nkhawb", q, kk) / math.sqrt(self.d)
        logit = logit.expand(N, K, h, s, w, s).masked_fill(~valid6, float("-inf"))
        wgt = torch.softmax(logit, dim=1)                               # [N, K, h, s, w, s]

        vals = self.msi_op.project_null(y_h) if self.project else y_h
        Z = torch.einsum("nkhawb,nckhw->nchawb", wgt, self._nbr(vals)).reshape(N, B, H, W)
        maxw = wgt.amax(1).reshape(N, 1, H, W)
        g = torch.sigmoid(self.gate_net(torch.cat([y_m, maxw], 1)))     # [N, 1, H, W]
        if self.project:
            inc = high_pass(gamma * g * (Z - self.msi_op.project_null(x_f)), self.levels)
        else:
            inc = gamma * g * (Z - x_f)
        aux = {"nsb_gamma": gamma.detach(), "nsb_tau": tau.detach(), "nsb_sigma": sigma.detach()}
        if not self.training:
            aux["nsb_increment_mean_abs"] = inc.detach().abs().mean()
            aux["nsb_maxw_mean"] = maxw.detach().mean()
            aux["nsb_gate_mean"] = g.detach().mean()
            aux["nsb_obs_leak_max_abs"] = self.msi_op(inc.detach()).abs().amax()
        return x_f + inc, aux


class NST(NSB):
    """Null-space Spectral Transformer (nsb_variant='nst'): NSB made a learned
    multi-head cross-attention, plus a window self-attention refinement.

      heads m = 1..M : w^m_pq = softmax_q( -D_pq / tau_m - d_pq^2 / (2 sigma_m^2)
                                            + <Q_m(p), K_m(q)> / sqrt(d) )
                       Q from [Y_M ; X_f] (HR, full current estimate),
                       K from Y_H (LR, FULL spectrum, not only R Y_H);
                       sigma_m initialised at 0.5 * 2^m LR px (multi-scale heads).
      Z_m = sum_q w^m_pq P_null Y_H(q);   Z = sum_m pi_m(p) Z_m,  pi = softmax over heads
      e   = Z - P_null X_f                (borrowed residual in the unseen subspace)
      r   = Out( WinAttnBlocks( Embed(e) ) )           (implicit learned correction)
      Delta = P_high P_null ( gamma * g(p) * (e + r) )  -> still confined to region R3.
    Every new output layer starts at zero (Q, pi, Out, gate) and gamma = 0, so
    step 0 is bit-identical to the model without the module.
    """

    def __init__(self, msi_op, B: int, b: int, scale: int, radius: int = 3, dim: int = 16,
                 heads: int = 4, tau_init: float = 0.2, phys: bool = True, channels: int = 32,
                 refine_blocks: int = 2, window: int = 8, scalar_param_mult: float = 1.0,
                 hidden: int = 32, gate_hidden: int = 16):
        super().__init__(msi_op, b, scale, radius, dim, tau_init, 1.0, phys, True, scalar_param_mult, gate_hidden)
        from .model_z import MixBlock, WindowSelfMixer
        self.M = int(heads)
        m = self.mult
        del self.q_net, self.k_net, self.p_tau, self.p_sigma
        self.q_net = nn.Sequential(nn.Conv2d(b + B, hidden, 3, padding=1), nn.GELU(),
                                   nn.Conv2d(hidden, heads * dim, 1))
        self.k_net = nn.Sequential(nn.Conv2d(B, hidden, 3, padding=1), nn.GELU(),
                                   nn.Conv2d(hidden, heads * dim, 1))
        _zero_(self.q_net[-1])
        self.p_tau = nn.Parameter(torch.full((heads,), math.log(tau_init) / m))
        self.p_sigma = nn.Parameter(torch.tensor([math.log(0.5 * 2.0 ** i) / m for i in range(heads)]))
        self.mix_net = nn.Sequential(nn.Conv2d(b + heads, gate_hidden, 3, padding=1), nn.GELU(),
                                     nn.Conv2d(gate_hidden, heads, 1))
        _zero_(self.mix_net[-1])                  # equal head weights at step 0
        self.embed = nn.Conv2d(B, channels, 1)
        self.blocks = nn.Sequential(*[MixBlock(channels, WindowSelfMixer(channels, window, 4), zero_init=True)
                                      for _ in range(refine_blocks)])
        self.out = nn.Conv2d(channels, B, 1)
        _zero_(self.out)

    def forward(self, x_f, y_h, y_m):
        N, B, h, w = y_h.shape
        s, K, M, d = self.s, len(self.offsets), self.M, self.d
        H, W = h * s, w * s
        if tuple(x_f.shape[-2:]) != (H, W) or tuple(y_m.shape[-2:]) != (H, W):
            raise ValueError("NST: inconsistent sizes")
        b = y_m.shape[1]
        gamma, tau, sigma = self.scalars()                              # tau, sigma: [M]
        dt = x_f.dtype
        valid = self._nbr(torch.ones(1, 1, h, w, device=y_h.device, dtype=dt))[:, 0] > 0.5
        valid7 = valid[:, None, :, :, None, :, None]                   # [1, 1, K, h, 1, w, 1]

        sig = sigma.to(dt).view(1, M, 1, 1, 1, 1, 1)
        logit = -self.dist2.to(dt).unsqueeze(1) / (2 * sig ** 2)       # [1, M, K, 1, s, 1, s]
        if self.phys:
            with torch.no_grad():
                ym6 = y_m.reshape(N, b, h, s, w, s)
                mk = self._nbr(self.msi_op(y_h))
                D = ((ym6 ** 2).sum(1, keepdim=True)
                     - 2 * torch.einsum("nchawb,nckhw->nkhawb", ym6, mk)
                     + (mk ** 2).sum(1)[:, :, :, None, :, None]).clamp_min(0)
                vm = valid[:, :, :, None, :, None].expand_as(D).to(dt)
                Dm = (D * vm).sum((1, 2, 3, 4, 5)) / vm.sum((1, 2, 3, 4, 5))
                Dn = (D / Dm.clamp_min(1e-12).view(N, 1, 1, 1, 1, 1)).unsqueeze(1)
            logit = logit - Dn / tau.to(dt).view(1, M, 1, 1, 1, 1, 1)
        q = self.q_net(torch.cat([y_m, x_f], 1)).reshape(N, M, d, h, s, w, s)
        kk = self._nbr(self.k_net(y_h)).reshape(N, M, d, K, h, w)
        logit = logit + torch.einsum("nmdhawb,nmdkhw->nmkhawb", q, kk) / math.sqrt(d)
        logit = logit.expand(N, M, K, h, s, w, s).masked_fill(~valid7, float("-inf"))
        wgt = torch.softmax(logit, dim=2)                               # [N, M, K, h, s, w, s]

        vals = self._nbr(self.msi_op.project_null(y_h))                 # [N, B, K, h, w]
        Zm = torch.einsum("nmkhawb,nckhw->nmchawb", wgt, vals).reshape(N, M, B, H, W)
        maxw = wgt.amax(2).reshape(N, M, H, W)
        pi = torch.softmax(self.mix_net(torch.cat([y_m, maxw], 1)), dim=1)    # [N, M, H, W]
        Z = (pi.unsqueeze(2) * Zm).sum(1)
        e = Z - self.msi_op.project_null(x_f)
        r = self.out(self.blocks(self.embed(e)))
        g = torch.sigmoid(self.gate_net(torch.cat([y_m, (pi * maxw).sum(1, keepdim=True)], 1)))
        inc = high_pass(self.msi_op.project_null(gamma * g * (e + r)), self.levels)
        aux = {"nsb_gamma": gamma.detach(), "nsb_tau": tau.detach().mean(), "nsb_sigma": sigma.detach().mean()}
        if not self.training:
            aux["nsb_increment_mean_abs"] = inc.detach().abs().mean()
            aux["nsb_maxw_mean"] = (pi * maxw).detach().sum(1).mean()
            aux["nsb_gate_mean"] = g.detach().mean()
            aux["nsb_obs_leak_max_abs"] = self.msi_op(inc.detach()).abs().amax()
            aux["nst_refine_share"] = (r.detach().abs().mean() / (e.detach().abs().mean() + r.detach().abs().mean()).clamp_min(1e-12))
            for i in range(M):
                aux[f"nst_head{i}_pi"] = pi[:, i].detach().mean()
                aux[f"nst_head{i}_sigma"] = sigma[i].detach()
        return x_f + inc, aux


class SUT(nn.Module):
    """Spectral Unmixing Transformer (nsb_variant='sut').

    Reading of attention as linear spectral unmixing: for HR pixel p,
        s(p) = sum_q a_pq e_q,   a_pq >= 0,  sum_q a_pq = 1
    is the linear mixing model with abundance non-negativity / sum-to-one;
    a softmax attention over tokens q with spectra e_q as VALUES computes
    exactly this form. SUT makes that the core of the module:

      tokens (values = full spectra, never re-projected, so s(p) stays a convex
              mixture of real or learned spectra):
        * scene tokens : ALL LR-HSI pixels of the patch (global, not a 5x5 window):
                         pure examples of a material may lie far from p;
        * memory tokens: P learned spectra (a dataset-level spectral library),
                         switched off at step 0 (logit bias -8).
      queries: [Y_M ; X_f ; backbone feature F_l] at HR -> the backbone's
               semantic context now enters the R3 decision directly
               (before, RWDI rewrote what the backbone said about R3);
      heads  : M heads with spatial-distance bias of initial width
               1, 4, 16, 64 LR px (local ... global) + physical similarity
               -||Y_M(p) - R e_q||^2 / tau; per-pixel softmax over heads;
      unrolled unmixing: T iterations. After each one the abundances are
               checked against what the MSI actually measured,
               r(p) = Y_M(p) - R s(p), and the query is updated from r
               (a learned solver step for the abundances);
      refinement: spatial (window 8 / window 16) self-attention + channel
               attention blocks on [P_null(s - X_f) ; q] -> implicit
               correction r_ref;
      output : Delta = P_high P_null( gamma * g(p) * (P_null(s - X_f) + r_ref) ),
               i.e. still confined to region R3 (cannot alter R1 / R2).
    Every new output layer is zero-initialised and gamma = 0: step 0 is
    bit-identical to the model without the module.
    """

    def __init__(self, msi_op, B: int, b: int, c_ctx: int, scale: int, heads: int = 4,
                 d_model: int = 64, iters: int = 2, bank: int = 32, channels: int = 48,
                 blocks: int = 2, windows=(8, 16), tau_init: float = 0.2, phys: bool = True,
                 ctx: bool = True, scalar_param_mult: float = 1.0):
        super().__init__()
        from .model_z import MixBlock, SpectralMixer, WindowSelfMixer
        if d_model % heads:
            raise ValueError("sut_dim must be divisible by sut_heads")
        if iters < 1:
            raise ValueError("sut_iters must be >= 1")
        self.msi_op = msi_op
        self.s = int(scale)
        self.levels = int(round(math.log2(scale)))
        if 2 ** self.levels != self.s:
            raise ValueError("SUT needs a power-of-two scale")
        self.M, self.d, self.iters, self.P = heads, d_model // heads, iters, bank
        self.phys, self.ctx = phys, ctx
        self.mult = m = float(scalar_param_mult)
        qin = b + B + (c_ctx if ctx else 0)
        self.q_enc = nn.Sequential(nn.Conv2d(qin, d_model, 3, padding=1), nn.GELU(), nn.Conv2d(d_model, d_model, 1))
        _zero_(self.q_enc[-1])                    # attention starts as physics + distance only
        self.k_enc = nn.Sequential(nn.Conv2d(B, d_model, 1), nn.GELU(), nn.Conv2d(d_model, d_model, 1))
        if bank > 0:
            self.bank_k = nn.Parameter(torch.zeros(heads, self.d, bank))
            self.bank_v = nn.Parameter(torch.zeros(B, bank))
            self.p_bank_bias = nn.Parameter(torch.full((heads,), -8.0 / m))
        self.upd = nn.ModuleList()
        for _ in range(iters - 1):
            u = nn.Sequential(nn.Conv2d(d_model + b, d_model, 1), nn.GELU(), nn.Conv2d(d_model, d_model, 1))
            _zero_(u[-1])
            self.upd.append(u)
        self.head_mix = nn.Conv2d(d_model, heads, 1)
        _zero_(self.head_mix)
        self.p_tau = nn.Parameter(torch.full((heads,), math.log(tau_init) / m))
        self.p_sigma = nn.Parameter(torch.tensor([math.log(4.0 ** i) / m for i in range(heads)]))
        self.embed = nn.Conv2d(B + d_model, channels, 1)
        blk = []
        for i in range(blocks):
            blk.append(MixBlock(channels, WindowSelfMixer(channels, windows[i % len(windows)], 4), zero_init=True))
            blk.append(MixBlock(channels, SpectralMixer(channels, 4), zero_init=True))
        self.blocks = nn.Sequential(*blk)
        self.out = nn.Conv2d(channels, B, 1)
        _zero_(self.out)
        self.gate = nn.Conv2d(d_model, 1, 1)
        _zero_(self.gate)
        self.p_gamma = nn.Parameter(torch.zeros(1))

    def scalars(self):
        m = self.mult
        return m * self.p_gamma, torch.exp(m * self.p_tau), torch.exp(m * self.p_sigma)

    def forward(self, x_f, y_h, y_m, fl=None):
        from .model_x import _resize_like
        N, B, h, w = y_h.shape
        s, M, d = self.s, self.M, self.d
        H, W = h * s, w * s
        if tuple(x_f.shape[-2:]) != (H, W) or tuple(y_m.shape[-2:]) != (H, W):
            raise ValueError("SUT: inconsistent sizes")
        HW, hw = H * W, h * w
        dt, dev = x_f.dtype, x_f.device
        gamma, tau, sigma = self.scalars()
        ins = [y_m, x_f]
        if self.ctx:
            if fl is None:
                raise ValueError("SUT with sut_ctx=True needs the backbone feature F_l")
            ins.append(_resize_like(fl, (H, W)))
        q = self.q_enc(torch.cat(ins, 1))                                  # [N, Dm, H, W]
        Kt = self.k_enc(y_h).reshape(N, M, d, hw)
        Yv = y_h.reshape(N, B, hw)

        # static part of the logits: spatial distance (per-head width) + physical similarity
        yy = (torch.arange(H, device=dev, dtype=dt) + 0.5) / s - 0.5
        xx = (torch.arange(W, device=dev, dtype=dt) + 0.5) / s - 0.5
        dy2 = (yy[:, None] - torch.arange(h, device=dev, dtype=dt)[None]) ** 2        # [H, h]
        dx2 = (xx[:, None] - torch.arange(w, device=dev, dtype=dt)[None]) ** 2        # [W, w]
        dist2 = (dy2[:, None, :, None] + dx2[None, :, None, :]).reshape(HW, hw)
        bias = -dist2[None, None] / (2 * sigma.to(dt).view(1, M, 1, 1) ** 2)           # [1, M, HW, hw]
        if self.phys:
            with torch.no_grad():
                ymf = y_m.reshape(N, -1, HW)
                mk = self.msi_op(y_h).reshape(N, -1, hw)
                D = ((ymf ** 2).sum(1)[:, :, None] - 2 * torch.einsum("nbp,nbq->npq", ymf, mk)
                     + (mk ** 2).sum(1)[:, None, :]).clamp_min(0)
                Dn = D / D.mean((1, 2)).clamp_min(1e-12).view(N, 1, 1)
            bias = bias - Dn[:, None] / tau.to(dt).view(1, M, 1, 1)

        s_hat, wsc = None, None
        for t in range(self.iters):
            qh = q.reshape(N, M, d, HW)
            logit = torch.einsum("nmdp,nmdq->nmpq", qh, Kt) / math.sqrt(d) + bias
            if self.P:
                lb = torch.einsum("nmdp,mdk->nmpk", qh, self.bank_k.to(dt)) / math.sqrt(d) \
                    + (self.mult * self.p_bank_bias).to(dt).view(1, M, 1, 1)
                logit = torch.cat([logit, lb], -1)
            wgt = torch.softmax(logit, -1)                                # abundances
            wsc = wgt[..., :hw]
            sm = torch.einsum("nmpq,nbq->nmbp", wsc, Yv)                  # [N, M, B, HW]
            if self.P:
                sm = sm + torch.einsum("nmpk,bk->nmbp", wgt[..., hw:], self.bank_v.to(dt))
            pi = torch.softmax(self.head_mix(q), 1).reshape(N, M, 1, HW)
            s_hat = (pi * sm).sum(1).reshape(N, B, H, W)
            if t < self.iters - 1:
                r = y_m - self.msi_op(s_hat)                              # what the mixture gets wrong
                q = q + self.upd[t](torch.cat([q, r], 1))

        e = self.msi_op.project_null(s_hat - x_f)
        r_ref = self.out(self.blocks(self.embed(torch.cat([e, q], 1))))
        g = torch.sigmoid(self.gate(q))
        inc = high_pass(self.msi_op.project_null(gamma * g * (e + r_ref)), self.levels)
        aux = {"nsb_gamma": gamma.detach(), "nsb_tau": tau.detach().mean(), "nsb_sigma": sigma.detach().mean()}
        if not self.training:
            aux["nsb_increment_mean_abs"] = inc.detach().abs().mean()
            aux["nsb_gate_mean"] = g.detach().mean()
            aux["nsb_obs_leak_max_abs"] = self.msi_op(inc.detach()).abs().amax()
            aux["sut_refine_share"] = (r_ref.detach().abs().mean()
                                       / (e.detach().abs().mean() + r_ref.detach().abs().mean()).clamp_min(1e-12))
            aux["sut_mix_obs_residual"] = (y_m - self.msi_op(s_hat)).detach().abs().mean()
            pid = pi.detach().reshape(N, M, H, W)
            for i in range(M):
                aux[f"sut_head{i}_pi"] = pid[:, i].mean()
                aux[f"sut_head{i}_sigma"] = sigma[i].detach()
            if self.P:
                aux["sut_bank_mass"] = wgt[..., hw:].detach().sum(-1).mean()
            # mean distance (LR px) of the abundance mass: local or non-local borrowing
            aux["sut_mean_borrow_dist"] = (wsc.detach() * dist2.sqrt()[None, None]).sum(-1).mean() \
                / wsc.detach().sum(-1).mean().clamp_min(1e-12)
        return x_f + inc, aux


class OCURN(OCUR):
    """OCUR preceded by NSB. The NSB module is registered on the NETWORK
    (state-dict prefix 'nsb.'); OCUR's own parameters keep their names."""

    @classmethod
    def attach(cls, ocur: OCUR, nsb: NSB):
        if type(ocur) is not OCUR:
            raise ValueError("NSB is attached to the plain OCUR only")
        ocur.__class__ = cls
        object.__setattr__(ocur, "_nsb", nsb)     # plain reference, not a submodule
        object.__setattr__(ocur, "_last_xn", None)
        object.__setattr__(ocur, "_ctx", None)
        return ocur

    def forward(self, x_f, y_h, y_m, hsi_op):
        nsb, ctx = self.__dict__["_nsb"], self.__dict__["_ctx"]
        if isinstance(nsb, SUT):
            x_n, a = nsb(x_f, y_h, y_m, ctx.get("fl") if ctx is not None else None)
        else:
            x_n, a = nsb(x_f, y_h, y_m)
        object.__setattr__(self, "_last_xn", x_n)
        x_hat, b = super().forward(x_n, y_h, y_m, hsi_op)
        b.update(a)
        return x_hat, b


class PHCRNetN(PHCRNetX):
    def __init__(self, cfg: PHCRNConfig | dict | None = None):
        cfg = PHCRNConfig() if cfg is None else (PHCRNConfig.from_dict(cfg) if isinstance(cfg, dict) else cfg)
        if cfg.nsb:
            if not cfg.arch_lite or cfg.stages != 1 or cfg.ocur_freq or cfg.phys_gain:
                raise ValueError("NSB is defined on the lite model with one stage, plain OCUR, no phys_gain")
        super().__init__(cfg)                      # identical RNG use as PHCRNetX
        self.nsb = None
        if cfg.nsb:
            if self.ocur is None:
                raise ValueError("NSB needs OCUR")
            if cfg.nsb_variant not in ("nsb", "nst", "sut"):
                raise ValueError("nsb_variant must be 'nsb', 'nst' or 'sut'")
            if cfg.nsb_variant != "nsb" and not cfg.nsb_project:
                raise ValueError("NST / SUT are always confined to R3 (nsb_project must stay True)")
            if cfg.nsb_variant == "sut" and cfg.sut_ctx and self.rwdi is None:
                raise ValueError("SUT with sut_ctx reads F_l at the RWDI input; RWDI must be enabled")
            with torch.random.fork_rng(devices=[]):
                if cfg.nsb_variant == "nsb":
                    self.nsb = NSB(self.msi_op, len(cfg.msi_bands), cfg.scale, cfg.nsb_radius, cfg.nsb_dim,
                                   cfg.nsb_tau_init, cfg.nsb_sigma_init, cfg.nsb_phys, cfg.nsb_project,
                                   cfg.scalar_param_mult)
                elif cfg.nsb_variant == "sut":
                    self.nsb = SUT(self.msi_op, cfg.num_bands, len(cfg.msi_bands), cfg.channels, cfg.scale,
                                   cfg.sut_heads, cfg.sut_dim, cfg.sut_iters, cfg.sut_bank, cfg.sut_channels,
                                   cfg.sut_blocks, (8, 16), cfg.nsb_tau_init, cfg.nsb_phys, cfg.sut_ctx,
                                   cfg.scalar_param_mult)
                else:
                    self.nsb = NST(self.msi_op, cfg.num_bands, len(cfg.msi_bands), cfg.scale, cfg.nst_radius,
                                   cfg.nsb_dim, cfg.nst_heads, cfg.nsb_tau_init, cfg.nsb_phys,
                                   cfg.nst_channels, cfg.nst_refine_blocks, cfg.nst_window,
                                   cfg.scalar_param_mult)
            OCURN.attach(self.ocur, self.nsb)
            if isinstance(self.nsb, SUT) and cfg.sut_ctx:
                ctx: dict = {}
                object.__setattr__(self.ocur, "_ctx", ctx)

                def grab_fl(_mod, args):          # RWDI is called as rwdi(x, y_m, F_l[, gains])
                    ctx["fl"] = args[2]
                self.rwdi.register_forward_pre_hook(grab_fl)

    def forward(self, y_h: torch.Tensor, y_m: torch.Tensor) -> dict:
        out = super().forward(y_h, y_m)
        if self.nsb is not None:
            out["X_n"] = self.ocur.__dict__["_last_xn"] * self.cfg.data_scale
            object.__setattr__(self.ocur, "_last_xn", None)
            if self.ocur.__dict__.get("_ctx"):
                self.ocur.__dict__["_ctx"].clear()
        return out


def count_parameters_n(model: nn.Module) -> dict:
    out = count_parameters_x(model)
    out["nsb"] = sum(p.numel() for p in model.nsb.parameters()) if getattr(model, "nsb", None) is not None else 0
    return out
