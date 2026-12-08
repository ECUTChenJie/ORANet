"""PHCR-Net building blocks: SOGD, GSM, MSI encoder, LSCI, IHRM, RWDI, OCUR.

Every module works on tensors in *normalised* units (the model divides the data
by ``data_scale`` on entry), so learnable step sizes and residual scales are
independent of the dataset dynamic range.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .operators import HSIOperator, MSIOperator
from .wavelet import dwt_haar, idwt_haar


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
class LayerNorm2d(nn.Module):
    """LayerNorm over the channel axis of an NCHW tensor (per pixel)."""

    def __init__(self, c: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(c))
        self.bias = nn.Parameter(torch.zeros(c))
        self.eps = eps

    def forward(self, x):
        mu = x.mean(1, keepdim=True)
        var = (x - mu).pow(2).mean(1, keepdim=True)
        x = (x - mu) * torch.rsqrt(var + self.eps)
        return x * self.weight[:, None, None] + self.bias[:, None, None]


class BoundedStep(nn.Module):
    """Scalar step in (0, upper): upper * sigmoid(p). ``init`` is the initial ratio."""

    def __init__(self, upper: float, init_ratio: float = 0.5, learnable: bool = True, scalar_param_mult: float = 1.0):
        super().__init__()
        init_ratio = min(max(init_ratio, 1e-4), 1 - 1e-4)
        p = torch.tensor(math.log(init_ratio / (1 - init_ratio)), dtype=torch.float32)
        self.mult = float(scalar_param_mult)
        if self.mult <= 0 or not math.isfinite(self.mult):
            raise ValueError("scalar_param_mult must be positive and finite")
        if self.mult != 1.0:
            p = p / self.mult
        if learnable:
            self.p = nn.Parameter(p)
        else:
            self.register_buffer("p", p)
        self.upper = float(upper)

    def forward(self):
        return self.upper * torch.sigmoid(self.p if self.mult == 1.0 else self.mult * self.p)


class DWResidual(nn.Module):
    """x + PW(GELU(PW(DW3x3(x))))  -- light depth-wise residual block."""

    def __init__(self, c: int, expand: int = 2):
        super().__init__()
        self.dw = nn.Conv2d(c, c, 3, padding=1, groups=c)
        self.pw1 = nn.Conv2d(c, c * expand, 1)
        self.pw2 = nn.Conv2d(c * expand, c, 1)

    def forward(self, x):
        return x + self.pw2(F.gelu(self.pw1(self.dw(x))))


class DWFFN(nn.Module):
    """Depth-wise convolutional feed-forward network."""

    def __init__(self, c: int, expand: int = 2):
        super().__init__()
        h = c * expand
        self.fc1 = nn.Conv2d(c, h, 1)
        self.dw = nn.Conv2d(h, h, 3, padding=1, groups=h)
        self.fc2 = nn.Conv2d(h, c, 1)

    def forward(self, x):
        return self.fc2(F.gelu(self.dw(self.fc1(x))))


def conv_encoder(cin: int, c: int, down: int) -> nn.Sequential:
    """Conv3x3 (cin->c) at full resolution, then log2(down) stride-2 convs."""
    layers = [nn.Conv2d(cin, c, 3, padding=1), nn.GELU()]
    n = int(round(math.log2(down)))
    for i in range(n):
        layers.append(nn.Conv2d(c, c, 3, stride=2, padding=1))
        if i < n - 1:
            layers.append(nn.GELU())
    return nn.Sequential(*layers)


def upsample2x_bilinear(x: torch.Tensor) -> torch.Tensor:
    """Exact equivalent of F.interpolate(x, scale_factor=2, mode='bilinear',
    align_corners=False), written with slicing so its backward is deterministic
    on CUDA (upsample_bilinear2d_backward has no deterministic kernel).
    out[2i] = 0.25 x[i-1] + 0.75 x[i],  out[2i+1] = 0.75 x[i] + 0.25 x[i+1]  (edge-clamped)
    """
    def axis(t, dim):
        n = t.shape[dim]
        prev = torch.cat([t.narrow(dim, 0, 1), t.narrow(dim, 0, n - 1)], dim)
        nxt = torch.cat([t.narrow(dim, 1, n - 1), t.narrow(dim, n - 1, 1)], dim)
        even, odd = 0.25 * prev + 0.75 * t, 0.75 * t + 0.25 * nxt
        out = torch.stack([even, odd], dim + 1)
        shape = list(t.shape)
        shape[dim] = 2 * n
        return out.reshape(shape)
    return axis(axis(x, 2), 3)


# --------------------------------------------------------------------------- #
# SOGD
# --------------------------------------------------------------------------- #
class SOGD(nn.Module):
    """Spectral Observability-Guided Decoupling (method Eq. 3-5).

    X_corr = X_up + alpha * R^T (Y_M - R X_up),  alpha in (0, 1/||R||^2)
    F_obs  = E_obs(P_obs X_corr),  F_null = E_null(P_null X_up)
    F_0    = Conv1x1([F_obs; F_null])            -> [N, C, H/s, W/s]

    Ablation switches: ``projection`` (use P_obs/P_null or identity) and
    ``compensation`` (use X_corr or X_up in the observable branch). Both
    branches/encoders are always present so parameter counts are matched.
    """

    def __init__(self, msi_op: MSIOperator, B: int, C: int, scale: int,
                 projection: bool = True, compensation: bool = True,
                 alpha_init: float = 0.5, alpha_learnable: bool = True, scalar_param_mult: float = 1.0):
        super().__init__()
        self.msi_op = msi_op
        self.projection, self.compensation = projection, compensation
        self.alpha = BoundedStep(1.0 / msi_op.op_norm_sq, alpha_init, alpha_learnable, scalar_param_mult)
        self.enc_obs = conv_encoder(B, C, scale)
        self.enc_null = conv_encoder(B, C, scale)
        self.fuse = nn.Conv2d(2 * C, C, 1)

    def forward(self, x_up, y_m):
        aux = {}
        if self.compensation:
            alpha = self.alpha()
            x_corr = x_up + alpha * self.msi_op.adjoint(y_m - self.msi_op(x_up))
            aux["alpha"] = alpha.detach()
            aux["alpha_ratio"] = alpha.detach() / self.alpha.upper
        else:
            x_corr = x_up
        if self.projection:
            z_obs = self.msi_op.project_obs(x_corr)
            z_null = self.msi_op.project_null(x_up)
        else:
            z_obs, z_null = x_corr, x_up
        f_obs = self.enc_obs(z_obs)
        f_null = self.enc_null(z_null)
        f0 = self.fuse(torch.cat([f_obs, f_null], 1))
        return f0, f_obs, f_null, x_corr, aux


# --------------------------------------------------------------------------- #
# GSM
# --------------------------------------------------------------------------- #
class GSM(nn.Module):
    """g_c = 2 sigmoid(MLP([GAP(F_obs); GAP(F_null)])),  F_g = F_0 * g_c.

    The last MLP layer is zero-initialised so g_c == 1 at start (identity).
    """

    def __init__(self, C: int, reduction: int = 2):
        super().__init__()
        hid = max(C // reduction, 8)
        self.fc1 = nn.Linear(2 * C, hid)
        self.fc2 = nn.Linear(hid, C)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, f0, f_obs, f_null):
        s = torch.cat([f_obs.mean((2, 3)), f_null.mean((2, 3))], 1)  # [N, 2C]
        g = 2.0 * torch.sigmoid(self.fc2(F.gelu(self.fc1(s))))      # [N, C]
        return f0 * g[:, :, None, None], g.detach()


# --------------------------------------------------------------------------- #
# MSI feature encoder
# --------------------------------------------------------------------------- #
class MSIEncoder(nn.Module):
    """Conv3x3 -> [Down x2 -> DWResidual] * log2(s)  ->  F_M [N, C, H/s, W/s]."""

    def __init__(self, b: int, C: int, scale: int):
        super().__init__()
        self.head = nn.Conv2d(b, C, 3, padding=1)
        stages = []
        for _ in range(int(round(math.log2(scale)))):
            stages += [nn.Conv2d(C, C, 3, stride=2, padding=1), DWResidual(C)]
        self.body = nn.Sequential(*stages)

    def forward(self, y_m, return_pyramid=False):
        x = F.gelu(self.head(y_m))
        if not return_pyramid:
            return self.body(x)
        pyramid = [x]
        for i in range(0, len(self.body), 2):
            x = self.body[i + 1](self.body[i](x))
            pyramid.append(x)
        return x, pyramid


# --------------------------------------------------------------------------- #
# LSCI
# --------------------------------------------------------------------------- #
class WindowCrossAttention(nn.Module):
    """Non-overlapping window multi-head cross attention with relative position bias.

    Q from F_g, K/V from F_M. Inputs whose size is not a multiple of the window
    are zero-padded; padded *keys* are masked out (-inf) and padded queries are
    cropped, so padding never changes valid outputs.
    """

    def __init__(self, C: int, window: int = 8, heads: int = 4):
        super().__init__()
        assert C % heads == 0
        self.C, self.ws, self.heads = C, window, heads
        self.norm_q = LayerNorm2d(C)
        self.norm_kv = LayerNorm2d(C)
        self.q = nn.Linear(C, C)
        self.kv = nn.Linear(C, 2 * C)
        self.proj = nn.Linear(C, C)
        self.rpb = nn.Parameter(torch.zeros((2 * window - 1) ** 2, heads))
        nn.init.trunc_normal_(self.rpb, std=0.02)
        coords = torch.stack(torch.meshgrid(torch.arange(window), torch.arange(window), indexing="ij")).flatten(1)
        rel = (coords[:, :, None] - coords[:, None, :]).permute(1, 2, 0) + (window - 1)
        self.register_buffer("rp_index", rel[..., 0] * (2 * window - 1) + rel[..., 1], persistent=False)
        # one-hot gather matrix: bias = onehot @ rpb. Its backward is a matmul, which is
        # deterministic on CUDA (index/gather backward uses atomic index_add).
        onehot = F.one_hot(self.rp_index.view(-1), (2 * window - 1) ** 2).float()
        self.register_buffer("rp_onehot", onehot, persistent=False)

    def _partition(self, x):  # [N, C, H, W] -> [N*nW, ws*ws, C]
        N, C, H, W = x.shape
        ws = self.ws
        x = x.view(N, C, H // ws, ws, W // ws, ws).permute(0, 2, 4, 3, 5, 1)
        return x.reshape(-1, ws * ws, C)

    def _reverse(self, x, N, H, W):  # inverse of _partition
        ws = self.ws
        x = x.view(N, H // ws, W // ws, ws, ws, -1).permute(0, 5, 1, 3, 2, 4)
        return x.reshape(N, -1, H, W)

    def forward(self, fq, fkv):
        N, C, H, W = fq.shape
        ws = self.ws
        ph, pw = (-H) % ws, (-W) % ws
        q_in, kv_in = self.norm_q(fq), self.norm_kv(fkv)
        if ph or pw:
            q_in = F.pad(q_in, (0, pw, 0, ph))
            kv_in = F.pad(kv_in, (0, pw, 0, ph))
        Hp, Wp = H + ph, W + pw
        qw = self._partition(q_in)                       # [nB, L, C]
        kvw = self._partition(kv_in)
        nB, L, _ = qw.shape
        hd = C // self.heads
        q = self.q(qw).view(nB, L, self.heads, hd).transpose(1, 2)
        k, v = self.kv(kvw).view(nB, L, 2, self.heads, hd).permute(2, 0, 3, 1, 4)
        bias = (self.rp_onehot @ self.rpb).view(L, L, self.heads).permute(2, 0, 1).unsqueeze(0)  # [1,h,L,L]
        # explicit attention in fp32 (softmax subtracts the row max -> stable); avoids the
        # fused SDPA kernels whose backward is non-deterministic under deterministic mode.
        ct = torch.promote_types(q.dtype, torch.float32)  # fp32 (or fp64 in tests)
        attn = torch.matmul(q.to(ct) * (hd ** -0.5), k.to(ct).transpose(-2, -1)) + bias.to(ct)
        if ph or pw:
            valid = torch.zeros(1, 1, Hp, Wp, device=fq.device)
            valid[..., :H, :W] = 1
            kmask = self._partition(valid).view(-1, 1, 1, L).repeat(N, 1, 1, 1)  # [nB,1,1,L]
            attn = attn.masked_fill(kmask == 0, float("-inf"))  # every window has >=1 valid key
        out = torch.matmul(attn.softmax(-1), v.to(ct)).to(q.dtype)
        out = self.proj(out.transpose(1, 2).reshape(nB, L, C))
        out = self._reverse(out, N, Hp, Wp)
        return out[..., :H, :W]


class LSCI(nn.Module):
    """Local Structural Cross-modal Interaction.

    mode = 'attn_gate' (full):  G_l = sigmoid(psi_g([F_g; F_M]))
                                F_t = F_g + gamma * G_l * F_cross
    mode = 'attn'            :  G_l = 1
    mode = 'concat'          :  F_cross = Conv1x1([F_g; F_M]) (no attention, no gate)
    always                   :  F_l = F_t + DWFFN(LN(F_t))
    """

    def __init__(self, C: int, window: int = 8, heads: int = 4, mode: str = "attn_gate",
                 gamma_init: float = 0.1, ffn_expand: int = 2, scalar_param_mult: float = 1.0):
        super().__init__()
        assert mode in ("attn_gate", "attn", "concat")
        self.mode = mode
        if mode == "concat":
            self.mix = nn.Conv2d(2 * C, C, 1)
        else:
            self.attn = WindowCrossAttention(C, window, heads)
        if mode == "attn_gate":
            self.gate = nn.Sequential(nn.Conv2d(2 * C, C // 2, 1), nn.GELU(),
                                      nn.Conv2d(C // 2, 1, 3, padding=1))
        self.scalar_param_mult = scalar_param_mult
        self.gamma = nn.Parameter(torch.tensor(float(gamma_init)) / scalar_param_mult)
        self.norm = LayerNorm2d(C)
        self.ffn = DWFFN(C, ffn_expand)

    def forward(self, fg, fm):
        aux = {}
        if self.mode == "concat":
            fcross = self.mix(torch.cat([fg, fm], 1))
            g = None
        else:
            fcross = self.attn(fg, fm)
            g = torch.sigmoid(self.gate(torch.cat([fg, fm], 1))) if self.mode == "attn_gate" else None
        gamma = self.gamma if self.scalar_param_mult == 1.0 else self.scalar_param_mult * self.gamma
        ft = fg + gamma * (fcross if g is None else g * fcross)
        fl = ft + self.ffn(self.norm(ft))
        aux["gamma"] = gamma.detach()
        if g is not None:
            aux["gate_mean"] = g.detach().mean()
        return fl, aux


# --------------------------------------------------------------------------- #
# IHRM
# --------------------------------------------------------------------------- #
class IHRM(nn.Module):
    """Delta X_c = Conv3x3^{C_r -> B}(H_up(F_l)),  X_c = X_up + Delta X_c (outside).

    H_up: log2(s) x [Upsample x2 -> Conv3x3 + GN + GELU]. The output conv has
    no normalisation / activation and a near-zero initialisation (std 1e-5):
    with PyTorch's default init it injected ~1.6 L1 (0..255 units) of noise into
    X_c at step 0 (X_c worse than bicubic); near-zero keeps X_c ~= X_up while
    still passing gradients to the trunk from the first update. X_up is *not* an input of the conv trunk.
    """

    def __init__(self, C: int, B: int, scale: int, c_r: int | None = None,
                 upsample: str = "pixelshuffle", gn_groups: int = 8, out_init_std: float = 1e-5, msi_skip: bool = False):
        super().__init__()
        c_r = c_r or C
        stages, cin = [], C
        self.msi_skip = msi_skip
        self.stage_ends, skip_channels = [], []
        for i in range(int(round(math.log2(scale)))):
            cout = c_r if i == int(round(math.log2(scale))) - 1 else C
            if upsample == "pixelshuffle":
                stages += [nn.Conv2d(cin, cin * 4, 1), nn.PixelShuffle(2)]
            elif upsample == "bilinear":
                stages += [nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)]
            else:
                raise ValueError(upsample)
            stages += [nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(gn_groups, cout), nn.GELU()]
            cin = cout
            self.stage_ends.append(len(stages))
            skip_channels.append(cout)
        self.up = nn.Sequential(*stages)
        self.out = nn.Conv2d(c_r, B, 3, padding=1)
        nn.init.normal_(self.out.weight, std=out_init_std)
        nn.init.zeros_(self.out.bias)

        if msi_skip:
            # Do not consume the shared-weight initialization RNG stream.
            with torch.random.fork_rng(devices=[]):
                self.skip_proj = nn.ModuleList([nn.Conv2d(C, c, 1) for c in skip_channels])
                for proj in self.skip_proj:
                    nn.init.zeros_(proj.weight)
                    nn.init.zeros_(proj.bias)

    def forward(self, fl, skips=None):
        if not self.msi_skip:
            return self.out(self.up(fl))
        if skips is None or len(skips) != len(self.stage_ends) + 1:
            raise ValueError("MSI skip pyramid is required")
        x, start = fl, 0
        for i, end in enumerate(self.stage_ends):
            for j in range(start, end):
                x = self.up[j](x)
            skip = skips[-2-i]
            if skip.shape[-2:] != x.shape[-2:]:
                raise ValueError("MSI skip spatial size mismatch")
            x = x + self.skip_proj[i](skip)
            start = end
        return self.out(x)


# --------------------------------------------------------------------------- #
# RWDI
# --------------------------------------------------------------------------- #
class RWDI(nn.Module):
    """Residual-guided Wavelet Detail Injection.

    E_M = Y_M - A_M(X_c);  (E_LL, E_LH, E_HL, E_HH) = DWT(E_M)
    T_s = phi_s(E_s)                 b -> B   (s in LH, HL, HH)
    G_s = sigmoid(psi_s([U_2(F_l); E_s]))     B x H/2 x W/2
    X_f = X_c + beta * IDWT(0, G_LH T_LH, G_HL T_HL, G_HH T_HH)

    mode: 'residual_gate' (full) | 'residual' (G_s = 1) | 'direct' (DWT of Y_M
    instead of the residual, with gate). psi_s's first 1x1 layer is applied to
    F_l *before* the bilinear x2 upsampling: 1x1 conv and bilinear interpolation
    are both linear and commute, so this equals psi_s([U_2(F_l); E_s]) exactly
    while saving memory.
    """

    def __init__(self, msi_op: MSIOperator, b: int, B: int, C: int, mode: str = "residual_gate",
                 hidden: int = 32, beta_init: float = 1.0, out_init_std: float = 1e-5, scalar_param_mult: float = 1.0, capture_maps: bool = False):
        super().__init__()
        assert mode in ("residual_gate", "residual", "direct")
        self.msi_op, self.mode = msi_op, mode
        self.capture_maps = capture_maps
        self.last_validation_maps = {}
        self.phi = nn.ModuleList([nn.Sequential(nn.Conv2d(b, hidden, 3, padding=1), nn.GELU(),
                                                nn.Conv2d(hidden, B, 1)) for _ in range(3)])
        for seq in self.phi:  # near-zero candidate details at start (X_f ~= X_c)
            nn.init.normal_(seq[-1].weight, std=out_init_std)
            nn.init.zeros_(seq[-1].bias)
        self.use_gate = mode in ("residual_gate", "direct")
        if self.use_gate:
            self.psi_f = nn.ModuleList([nn.Conv2d(C, hidden, 1) for _ in range(3)])
            self.psi_e = nn.ModuleList([nn.Conv2d(b, hidden, 1, bias=False) for _ in range(3)])
            self.psi_out = nn.ModuleList([nn.Conv2d(hidden, B, 3, padding=1) for _ in range(3)])
        self.scalar_param_mult = scalar_param_mult
        self.beta = nn.Parameter(torch.tensor(float(beta_init)) / scalar_param_mult)

    def forward(self, x_c, y_m, fl):
        if self.capture_maps and not self.training:
            self.last_validation_maps = {}
        H, W = x_c.shape[-2:]
        src = y_m if self.mode == "direct" else y_m - self.msi_op(x_c)
        _, lh, hl, hh = dwt_haar(src)
        h2, w2 = lh.shape[-2:]
        coeffs, gates, diagnostics = [], [], {}
        for i, e in enumerate((lh, hl, hh)):
            t = self.phi[i](e)
            if self.use_gate:
                f = self.psi_f[i](fl)
                f = upsample2x_bilinear(f) if f.shape[-2:] != (h2, w2) else f
                if f.shape[-2:] != (h2, w2):  # non-x4 scales: generic (non-deterministic bwd)
                    f = F.interpolate(f, size=(h2, w2), mode="bilinear", align_corners=False)
                g = torch.sigmoid(self.psi_out[i](F.gelu(f + self.psi_e[i](e))))
                t = g * t
                gates.append(g.detach().mean())
                if self.capture_maps and not self.training:
                    self.last_validation_maps[("LH","HL","HH")[i]] = g.detach().mean(1).cpu()
                if not self.training and not torch.jit.is_tracing():
                    qs = torch.quantile(g.detach().flatten(), g.new_tensor([.05,.25,.5,.75,.95]))
                    for q, v in zip((5,25,50,75,95), qs):
                        diagnostics[f"rwdi_{('LH','HL','HH')[i]}_q{q}"] = v
            coeffs.append(t)
        detail = idwt_haar(None, *coeffs, out_size=(H, W))
        beta = self.beta if self.scalar_param_mult == 1.0 else self.scalar_param_mult * self.beta
        x_f = x_c + beta * detail
        aux = {"beta": beta.detach(), **diagnostics}
        if self.capture_maps and not self.training:
            self.last_validation_maps["increment_signed"] = (beta * detail).detach().mean(1).cpu()
            self.last_validation_maps["increment_abs"] = (beta * detail).detach().abs().mean(1).cpu()
        if not self.training:
            aux["rwdi_increment_mean_abs"] = (beta * detail).detach().abs().mean()
        if gates:
            aux["rwdi_gate_mean"] = torch.stack(gates).mean()
        return x_f, aux


# --------------------------------------------------------------------------- #
# OCUR
# --------------------------------------------------------------------------- #
class OCUR(nn.Module):
    """One data-consistency gradient step with both sensors.

    X_hat = X_f + eta_H A_H^*(Y_H - A_H X_f) + eta_M R^T (Y_M - R X_f)
    eta_H in (0, 1/||A_H||^2), eta_M in (0, 1/||R||^2). With these bounds the
    linear part (I - eta_H A_H^*A_H - eta_M R^T R) has spectral radius <= 1
    (non-expansive). No monotone-decrease guarantee is claimed for each
    individual residual.
    mode: 'learned' | 'fixed' (eta = init ratio * bound, not trained).
    """

    def __init__(self, msi_op: MSIOperator, mode: str = "learned",
                 eta_h_init: float = 0.5, eta_m_init: float = 0.5, scalar_param_mult: float = 1.0, joint_bound: bool = False):
        super().__init__()
        assert mode in ("learned", "fixed")
        self.msi_op = msi_op
        learn = mode == "learned"
        # ratios in (0,1); the absolute bound 1/||A||^2 is applied per operator
        self.joint_bound = joint_bound
        if joint_bound:
            if not (0 < eta_m_init < 1 and 0 < eta_h_init < 2 - eta_m_init):
                raise ValueError("initial joint ratios must be positive and sum to less than 2")
            eta_h_init = eta_h_init / (2 - eta_m_init)
        self.eta_h = BoundedStep(1.0, eta_h_init, learn, scalar_param_mult)
        self.eta_m = BoundedStep(1.0, eta_m_init, learn, scalar_param_mult)

    def forward(self, x_f, y_h, y_m, hsi_op: HSIOperator):
        r_h = y_h - hsi_op(x_f)
        r_m = y_m - self.msi_op(x_f)
        if self.joint_bound:
            # Keep the strict joint inequality even when sigmoid saturates in fp32.
            eps = 4 * torch.finfo(self.eta_m.p.dtype).eps
            am = self.eta_m().clamp(eps, 1 - eps)
            ah = (2 - am) * self.eta_h().clamp(eps, 1 - eps)
        else:
            ah, am = self.eta_h(), self.eta_m()
        eh = ah / hsi_op.op_norm_sq
        em = am / self.msi_op.op_norm_sq
        x_hat = x_f + eh * hsi_op.adjoint(r_h) + em * self.msi_op.adjoint(r_m)
        return x_hat, {"eta_H": eh.detach(), "eta_M": em.detach(),
                       "eta_H_ratio": ah.detach(), "eta_M_ratio": am.detach()}
