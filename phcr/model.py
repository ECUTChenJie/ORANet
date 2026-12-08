"""PHCR-Net: Physics-Guided Hybrid Cross-Modal Reconstruction Network.

Forward graph (tensor sizes for Houston: B=144, b=5, H=W=128, s=4, C=64):

  Y_H [N,B,h,w] --bicubic x s--> X_up [N,B,H,W]
  SOGD(X_up, Y_M)          -> F_0, F_obs, F_null [N,C,H/s,W/s], X_corr [N,B,H,W]
  GSM(F_0, F_obs, F_null)  -> F_g [N,C,H/s,W/s]
  MSIEncoder(Y_M)          -> F_M [N,C,H/s,W/s]
  LSCI(F_g, F_M)           -> F_l [N,C,H/s,W/s]
  IHRM(F_l)                -> Delta X_c;   X_c = X_up + Delta X_c   [N,B,H,W]
  RWDI(X_c, Y_M, F_l)      -> X_f [N,B,H,W]
  OCUR(X_f, Y_H, Y_M)      -> X_hat [N,B,H,W]

GSM + LSCI + IHRM + RWDI together form PAHIT.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .modules import GSM, IHRM, LSCI, OCUR, RWDI, SOGD, MSIEncoder
from .operators import HSIOperator, MSIOperator, band_selection_srf


@dataclass
class PHCRConfig:
    num_bands: int = 144                      # B
    msi_bands: Sequence[int] = (0, 36, 72, 108, 143)  # band-selection SRF rows
    srf_matrix: list | None = None            # optional general SRF; legacy branch unchanged
    scale: int = 4                            # s
    psf_ksize: int = 7
    psf_sigma: float = 2.0
    data_scale: float = 255.0                 # inputs are divided by this internally
    channels: int = 64                        # C
    upsample_input: str = "bicubic"           # X_up
    ocur_joint_bound: bool = False
    export_validation_maps: bool = False
    scalar_param_mult: float = 1.0
    ihrm_msi_skip: bool = False
    # SOGD
    sogd_projection: bool = True
    sogd_compensation: bool = True
    sogd_alpha_init: float = 0.5              # ratio of the bound 1/||R||^2
    sogd_alpha_learnable: bool = True
    # GSM
    use_gsm: bool = True
    gsm_reduction: int = 2
    # LSCI
    lsci_mode: str = "attn_gate"              # attn_gate | attn | concat
    window: int = 8
    heads: int = 4
    lsci_gamma_init: float = 0.1
    lsci_depth: int = 1                       # number of LSCI blocks (doc: 1)
    # IHRM
    ihrm_upsample: str = "pixelshuffle"       # pixelshuffle | bilinear
    ihrm_cr: int = 0                          # 0 -> C
    # RWDI
    rwdi_mode: str = "residual_gate"          # none | direct | residual | residual_gate
    rwdi_hidden: int = 32
    rwdi_beta_init: float = 1.0
    # OCUR
    ocur_mode: str = "learned"                # none | fixed | learned
    ocur_eta_h_init: float = 0.5              # ratio of 1/||A_H||^2
    ocur_eta_m_init: float = 0.5              # ratio of 1/||R||^2

    @classmethod
    def from_dict(cls, d: dict) -> "PHCRConfig":
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise KeyError(f"unknown model config keys: {sorted(unknown)}")
        return cls(**d)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["msi_bands"] = list(d["msi_bands"])
        return d


class PHCRNet(nn.Module):
    def __init__(self, cfg: PHCRConfig | dict | None = None):
        super().__init__()
        cfg = PHCRConfig() if cfg is None else (PHCRConfig.from_dict(cfg) if isinstance(cfg, dict) else cfg)
        self.cfg = cfg
        B, C, s = cfg.num_bands, cfg.channels, cfg.scale
        b = len(cfg.msi_bands)
        self.msi_op = MSIOperator(band_selection_srf(cfg.msi_bands, B)) if cfg.srf_matrix is None else MSIOperator(cfg.srf_matrix)
        self._hsi_ops: dict = {}

        self.sogd = SOGD(self.msi_op, B, C, s, cfg.sogd_projection, cfg.sogd_compensation,
                         cfg.sogd_alpha_init, cfg.sogd_alpha_learnable, cfg.scalar_param_mult)
        self.gsm = GSM(C, cfg.gsm_reduction) if cfg.use_gsm else None
        self.msi_enc = MSIEncoder(b, C, s)
        self.lsci = nn.ModuleList([LSCI(C, cfg.window, cfg.heads, cfg.lsci_mode, cfg.lsci_gamma_init, scalar_param_mult=cfg.scalar_param_mult)
                                   for _ in range(cfg.lsci_depth)])
        self.ihrm = IHRM(C, B, s, cfg.ihrm_cr or C, cfg.ihrm_upsample, msi_skip=cfg.ihrm_msi_skip)
        self.rwdi = (RWDI(self.msi_op, b, B, C, cfg.rwdi_mode, cfg.rwdi_hidden, cfg.rwdi_beta_init, scalar_param_mult=cfg.scalar_param_mult, capture_maps=cfg.export_validation_maps)
                     if cfg.rwdi_mode != "none" else None)
        self.ocur = (OCUR(self.msi_op, cfg.ocur_mode, cfg.ocur_eta_h_init, cfg.ocur_eta_m_init, cfg.scalar_param_mult, joint_bound=cfg.ocur_joint_bound)
                     if cfg.ocur_mode != "none" else None)

    # ------------------------------------------------------------------ #
    def hsi_op(self, H: int, W: int, device) -> HSIOperator:
        key = (H, W, str(device))
        op = self._hsi_ops.get(key)
        if op is None:
            op = HSIOperator((H, W), self.cfg.scale, self.cfg.psf_ksize, self.cfg.psf_sigma).to(device)
            self._hsi_ops[key] = op
        return op

    def upsample(self, y_h: torch.Tensor) -> torch.Tensor:
        return F.interpolate(y_h, scale_factor=self.cfg.scale, mode=self.cfg.upsample_input,
                             align_corners=False)

    def forward(self, y_h: torch.Tensor, y_m: torch.Tensor) -> dict:
        """y_h: [N,B,h,w], y_m: [N,b,H,W] in data units. Returns data-unit outputs."""
        k = self.cfg.data_scale
        s = self.cfg.scale
        N, B, h, w = y_h.shape
        H, W = y_m.shape[-2:]
        if (H, W) != (h * s, w * s):
            raise ValueError(f"inconsistent sizes: Y_H {tuple(y_h.shape)}, Y_M {tuple(y_m.shape)}, s={s}")
        yh, ym = y_h / k, y_m / k
        aux = {}
        x_up = self.upsample(yh)
        f0, f_obs, f_null, x_corr, a = self.sogd(x_up, ym)
        aux.update(a)
        if self.gsm is not None:
            fg, g = self.gsm(f0, f_obs, f_null)
            aux["gsm_g_mean"], aux["gsm_g_std"] = g.mean(), g.std()
        else:
            fg = f0
        skips = None
        if self.cfg.ihrm_msi_skip:
            fm, skips = self.msi_enc(ym, return_pyramid=True)
        else:
            fm = self.msi_enc(ym)
        fl = fg
        for i, blk in enumerate(self.lsci):
            fl, a = blk(fl, fm)
            aux.update({f"{kk}_{i}" if len(self.lsci) > 1 else kk: v for kk, v in a.items()})
        x_c = x_up + self.ihrm(fl, skips)
        if self.rwdi is not None:
            x_f, a = self.rwdi(x_c, ym, fl)
            aux.update(a)
        else:
            x_f = x_c
        if self.ocur is not None:
            x_hat, a = self.ocur(x_f, yh, ym, self.hsi_op(H, W, y_h.device))
            aux.update(a)
        else:
            x_hat = x_f
        return {"X_hat": x_hat * k, "X_f": x_f * k, "X_c": x_c * k, "X_up": x_up * k,
                "X_corr": x_corr * k, "aux": aux}


def count_parameters(model: nn.Module) -> dict:
    out = {"total": sum(p.numel() for p in model.parameters() if p.requires_grad)}
    for name in ("sogd", "gsm", "msi_enc", "lsci", "ihrm", "rwdi", "ocur"):
        m = getattr(model, name, None)
        out[name] = sum(p.numel() for p in m.parameters()) if m is not None else 0
    return out
