"""Joint loss of PHCR-Net (method doc Sec. 3.4).

L_total = L_rec + la*L_aux + ls*L_SAM + lo*L_obs + lf*L_HF

All image-domain L1 terms (rec, aux, obs, hf) are mean absolute errors in the
SAME data units as the frozen protocol (Houston: 0..255), so L_rec alone is
exactly the LGCT training loss `F.l1_loss(pred, ref)`. (Dividing by 255 would
shrink gradients 255x relative to Adam's eps=1e-8.) L_SAM is in radians (the
evaluation SAM is reported in degrees); its weight absorbs the unit difference.
Each term is an independent function and is skipped when its weight is 0.
"""
from __future__ import annotations

from dataclasses import dataclass, fields

import torch

from .operators import HSIOperator, MSIOperator
from .wavelet import high_bands


@dataclass
class LossConfig:
    w_aux: float = 0.0
    w_sam: float = 0.0
    w_obs: float = 0.0
    w_hf: float = 0.0
    sam_eps: float = 1e-8
    sam_delta: float = 1e-7

    @classmethod
    def from_dict(cls, d: dict) -> "LossConfig":
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise KeyError(f"unknown loss config keys: {sorted(unknown)}")
        return cls(**d)


def l1(a, b):
    return (a - b).abs().mean()


def sam_loss(x_hat, x_ref, eps: float = 1e-8, delta: float = 1e-7):
    """Mean spectral angle (radians) over pixels; acos input clipped to [-1+d, 1-d].

    Computed in float64 (acos near 1 is ill-conditioned in fp32). Norms use
    sqrt(sum x^2 + eps^2) so the gradient is finite for all-zero spectra.
    """
    x_hat, x_ref = x_hat.double(), x_ref.double()
    dot = (x_hat * x_ref).sum(1)
    nh = torch.sqrt((x_hat * x_hat).sum(1) + eps * eps)
    nr = torch.sqrt((x_ref * x_ref).sum(1) + eps * eps)
    den = nh * nr + eps
    cos = (dot / den).clamp(-1 + delta, 1 - delta)
    return torch.acos(cos).mean().float()


def obs_loss(x_hat, y_h, y_m, hsi_op: HSIOperator, msi_op: MSIOperator):
    """|A_H(X)-Y_H|_1/(Bhw) + |R X - Y_M|_1/(bHW)."""
    return l1(hsi_op(x_hat), y_h) + l1(msi_op(x_hat), y_m)


def hf_loss(x_hat, y_m, msi_op: MSIOperator):
    """(1/3) sum_q |W_q(R X) - W_q(Y_M)|_1 / (b H/2 W/2),  q in {LH, HL, HH}."""
    a = high_bands(msi_op(x_hat))
    b = high_bands(y_m)
    return sum(l1(p, q) for p, q in zip(a, b)) / 3.0


class PHCRLoss:
    def __init__(self, cfg: LossConfig | dict | None = None):
        cfg = LossConfig() if cfg is None else (LossConfig.from_dict(cfg) if isinstance(cfg, dict) else cfg)
        self.cfg = cfg

    def __call__(self, out: dict, x_gt, y_h, y_m, hsi_op: HSIOperator, msi_op: MSIOperator):
        c = self.cfg
        xh, xg = out["X_hat"], x_gt
        terms = {"rec": l1(xh, xg)}
        if c.w_aux > 0:
            terms["aux"] = l1(out["X_c"], xg)
        if c.w_sam > 0:
            terms["sam"] = sam_loss(xh, xg, c.sam_eps, c.sam_delta)
        if c.w_obs > 0:
            terms["obs"] = obs_loss(xh, y_h, y_m, hsi_op, msi_op)
        if c.w_hf > 0:
            terms["hf"] = hf_loss(xh, y_m, msi_op)
        weights = {"rec": 1.0, "aux": c.w_aux, "sam": c.w_sam, "obs": c.w_obs, "hf": c.w_hf}
        weighted = {n: weights[n] * v for n, v in terms.items()}
        total = sum(weighted.values())
        log = {f"loss_{n}": v.detach() for n, v in terms.items()}
        log.update({f"wloss_{n}": v.detach() for n, v in weighted.items()})
        return total, log
