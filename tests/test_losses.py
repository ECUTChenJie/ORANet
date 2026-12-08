"""Loss stability: finite values / gradients, zero at the optimum, edge cases."""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from phcr.losses import PHCRLoss, hf_loss, obs_loss, sam_loss  # noqa: E402
from phcr.operators import HSIOperator, MSIOperator, band_selection_srf  # noqa: E402

BANDS = [0, 36, 72, 108, 143]


def _setup(scale=255.0):
    g = torch.Generator().manual_seed(0)
    x = torch.rand(2, 144, 32, 32, generator=g, dtype=torch.float64) * scale
    hop, mop = HSIOperator((32, 32), 4), MSIOperator(band_selection_srf(BANDS, 144))
    return x, hop(x), mop(x), hop, mop


def test_losses_zero_at_ground_truth():
    x, y_h, y_m, hop, mop = _setup(1.0)
    assert obs_loss(x, y_h, y_m, hop, mop) < 1e-12
    assert hf_loss(x, y_m, mop) < 1e-12
    assert sam_loss(x, x) < 1e-3  # floor = acos(1 - delta)


def test_sam_matches_degrees_definition():
    x, *_ = _setup(1.0)
    y = x + 0.05 * torch.randn_like(x)
    xs, ys = x.numpy(), y.numpy()
    cos = (xs * ys).sum(1) / (np.linalg.norm(xs, axis=1) * np.linalg.norm(ys, axis=1))
    ref = np.degrees(np.arccos(np.clip(cos, -1, 1))).mean()
    assert abs(np.degrees(sam_loss(y, x).item()) - ref) < 1e-4


def test_sam_edge_cases_finite():
    x = torch.zeros(1, 10, 4, 4, requires_grad=True)  # all-zero spectra
    ref = torch.rand(1, 10, 4, 4)
    loss = sam_loss(x, ref)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(x.grad).all()
    x2 = ref.clone().requires_grad_(True)  # identical spectra (cos clipped)
    sam_loss(x2, ref).backward()
    assert torch.isfinite(x2.grad).all()
    x3 = (-ref).clone().requires_grad_(True)  # opposite spectra
    sam_loss(x3, ref).backward()
    assert torch.isfinite(x3.grad).all()


def test_joint_loss_finite_grads_and_logging():
    x, y_h, y_m, hop, mop = _setup(255.0)
    x32, y_h32, y_m32 = x.float(), y_h.float(), y_m.float()
    pred = (x32 + 2 * torch.randn_like(x32)).requires_grad_(True)
    coarse = (x32 + 3 * torch.randn_like(x32)).requires_grad_(True)
    crit = PHCRLoss(dict(w_aux=0.5, w_sam=0.1, w_obs=0.1, w_hf=0.1))
    total, log = crit({"X_hat": pred, "X_c": coarse}, x32, y_h32, y_m32, hop, mop)
    total.backward()
    assert torch.isfinite(total) and torch.isfinite(pred.grad).all() and torch.isfinite(coarse.grad).all()
    for k in ("rec", "aux", "sam", "obs", "hf"):
        assert f"loss_{k}" in log and f"wloss_{k}" in log
    # L1 terms are in data units: L_rec equals torch's l1_loss used by the LGCT protocol
    assert torch.allclose(log["loss_rec"], torch.nn.functional.l1_loss(pred, x32).detach())


def test_disabled_terms_not_computed():
    x, y_h, y_m, hop, mop = _setup(255.0)
    crit = PHCRLoss({})
    _, log = crit({"X_hat": x, "X_c": x}, x, y_h, y_m, hop, mop)
    assert set(log) == {"loss_rec", "wloss_rec"}


if __name__ == "__main__":
    from run_all import run_module
    sys.exit(run_module(sys.modules[__name__]))
