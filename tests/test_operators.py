"""SRF projection, HSI/MSI forward-vs-OpenCV and adjoint inner-product tests."""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from phcr.operators import (HSIOperator, MSIOperator, band_selection_srf,  # noqa: E402
                            cv2_linear_resize_matrix, srf_subspace)

HOUSTON_BANDS = [0, 36, 72, 108, 143]


def _simulated_broadband_srf(b=4, B=60, seed=0):
    """Only for testing generality of the projection code (never used for data)."""
    rng = np.random.default_rng(seed)
    centers = np.linspace(5, B - 5, b)
    x = np.arange(B)[None]
    R = np.exp(-0.5 * ((x - centers[:, None]) / rng.uniform(3, 8, (b, 1))) ** 2)
    return R / R.sum(1, keepdims=True)


def test_srf_projection_properties():
    for R in (band_selection_srf(HOUSTON_BANDS, 144), _simulated_broadband_srf()):
        Vr, Po, Pn, S = srf_subspace(R)
        B = R.shape[1]
        assert Vr.shape == (B, np.linalg.matrix_rank(R))
        assert np.abs(Po - Po.T).max() < 1e-12, "P_obs not symmetric"
        assert np.abs(Po @ Po - Po).max() < 1e-12, "P_obs not idempotent"
        assert np.abs(Pn @ Pn - Pn).max() < 1e-12, "P_null not idempotent"
        assert np.abs(Po + Pn - np.eye(B)).max() < 1e-12, "P_obs + P_null != I"
        assert np.abs(R @ Pn).max() < 1e-12, "R P_null != 0"
        assert np.abs(R @ Po - R).max() < 1e-12, "R P_obs != R"
        assert np.abs(Po @ Pn).max() < 1e-12, "subspaces not orthogonal"
    R = band_selection_srf(HOUSTON_BANDS, 144)
    _, Po, _, S = srf_subspace(R)
    assert np.allclose(np.diag(Po)[HOUSTON_BANDS], 1) and np.isclose(np.trace(Po), 5)
    assert np.allclose(S, 1.0)


def test_msi_operator_torch():
    R = band_selection_srf(HOUSTON_BANDS, 144)
    op = MSIOperator(R).double()
    x = torch.randn(2, 144, 9, 7, dtype=torch.float64)
    y = op(x)
    assert torch.equal(y, x[:, HOUSTON_BANDS])
    assert torch.allclose(op(op.project_null(x)), torch.zeros_like(y), atol=1e-12)
    assert torch.allclose(op.project_obs(x) + op.project_null(x), x, atol=1e-12)


def _inner_product_rel_err(A, At, xs, es):
    """|<A x, e> - <x, A* e>| / (||A x|| ||e||): scale-aware, robust to cancellation."""
    ax = A(xs)
    lhs = (ax * es).sum().double().item()
    rhs = (xs * At(es)).sum().double().item()
    return abs(lhs - rhs) / max((ax.double().norm() * es.double().norm()).item(), 1e-30)


def test_adjoint_msi():
    for R in (band_selection_srf(HOUSTON_BANDS, 144), _simulated_broadband_srf(5, 144)):
        op = MSIOperator(R)
        for dt, tol in ((torch.float64, 1e-12), (torch.float32, 1e-5)):
            g = torch.Generator().manual_seed(0)
            x = torch.randn(2, 144, 16, 16, dtype=dt, generator=g)
            e = torch.randn(2, R.shape[0], 16, 16, dtype=dt, generator=g)
            err = _inner_product_rel_err(op, op.adjoint, x, e)
            assert err < tol, f"MSI adjoint rel err {err} ({dt})"


def test_adjoint_hsi():
    for size, s in (((128, 128), 4), ((96, 64), 4), ((64, 64), 2), ((40, 56), 8)):
        op = HSIOperator(size, s)
        h, w = size[0] // s, size[1] // s
        for dt, tol in ((torch.float64, 1e-12), (torch.float32, 1e-5)):
            g = torch.Generator().manual_seed(1)
            x = torch.randn(2, 6, *size, dtype=dt, generator=g)
            e = torch.randn(2, 6, h, w, dtype=dt, generator=g)
            err = _inner_product_rel_err(op, op.adjoint, x, e)
            assert err < tol, f"HSI adjoint rel err {err} size={size} s={s} ({dt})"


def test_hsi_operator_norm():
    """op_norm_sq equals the largest squared singular value of the dense A_H."""
    for size, s in (((32, 32), 4), ((32, 24), 2)):
        op = HSIOperator(size, s)
        H, W = size
        eye = torch.eye(H * W, dtype=torch.float64).view(H * W, 1, H, W)
        A = op(eye).reshape(H * W, -1).T  # (hw) x (HW) dense matrix
        smax = torch.linalg.svdvals(A).max().item()
        assert abs(smax ** 2 - op.op_norm_sq) / op.op_norm_sq < 1e-10, (smax ** 2, op.op_norm_sq)
    # DC gain: a constant HR image maps to the same constant -> ||A||^2 ~ 1/s^2
    op = HSIOperator((128, 128), 4)
    assert 1 / 16 <= op.op_norm_sq < 1 / 16 * 1.05


def test_hsi_forward_matches_opencv():
    try:
        import cv2
    except ImportError:
        print("  [skip] cv2 not installed")
        return
    rng = np.random.default_rng(1)
    for (H, W), s in (((128, 128), 4), ((96, 64), 4), ((64, 64), 2)):
        hr = rng.uniform(0, 255, (H, W, 144))  # HWC float64, as in the data loader
        blur = np.stack([cv2.GaussianBlur(hr[..., i], (7, 7), 2, borderType=cv2.BORDER_REFLECT_101)
                         for i in range(144)], -1)
        lr = np.stack([cv2.resize(blur[..., i], (W // s, H // s), interpolation=cv2.INTER_LINEAR)
                       for i in range(144)], -1)
        op = HSIOperator((H, W), s)
        x = torch.from_numpy(hr.transpose(2, 0, 1)[None].copy())
        y = op(x)[0].numpy().transpose(1, 2, 0)
        err = np.abs(y - lr).max()
        assert err < 1e-10, f"A_H vs OpenCV max abs err {err} for {(H, W)}, s={s}"


def test_resize_matrix_rows():
    D = cv2_linear_resize_matrix(128, 32)
    assert np.allclose(D.sum(1), 1)
    for i in range(32):  # 4x downscale samples 0.5*(x[4i+1] + x[4i+2])
        assert D[i, 4 * i + 1] == 0.5 and D[i, 4 * i + 2] == 0.5


if __name__ == "__main__":
    from run_all import run_module
    sys.exit(run_module(sys.modules[__name__]))
