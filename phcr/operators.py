"""Physical observation operators for PHCR-Net.

Tensor conventions (whole project):
    LR-HSI  Y_H : [N, B, h, w]
    HR-MSI  Y_M : [N, b, H, W]
    HR-HSI  X   : [N, B, H, W]
    SRF     R   : [b, B]
    s = H / h = W / w

HSI operator (method doc Eq. 1):  [A_H(X)]_l = D_s(K_{H,l}(X_l))
    Implemented to reproduce the frozen Houston protocol exactly:
    cv2.GaussianBlur(ksize=7x7, sigma=2, BORDER_REFLECT_101) applied inside the
    128x128 block, followed by cv2.resize(INTER_LINEAR) 128 -> 32.
    Both steps are separable and linear, so for every band
        A_H(X_l) = M_y X_l M_x^T,   M = D K  (h x H real matrix)
    and the *exact* discrete adjoint is
        A_H^*(E_l) = M_y^T E_l M_x.
    No bicubic interpolation is used as a surrogate adjoint.

MSI operator (Eq. 2): A_M(X) = R X (per-pixel spectral mapping), A_M^*(E) = R^T E.
    For Houston the protocol uses band selection [0,36,72,108,143] -> R is a
    5x144 0/1 selection matrix (a documented special case of an SRF, NOT a
    calibrated broadband SRF).
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn

try:  # cv2 is optional at import time; used for bit-exact kernel when present
    import cv2  # type: ignore
except Exception:  # pragma: no cover
    cv2 = None


# --------------------------------------------------------------------------- #
# SRF and its subspace projections
# --------------------------------------------------------------------------- #
def band_selection_srf(band_indices: Sequence[int], num_bands: int) -> np.ndarray:
    """b x B selection matrix: R[i, band_indices[i]] = 1."""
    idx = np.asarray(band_indices, dtype=np.int64)
    if idx.min() < 0 or idx.max() >= num_bands:
        raise ValueError(f"band index out of range for B={num_bands}: {idx.tolist()}")
    R = np.zeros((len(idx), num_bands), dtype=np.float64)
    R[np.arange(len(idx)), idx] = 1.0
    return R


def srf_subspace(R: np.ndarray, rtol: float | None = None):
    """SVD of the fixed SRF (computed once, float64).

    Returns V_r (B x r), P_obs = V_r V_r^T, P_null = I - P_obs, singular values.
    """
    R = np.asarray(R, dtype=np.float64)
    _, S, Vt = np.linalg.svd(R, full_matrices=False)
    if rtol is None:
        rtol = max(R.shape) * np.finfo(np.float64).eps
    r = int((S > rtol * S.max()).sum())
    Vr = Vt[:r].T.copy()
    P_obs = Vr @ Vr.T
    P_null = np.eye(R.shape[1]) - P_obs
    return Vr, P_obs, P_null, S


# --------------------------------------------------------------------------- #
# HSI spatial degradation as explicit separable matrices
# --------------------------------------------------------------------------- #
def gaussian_kernel_1d(ksize: int, sigma: float) -> np.ndarray:
    """Same kernel as cv2.getGaussianKernel(ksize, sigma, CV_64F)."""
    if cv2 is not None:
        return cv2.getGaussianKernel(ksize, sigma, ktype=cv2.CV_64F).reshape(-1).astype(np.float64)
    x = np.arange(ksize, dtype=np.float64) - (ksize - 1) * 0.5
    k = np.exp(-0.5 / (sigma * sigma) * x * x)
    return k / k.sum()


def _reflect101(i: int, n: int) -> int:
    if n == 1:
        return 0
    while i < 0 or i >= n:
        if i < 0:
            i = -i
        if i >= n:
            i = 2 * n - 2 - i
    return i


def blur_matrix(n: int, kernel: np.ndarray) -> np.ndarray:
    """n x n matrix of 1-D correlation with BORDER_REFLECT_101 (OpenCV default)."""
    k = len(kernel)
    r = k // 2
    K = np.zeros((n, n), dtype=np.float64)
    for j in range(n):
        for t in range(k):
            K[j, _reflect101(j + t - r, n)] += kernel[t]
    return K


def cv2_linear_resize_matrix(n_in: int, n_out: int) -> np.ndarray:
    """n_out x n_in matrix reproducing cv2.resize(..., INTER_LINEAR) along one axis.

    Follows OpenCV's resizeGeneric coordinate rule:
        fx = (dx + 0.5) * scale - 0.5, sx = floor(fx), clamped at borders.
    For an exact 2x downscale OpenCV switches to INTER_AREA, which is the same
    0.5/0.5 average, so the matrix is identical in that case as well.
    """
    scale = n_in / n_out
    D = np.zeros((n_out, n_in), dtype=np.float64)
    for dx in range(n_out):
        fx = np.float32((dx + 0.5) * scale - 0.5)
        sx = int(math.floor(fx))
        fx = float(fx - sx)
        if sx < 0:
            fx, sx = 0.0, 0
        if sx >= n_in - 1:
            fx, sx = 0.0, n_in - 1
        D[dx, sx] += 1.0 - fx
        if fx != 0.0:
            D[dx, sx + 1] += fx
    return D


def hsi_degradation_matrix(n_hr: int, n_lr: int, ksize: int = 7, sigma: float = 2.0) -> np.ndarray:
    """M = D K (n_lr x n_hr) for one spatial axis."""
    return cv2_linear_resize_matrix(n_hr, n_lr) @ blur_matrix(n_hr, gaussian_kernel_1d(ksize, sigma))


# --------------------------------------------------------------------------- #
# torch operators
# --------------------------------------------------------------------------- #
def _no_autocast(fn):
    """Physical operators always run in fp32/fp64, even inside an AMP region."""
    def wrapper(self, x):
        dev = x.device.type if x.device.type in ("cuda", "cpu") else "cpu"
        with torch.autocast(device_type=dev, enabled=False):
            return fn(self, x.float() if x.dtype in (torch.float16, torch.bfloat16) else x)
    wrapper.__name__ = fn.__name__
    wrapper.__doc__ = fn.__doc__
    return wrapper


class HSIOperator(nn.Module):
    """A_H and its exact adjoint for a fixed HR block size (H, W) -> (h, w)."""

    def __init__(self, hr_size: tuple[int, int], scale: int, ksize: int = 7, sigma: float = 2.0):
        super().__init__()
        H, W = hr_size
        if H % scale or W % scale:
            raise ValueError("HR size must be divisible by the scale factor")
        self.hr_size = (H, W)
        self.lr_size = (H // scale, W // scale)
        self.scale, self.ksize, self.sigma = scale, ksize, sigma
        My = hsi_degradation_matrix(H, H // scale, ksize, sigma)
        Mx = hsi_degradation_matrix(W, W // scale, ksize, sigma)
        # keep float64 masters for tests; dtype-matched copies are made on the fly
        self.register_buffer("My64", torch.from_numpy(My), persistent=False)
        self.register_buffer("Mx64", torch.from_numpy(Mx), persistent=False)
        sy = np.linalg.svd(My, compute_uv=False).max()
        sx = np.linalg.svd(Mx, compute_uv=False).max()
        self.op_norm_sq = float((sy * sx) ** 2)  # ||A_H||_2^2 (Kronecker product)

    def _mats(self, x: torch.Tensor):
        dt = x.dtype if x.dtype in (torch.float32, torch.float64) else torch.float32
        return self.My64.to(device=x.device, dtype=dt), self.Mx64.to(device=x.device, dtype=dt)

    def _check(self, x, size, name):
        if tuple(x.shape[-2:]) != size:
            raise ValueError(f"{name} spatial size {tuple(x.shape[-2:])} != operator size {size}")

    @_no_autocast
    def forward(self, x: torch.Tensor) -> torch.Tensor:  # A_H
        self._check(x, self.hr_size, "A_H input")
        My, Mx = self._mats(x)
        out_dtype = x.dtype
        x = x.to(My.dtype)
        return torch.matmul(torch.matmul(My, x), Mx.transpose(0, 1)).to(out_dtype)

    @_no_autocast
    def adjoint(self, e: torch.Tensor) -> torch.Tensor:  # A_H^*
        self._check(e, self.lr_size, "A_H^* input")
        My, Mx = self._mats(e)
        out_dtype = e.dtype
        e = e.to(My.dtype)
        return torch.matmul(torch.matmul(My.transpose(0, 1), e), Mx).to(out_dtype)


class MSIOperator(nn.Module):
    """A_M(X) = R X and A_M^*(E) = R^T E, plus fixed SRF subspace projections."""

    def __init__(self, R: np.ndarray):
        super().__init__()
        R = np.asarray(R, dtype=np.float64)
        Vr, P_obs, P_null, S = srf_subspace(R)
        # Retain exact legacy SVD branch for selection matrices.
        is_selection = bool(np.all((R == 0) | (R == 1)) and np.all(R.sum(1) == 1))
        if not is_selection:
            Rpinv = torch.linalg.pinv(torch.from_numpy(R)).numpy()
            P_obs = Rpinv @ R
            P_null = np.eye(R.shape[1]) - P_obs
        self.b, self.B = R.shape
        self.rank = Vr.shape[1]
        self.op_norm_sq = float(S.max() ** 2)  # ||R||_2^2
        self.register_buffer("R64", torch.from_numpy(R), persistent=False)
        self.register_buffer("P_obs64", torch.from_numpy(P_obs), persistent=False)
        self.register_buffer("P_null64", torch.from_numpy(P_null), persistent=False)
        self.register_buffer("Vr64", torch.from_numpy(Vr), persistent=False)

    @staticmethod
    def _spec(M: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        dt = x.dtype if x.dtype in (torch.float32, torch.float64) else torch.float32
        return torch.einsum("cb,nbhw->nchw", M.to(device=x.device, dtype=dt), x.to(dt)).to(x.dtype)

    @_no_autocast
    def forward(self, x):  # A_M
        return self._spec(self.R64, x)

    @_no_autocast
    def adjoint(self, e):  # A_M^* = R^T
        return self._spec(self.R64.transpose(0, 1), e)

    @_no_autocast
    def project_obs(self, x):  # P_obs along the spectral axis (B x B)
        return self._spec(self.P_obs64, x)

    @_no_autocast
    def project_null(self, x):  # P_null = I - P_obs
        return self._spec(self.P_null64, x)
