"""Reference-based metrics in the paper's 0–255 data units."""

import math

import numpy as np
from skimage.metrics import structural_similarity


def reference_layout(gt):
    """Restore the channel-interleaved reference layout used in validation."""
    return np.ascontiguousarray(gt.transpose(1, 2, 0)).transpose(2, 0, 1)


def psnr(gt, pred):
    gt, pred = reference_layout(gt), np.ascontiguousarray(pred, dtype=np.float32)
    mse = np.mean((gt - pred)**2)
    return float(10 * np.log10(np.max(gt)**2 / mse)) if mse else math.inf


def scores(gt, pred, scale):
    gt, pred = reference_layout(gt), np.ascontiguousarray(pred, dtype=np.float32)
    if gt.shape != pred.shape or gt.ndim != 3:
        raise ValueError("Reference and prediction must have the same CHW shape.")
    if not np.isfinite(gt).all() or not np.isfinite(pred).all():
        raise ValueError("Metrics require finite input tensors.")
    target, fused = gt.reshape(gt.shape[0], -1), pred.reshape(pred.shape[0], -1)
    with np.errstate(divide="ignore", invalid="ignore"):
        rmse = np.sqrt(np.mean((gt - pred)**2))
        band_rmse = np.mean((target - fused)**2, axis=1)**0.5
        ergas = 100 / scale * np.mean((band_rmse / target.mean(1))**2)**0.5
        a, b = target / target.max(), fused / fused.max()
        cosine = np.sum(a * b, axis=0) / (np.sqrt(np.sum(a**2, axis=0))
                                         * np.sqrt(np.sum(b**2, axis=0)))
        legacy_sam = np.mean(np.arccos(cosine)) * 180 / 3.1415926535
        sam = np.mean(np.arccos(np.clip(cosine, -1, 1))) * 180 / 3.1415926535
        a, b = target - target.mean(1, keepdims=True), fused - fused.mean(1, keepdims=True)
        corr = np.sum(a * b, 1) / np.sqrt(np.sum(a**2, 1) * np.sum(b**2, 1))
    finite_corr = corr[np.isfinite(corr)]
    ssim = structural_similarity(gt, pred, data_range=255., channel_axis=0, win_size=11,
                                 gaussian_weights=False, use_sample_covariance=True, K1=.01, K2=.03)
    results = dict(
        psnr=psnr(gt, pred), rmse=rmse, ergas=ergas, sam=sam, legacy_sam=legacy_sam,
        cc=finite_corr.mean() if finite_corr.size else math.nan, ssim=ssim,
    )
    result = {key: float(value) if np.isfinite(value) else None for key, value in results.items()}
    result.update(sam_clipped_pixels=int(np.count_nonzero((cosine < -1) | (cosine > 1))),
                  sam_undefined_pixels=int(np.count_nonzero(~np.isfinite(cosine))),
                  cc_undefined_bands=int(corr.size - finite_corr.size))
    return result
