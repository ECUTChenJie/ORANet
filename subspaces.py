"""Compute exact observation-subspace errors on one reference patch."""

import argparse
import json
from pathlib import Path

import numpy as np

from phcr.operators import band_selection_srf, hsi_degradation_matrix


class ObservationSubspaces:
    def __init__(self, shape, scale, response, sigma=2.0):
        h, w = shape
        if h % scale or w % scale:
            raise ValueError("Both patch dimensions must be divisible by the scale.")
        self.dy = hsi_degradation_matrix(h, h // scale, sigma=sigma)
        self.dx = hsi_degradation_matrix(w, w // scale, sigma=sigma)
        self.dy_inv, self.dx_inv = np.linalg.pinv(self.dy), np.linalg.pinv(self.dx)
        self.py, self.px = self.dy_inv @ self.dy, self.dx_inv @ self.dx
        self.response = np.asarray(response, dtype=np.float64)
        self.r_inv = np.linalg.pinv(self.response)
        self.pr = self.r_inv @ self.response

    @staticmethod
    def spectral(matrix, cube):
        return (matrix @ cube.reshape(cube.shape[0], -1)).reshape(-1, *cube.shape[1:])

    def split(self, cube):
        hsi = self.py @ cube @ self.px.T
        complement = cube - hsi
        msi = self.spectral(self.pr, complement)
        return hsi, msi, complement - msi

    def project(self, prediction, lr, msi):
        """Affine consistency projection for compatible measurements."""
        hsi = self.dy_inv @ lr @ self.dx_inv.T
        msi = self.spectral(self.r_inv, msi)
        return hsi + msi - self.py @ msi @ self.px.T + self.split(prediction)[2]


def diagnostic(ref, pred, operators):
    error = pred - ref
    errors = [float(np.mean(part**2)) for part in operators.split(error)]
    signals = [float(np.mean(part**2)) for part in operators.split(ref)]
    mse = float(np.mean(error**2))
    return {
        "mse": mse,
        "mse_by_subspace": dict(zip(("hsi", "msi", "joint_null"), errors)),
        "error_shares": dict(zip(("hsi", "msi", "joint_null"),
                                 [x / mse if mse else None for x in errors])),
        "reference_energy_shares": dict(zip(("hsi", "msi", "joint_null"),
                                            [x / sum(signals) if sum(signals) else None for x in signals])),
        "relative_joint_null_error": errors[2] / signals[2] if signals[2] else None,
        "split_error": sum(errors) - mse,
    }


def _load(path):
    return np.asarray(np.load(path, allow_pickle=False), dtype=np.float64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "prediction", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--scale", type=int, choices=(4, 8), required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--bands", type=int, nargs="+")
    group.add_argument("--srf", type=Path, help="Broadband response matrix in .npy format.")
    args = parser.parse_args()
    ref, pred = _load(args.reference), _load(args.prediction)
    if ref.ndim != 3 or ref.shape != pred.shape:
        parser.error("Reference and prediction must have the same CHW shape.")
    if ref.shape[1:] != (128, 128):
        parser.error("Pass an individual 128 x 128 patch. For mosaics analyze each patch separately.")
    response = (_load(args.srf) if args.srf else band_selection_srf(args.bands, ref.shape[0]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        result = diagnostic(ref, pred, ObservationSubspaces(ref.shape[1:], args.scale, response))
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
