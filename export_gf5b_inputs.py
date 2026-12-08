"""Extract the paper's full-resolution observations from a local registered HDF5 pair."""

import argparse
from pathlib import Path

import h5py
import numpy as np

from data import GF5B_BOXES, chw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    y, x, size = GF5B_BOXES["test"]
    with h5py.File(args.data, "r") as f:
        if not np.all(f["region40"][y:y + size, x:x + size] == 3):
            raise ValueError("Expected the registered GF-5B/Sentinel-2 test split.")
        lr = f["hsi40"][y:y + size, x:x + size]
        msi = f["msi10"][4*y:4*(y + size), 4*x:4*(x + size)]
        response = f["R"][:]
    if (lr.shape, msi.shape, response.shape) != ((size, size, 141), (size*4, size*4, 4), (4, 141)):
        raise ValueError("Registered input shapes differ from the full-resolution protocol.")
    args.out.mkdir(parents=True, exist_ok=False)
    np.save(args.out / "lr.npy", chw(lr * np.float32(255)), allow_pickle=False)
    np.save(args.out / "msi.npy", chw(msi * np.float32(255)), allow_pickle=False)
    np.save(args.out / "response.npy", response, allow_pickle=False)


if __name__ == "__main__":
    main()
