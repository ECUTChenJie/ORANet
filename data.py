"""Local-data readers that reconstruct the paper's patch protocols."""

from functools import lru_cache
import hashlib
import random

import cv2
import h5py
import numpy as np
from scipy.io import loadmat
import torch

PATCH = 128
SEED = 42
AIRBORNE = {
    "houston": ("Houston", (349, 1905, 144), (110, 888, 128, 128)),
    "paviau": ("paviaU", (610, 340, 103), (240, 105, 128, 128)),
    "chikusei": ("Chikusei", (800, 800, 128), (335, 335, 128, 128)),
}
AIRBORNE_VALIDATION = (0, 0, PATCH, PATCH)
GF5B_BOXES = {"validation": (352, 1408, 256), "test": (667, 220, 512)}


def _overlaps(y, x, box, margin=3):
    by, bx, bh, bw = box
    return (y < by + bh + margin and y + PATCH > by - margin
            and x < bx + bw + margin and x + PATCH > bx - margin)


def airborne_replay(shape, test_box, steps):
    rng = random.Random(SEED)
    origins = []
    for _ in range(steps):
        for _ in range(10_000):
            y, x = rng.randint(0, shape[0] - 129), rng.randint(0, shape[1] - 129)
            if not (_overlaps(y, x, AIRBORNE_VALIDATION) or _overlaps(y, x, test_box)):
                origins.append((y, x))
                break
        else:
            raise ValueError("Could not sample a legal training patch.")
    return np.asarray(origins, dtype=np.int32)


def _mat(path, key):
    try:
        return loadmat(path, variable_names=[key])[key]
    except NotImplementedError:
        with h5py.File(path, "r") as f:
            return np.asarray(f[key]).transpose(2, 1, 0)


def chw(hwc):
    return np.ascontiguousarray(hwc.transpose(2, 0, 1), dtype=np.float32)


def _observations(gt, scale, msi):
    lr_size = (gt.shape[1] // scale, gt.shape[0] // scale)
    lr = cv2.resize(cv2.GaussianBlur(gt, (7, 7), 2), lr_size, interpolation=cv2.INTER_LINEAR)
    return tuple(torch.from_numpy(chw(a)[None]) for a in (lr, msi, gt))


def response_matrix(path, key):
    if path is None:
        raise ValueError("Supply --srf with the paper's Nikon D700 response matrix.")
    if path.suffix.lower() == ".npy":
        return np.load(path, allow_pickle=False)
    if path.suffix.lower() == ".mat":
        return loadmat(path, variable_names=[key])[key]
    raise ValueError("The response must be a .npy or .mat file.")


def attach_response(spec, response):
    model = spec["model"]
    matrix = np.ascontiguousarray(response, dtype="<f8")
    expected = (len(model["msi_bands"]), model["num_bands"])
    if matrix.shape != expected or not np.isfinite(matrix).all():
        raise ValueError(f"Expected a finite response matrix of shape {expected}.")
    if np.linalg.matrix_rank(matrix) != matrix.shape[0]:
        raise ValueError("The response matrix must have full row rank.")
    digest = spec.get("paper_srf_sha256")
    if digest and hashlib.sha256(matrix.tobytes()).hexdigest() != digest:
        raise ValueError("Response matrix differs from the archived paper configuration.")
    model["srf_matrix"] = matrix.tolist()


class Airborne:
    def __init__(self, spec, path):
        ds = spec["dataset"]
        key, expected, frozen_box = AIRBORNE[ds]
        self.bands = spec["model"]["msi_bands"]
        img = np.asarray(_mat(path, key), dtype=np.float64)
        if img.shape != expected or not np.isfinite(img).all():
            raise ValueError(f"{ds} expects a finite MAT cube '{key}' of shape {expected}.")
        minimum, maximum = float(img.min()), float(img.max())
        if minimum == maximum:
            raise ValueError("Cannot normalize a constant scene.")
        img -= minimum
        img /= maximum - minimum
        img *= 255
        # Preserve the original cropping rule, which drops one pixel on divisible sides.
        h, w, _ = img.shape
        self.img = img[:h - (h % 4 or 1), :w - (w % 4 or 1)]
        self.test_box = ((self.img.shape[0] - PATCH) // 2, (self.img.shape[1] - PATCH) // 2,
                         PATCH, PATCH)
        if self.test_box != frozen_box:
            raise ValueError(f"Unexpected test split for {ds}: {self.test_box}")
        self.replay = airborne_replay(self.img.shape, self.test_box, spec["steps"])

    def _patch(self, y, x):
        gt = self.img[y:y + PATCH, x:x + PATCH]
        return _observations(gt, 4, gt[:, :, self.bands])

    def train_batch(self, step):
        return self._patch(*self.replay[step - 1])

    def scenes(self, split):
        box = AIRBORNE_VALIDATION if split == "validation" else self.test_box
        yield split, 1, (self._patch(*box[:2]),)


class CAVE:
    def __init__(self, spec, path, response):
        self.path = path
        self.response = np.asarray(response, dtype=np.float64)
        if missing := [i for i in range(1, 32) if not (path / f"{i}.mat").is_file()]:
            raise FileNotFoundError(f"Missing CAVE files: {missing}. Expected 1.mat through 31.mat.")
        rng = random.Random(SEED)
        self.replay = [(rng.randint(1, 18), rng.randint(0, 384), rng.randint(0, 384))
                       for _ in range(spec["steps"])]

    @lru_cache(maxsize=20)
    def _scene(self, scene_id):
        img = _mat(self.path / f"{scene_id}.mat", "HSI")
        if (img.shape != (512, 512, 31) or not np.isfinite(img).all()
                or img.min() < 0 or img.max() != 1):
            raise ValueError("Expected a finite CAVE HSI cube normalized per scene to max 1.")
        return chw(img.astype(np.float64) * 255.)

    def _patch(self, scene_id, y, x):
        gt = np.ascontiguousarray(self._scene(scene_id)[:, y:y + PATCH, x:x + PATCH])
        msi = np.einsum("cb,bhw->chw", self.response, gt.astype(np.float64))
        return _observations(np.ascontiguousarray(gt.transpose(1, 2, 0)), 8, msi.transpose(1, 2, 0))

    def _tiles(self, scene_id):
        for y in range(0, 512, PATCH):
            for x in range(0, 512, PATCH):
                yield self._patch(scene_id, y, x)

    def train_batch(self, step):
        return self._patch(*self.replay[step - 1])

    def scenes(self, split):
        for scene_id in (range(19, 21) if split == "validation" else range(21, 32)):
            yield f"scene_{scene_id:02d}", 4, self._tiles(scene_id)


class GF5B:
    def __init__(self, spec, path):
        self.path = path
        with h5py.File(path, "r") as f:
            self.mask = np.asarray(f["region40"])
            for name, (y, x, size) in GF5B_BOXES.items():
                label = 2 if name == "validation" else 3
                if not np.all(self.mask[y:y + size, x:x + size] == label):
                    raise ValueError(f"Registered GF-5B input differs from the paper's {name} split.")
        integral = np.pad(self.mask == 1, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        area = integral[PATCH:, PATCH:] - integral[:-PATCH, PATCH:] - integral[PATCH:, :-PATCH] + integral[:-PATCH, :-PATCH]
        coords = np.argwhere(area == PATCH**2)
        rng = np.random.default_rng(SEED)
        self.replay = coords[rng.integers(len(coords), size=spec["steps"])]

    def _patch(self, file, y, x):
        cut = np.s_[y:y + PATCH, x:x + PATCH]
        return _observations(file["hsi40"][cut] * np.float32(255), 4,
                             file["msi40"][cut] * np.float32(255))

    def _tiles(self, y, x, size):
        with h5py.File(self.path, "r") as f:
            for dy in range(0, size, PATCH):
                for dx in range(0, size, PATCH):
                    yield self._patch(f, y + dy, x + dx)

    def train_batch(self, step):
        with h5py.File(self.path, "r") as f:
            return self._patch(f, *self.replay[step - 1])

    def scenes(self, split):
        y, x, size = GF5B_BOXES[split]
        yield split, size // PATCH, self._tiles(y, x, size)


def open_dataset(spec, path, srf=None, srf_key="A"):
    dataset = spec["dataset"]
    if dataset in AIRBORNE:
        return Airborne(spec, path)
    if dataset == "cave":
        response = response_matrix(srf, srf_key)
        attach_response(spec, response)
        return CAVE(spec, path, response)
    if dataset == "gf5b":
        with h5py.File(path, "r") as f:
            attach_response(spec, f["R"][:])
        return GF5B(spec, path)
    raise ValueError(f"Unknown dataset {dataset!r}")
