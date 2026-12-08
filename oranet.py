"""Train, evaluate, and apply ORANet with local inputs."""

import argparse
import json
import os
from pathlib import Path
import random

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import cv2
import numpy as np
import torch

from data import PATCH, SEED, open_dataset
from metrics import psnr, scores
from phcr.factory import build_model


def setup(device):
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use --device cpu for a small sanity check.")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def save_checkpoint(path, spec, model, step):
    temporary = path.with_suffix(".tmp")
    torch.save({"config": spec, "model": model.state_dict(), "step": step}, temporary)
    temporary.replace(path)


def load_checkpoint(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(checkpoint["config"]).to(device)
    model.load_state_dict(checkpoint["model"])
    return checkpoint["config"], model.eval()


def _predict(model, lr, msi, device):
    prediction = model(lr.to(device), msi.to(device))["X_hat"].cpu().numpy()[0]
    if not np.isfinite(prediction).all():
        raise RuntimeError("Nonfinite ORANet prediction.")
    return prediction


@torch.inference_mode()
def validate(model, dataset, device):
    model.eval()
    values = [psnr(gt.numpy()[0], _predict(model, lr, msi, device))
              for _, _, tiles in dataset.scenes("validation") for lr, msi, gt in tiles]
    return float(np.mean(values))


def train(args, device):
    spec = json.loads(args.config.read_text(encoding="utf-8"))
    steps = args.steps if args.steps is not None else spec["steps"]
    if not 1 <= steps <= spec["steps"]:
        raise ValueError("Use a positive step count within the configuration's replay budget.")
    dataset = open_dataset(spec, args.data, args.srf, args.srf_key)
    model = build_model(spec).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, betas=(.9, .999), eps=1e-8)
    args.out.mkdir(parents=True, exist_ok=False)
    best = -float("inf")
    with (args.out / "training.jsonl").open("w", encoding="utf-8") as log:
        for step in range(1, steps + 1):
            model.train()
            lr, msi, gt = (value.to(device) for value in dataset.train_batch(step))
            optimizer.zero_grad(set_to_none=True)
            loss = (model(lr, msi)["X_hat"] - gt).abs().mean()
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss at step {step}.")
            loss.backward()
            optimizer.step()
            row = {"step": step, "loss": float(loss.detach())}
            if step % 100 == 0 or step == steps:
                val = validate(model, dataset, device)
                if not np.isfinite(val):
                    raise RuntimeError(f"Nonfinite validation PSNR at step {step}.")
                row["validation_psnr"] = val
                if val > best:
                    best = val
                    save_checkpoint(args.out / "best.pt", spec, model, step)
                print(json.dumps(row), flush=True)
            log.write(json.dumps(row) + "\n")
            log.flush()
    save_checkpoint(args.out / "last.pt", spec, model, steps)


def mosaic(tiles, width):
    rows = [np.concatenate(tiles[i:i + width], axis=2)
            for i in range(0, len(tiles), width)]
    return np.ascontiguousarray(np.concatenate(rows, axis=1))


@torch.inference_mode()
def evaluate(args, device):
    spec, model = load_checkpoint(args.checkpoint, device)
    dataset = open_dataset(spec, args.data, args.srf, args.srf_key)
    args.out.mkdir(parents=True, exist_ok=False)
    results = {}
    for name, width, tiles in dataset.scenes(args.split):
        preds, refs = [], []
        for lr, msi, gt in tiles:
            preds.append(_predict(model, lr, msi, device))
            refs.append(gt.numpy()[0])
        fused, ref = mosaic(preds, width), mosaic(refs, width)
        results[name] = scores(ref, fused, spec["model"]["scale"])
        np.save(args.out / f"{name}_prediction.npy", fused, allow_pickle=False)
    means = {}
    for key in ("psnr", "rmse", "ergas", "sam", "cc", "ssim"):
        values = [record[key] for record in results.values()]
        means[key] = float(np.mean(values)) if all(v is not None for v in values) else None
    (args.out / "metrics.json").write_text(
        json.dumps({"split": args.split, "scene_mean": means, "scenes": results}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(means), flush=True)


def read_chw(path):
    cube = np.load(path, allow_pickle=False, mmap_mode="r")
    if cube.ndim != 3:
        raise ValueError(f"{path} must be a CHW array.")
    return cube


def _starts(length):
    if length < PATCH or (length - PATCH) % 96:
        raise ValueError("Tiled inference needs each HR side to be 128 + 96k pixels.")
    return range(0, length - PATCH + 1, 96)


def _blend(start, length):
    weight = np.ones(PATCH, dtype=np.float32)
    ramp = np.arange(1, 33, dtype=np.float32) / 33
    if start:
        weight[:32] = ramp
    if start + PATCH < length:
        weight[-32:] = ramp[::-1]
    return weight


@torch.inference_mode()
def infer(args, device):
    spec, model = load_checkpoint(args.checkpoint, device)
    lr, msi = read_chw(args.lr), read_chw(args.msi)
    cfg = spec["model"]
    scale = cfg["scale"]
    h, w = msi.shape[1:]
    if lr.shape != (cfg["num_bands"], h // scale, w // scale) or (
        msi.shape[0] != len(cfg["msi_bands"]) or h % scale or w % scale
    ):
        raise ValueError("Input shapes do not match the checkpoint's bands and scale.")
    if args.out.suffix.lower() != ".npy":
        raise ValueError("The prediction path must end with .npy.")
    if args.out.exists():
        raise FileExistsError(args.out)
    yh_starts, xh_starts = _starts(h), _starts(w)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    output = np.lib.format.open_memmap(args.out, "w+", np.float32, (lr.shape[0], h, w))
    output[:] = 0
    normalizer = np.zeros((h, w), dtype=np.float32)
    for y in yh_starts:
        for x in xh_starts:
            yy, xx = slice(y, y + PATCH), slice(x, x + PATCH)
            low_y, low_x = slice(y // scale, (y + PATCH) // scale), slice(x // scale, (x + PATCH) // scale)
            pair = [torch.from_numpy(np.array(a, dtype=np.float32, copy=True))[None]
                    for a in (lr[:, low_y, low_x], msi[:, yy, xx])]
            weight = _blend(y, h)[:, None] * _blend(x, w)[None, :]
            output[:, yy, xx] += _predict(model, *pair, device) * weight
            normalizer[yy, xx] += weight
    for start in range(0, len(output), 8):
        output[start:start + 8] /= normalizer
    output.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    t = commands.add_parser("train", help="Train with replayed crops and select by validation PSNR.")
    ev = commands.add_parser("evaluate", help="Evaluate a checkpoint on a held-out split.")
    i = commands.add_parser("infer", help="Fuse local CHW observations using overlapping tiles.")
    for p in (t, ev, i):
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--device", default="cuda")
    for p in (t, ev):
        p.add_argument("--data", type=Path, required=True)
        p.add_argument("--srf", type=Path, help="CAVE response matrix (.npy or .mat).")
        p.add_argument("--srf-key", default="A")
    for p in (ev, i):
        p.add_argument("--checkpoint", type=Path, required=True)
    t.add_argument("--config", type=Path, required=True)
    t.add_argument("--steps", type=int, help="Shorten a run for local smoke testing.")
    ev.add_argument("--split", choices=("validation", "test"), default="test")
    i.add_argument("--lr", type=Path, required=True)
    i.add_argument("--msi", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device(args.device)
    setup(device)
    {"train": train, "evaluate": evaluate, "infer": infer}[args.command](args, device)


if __name__ == "__main__":
    main()
