# ORANet

Code accompanying the manuscript *ORANet: Hyperspectral and multispectral image fusion via orthogonal observation subspace decomposition*.

ORANet reconstructs a high-resolution hyperspectral image from a low-resolution HSI and an aligned high-resolution MSI. The architecture combines octave-matched wavelet detail injection (OWDI), a spectral prototype Transformer (SPT), and a dual-observation consistency step (DOCS). The implementation calls SPT `SUT` and DOCS `OCUR`, retaining the identifiers used in the model.

## Installation

The paper runs used Python 3.11, PyTorch 2.2.0 with CUDA 11.8, and NumPy 1.26.1. From the repository root, install the PyTorch build for your platform and the remaining dependencies. For a CUDA 11.8 environment:

    python -m pip install torch==2.2.0 --index-url https://download.pytorch.org/whl/cu118
    python -m pip install -r requirements.txt
    python tests/run_all.py

Training defaults to CUDA. Use `--device cpu --steps 1` for a small training check when a GPU is unavailable.

## Input data

Obtain the datasets from their providers and pass local paths with `--data`. The code generates crops and observations at runtime. Large input files and generated artifacts belong in local directories such as `data/` and `runs/`.

| Configuration | Local input | Scale | Updates |
| --- | --- | ---: | ---: |
| `configs/houston.json` | Houston MAT file, key `Houston`, 349 × 1905 × 144 | ×4 | 10,000 |
| `configs/paviau.json` | Pavia University MAT file, key `paviaU`, 610 × 340 × 103 | ×4 | 15,000 |
| `configs/chikusei.json` | Central 800 × 800 × 128 Chikusei cube in a MAT file, key `Chikusei` | ×4 | 15,000 |
| `configs/cave.json` | Directory containing 31 CAVE MAT files and a separate Nikon D700 response matrix | ×8 | 15,000 |
| `configs/gf5b.json` | Registered GF-5B/Sentinel-2 HDF5 pair prepared in the paper's coordinate system | ×4 | 15,000 |

- **Houston, PaviaU, and Chikusei.** The airborne loader applies scene min/max scaling to [0,255], the original edge cropping, and per-patch Gaussian blur (7×7, σ = 2) followed by bilinear downsampling. The top-left 128×128 block is used for validation and the center 128×128 block for testing. Training crops follow the seed-42 replay with a three-pixel exclusion margin. The selected spectral bands are in the configuration files. [LGCT authors' data links](https://github.com/Hewq77/LGCT) · [Pavia University](https://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes) · [Chikusei providers](https://naotoyokoya.com/Publications.html)
- **CAVE.** Use the benchmark's normalized MAT representation, with `1.mat` through `31.mat` in alphabetical scene order, excluding `watercolors`. Each file has key `HSI`, shape 512×512×31, and scene maximum 1. Scenes 1–18 are for training, 19–20 (`glass_tiles`, `hairs`) for validation, and 21–31 for testing. Supply the normalized 3×31 Nikon D700 matrix (`A` in the DCTransformer response MAT file, or an equivalent NPY file). Pass `--srf-key P` for a MAT file with key `P`. The loader verifies the float64 response against the paper configuration. [CAVE dataset](https://cave.cs.columbia.edu/repository) · [DCTransformer response source](https://github.com/qingma2016/DCTransformer)
- **GF-5B/Sentinel-2.** The registered HDF5 input must provide `hsi40`, `msi40`, `msi10`, `region40`, and `R`. Supply the HWC image arrays before the loader's multiplication by 255. `R` is 4×141 with MSI bands B2/B3/B4/B8. `region40` labels training, validation, and test pixels as 1, 2, and 3. This release starts from the prepared, co-registered pair.

## Train and evaluate

The seed is 42, with one crop per update, Adam at 1e-4, and L1 reconstruction loss. Checkpoints use strict maximum validation PSNR. The entry point saves `best.pt`, `last.pt`, and `training.jsonl` locally.

    python oranet.py train --config configs/houston.json --data data/Houston.mat --out runs/houston
    python oranet.py evaluate --checkpoint runs/houston/best.pt --data data/Houston.mat --split test --out runs/houston_test

For CAVE, pass the same response matrix at training and evaluation:

    python oranet.py train --config configs/cave.json --data data/CAVE --srf data/nikon_d700.mat --out runs/cave
    python oranet.py evaluate --checkpoint runs/cave/best.pt --data data/CAVE --srf data/nikon_d700.mat --split test --out runs/cave_test

For the model without SPT, make a local copy of the dataset configuration and set `model.nsb` to `false`.

Reference-based evaluation reports PSNR, RMSE, ERGAS, SAM, CC, and SSIM. SAM clips the cosine to [−1,1] and reports clipping and undefined counts. ERGAS uses the configured scale. The CAVE run selects checkpoints using mean validation patch PSNR and reports test metrics averaged over full mosaicked test scenes.

## Inference and diagnostics

Use co-registered CHW NPY observations in the model's [0,255]-scaled units. The output is a float32 CHW array. Inference uses 128-pixel windows and a stride of 96 for larger images. Each HR side must be `128 + 96k` pixels.

    python oranet.py infer --checkpoint runs/houston/best.pt --lr data/lr.npy --msi data/msi.npy --out runs/fused.npy
    python subspaces.py --reference data/reference.npy --prediction runs/fused.npy --scale 4 --bands 0 36 72 108 143 --out runs/subspace_error.json

`subspaces.py` accepts individual 128×128 reference and prediction patches. It uses the Gaussian/downsampling operator and sensor response to compute the three exact observation subspaces. Analyze mosaics patch by patch. Use `--srf` with a broadband response in NPY format for a non-selector response.

For full-resolution GF-5B/Sentinel-2 inference, first train with `configs/gf5b.json` and the registered HDF5 pair:

    python oranet.py train --config configs/gf5b.json --data data/gf5b_s2_x4.h5 --out runs/gf5b
    python export_gf5b_inputs.py --data data/gf5b_s2_x4.h5 --out data/gf5b_full
    python oranet.py infer --checkpoint runs/gf5b/best.pt --lr data/gf5b_full/lr.npy --msi data/gf5b_full/msi.npy --out runs/gf5b_full.npy
    python fullres_metrics.py --fused runs/gf5b_full.npy --lr data/gf5b_full/lr.npy --msi data/gf5b_full/msi.npy --response data/gf5b_full/response.npy --out runs/gf5b_full_metrics.json

## Repository structure

| Path | Contents |
| --- | --- |
| `phcr/` | Model, wavelet operations, sensor operators, and loss functions |
| `configs/` | Paper model and dataset configurations |
| `oranet.py` | Training, evaluation, and inference entry points |
| `data.py`, `metrics.py` | Dataset replay and evaluation helpers |
| `subspaces.py` | Exact observation-subspace diagnostics |
| `export_gf5b_inputs.py`, `fullres_metrics.py` | Real-pair extraction and no-reference metrics |
| `tests/` | Synthetic model and operator tests |

## Citation

Jie Chen, Yueshun He, Linglong Xiong, Zhenyang Hui, and Yipeng Sun. *ORANet: Hyperspectral and multispectral image fusion via orthogonal observation subspace decomposition*. Manuscript.
