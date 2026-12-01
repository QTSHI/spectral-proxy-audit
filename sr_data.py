"""Deterministic dataset loading & Urban100 GT negative-control split for Gate 1 & Gate 2."""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset

from blind_spectral_probe import compute_windowed_power_spectrum, make_radial_band_masks

DEFAULT_DATA_ROOT = Path("/mnt/disk1/shiquantao/datasets/natural_sr")


def _load_rgb_tensor(path: Path) -> Tensor:
    with Image.open(path) as img:
        arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def _center_crop_pair(lr: Tensor, hr: Tensor, hr_crop: int = 256, scale: int = 4) -> tuple[Tensor, Tensor]:
    lr_crop = hr_crop // scale
    _, h_lr, w_lr = lr.shape
    _, h_hr, w_hr = hr.shape
    if h_lr < lr_crop or w_lr < lr_crop or h_hr < hr_crop or w_hr < hr_crop:
        raise ValueError(f"Image too small for {hr_crop} crop: LR={tuple(lr.shape)}, HR={tuple(hr.shape)}")
    y0_lr = (h_lr - lr_crop) // 2
    x0_lr = (w_lr - lr_crop) // 2
    y0_hr = y0_lr * scale
    x0_hr = x0_lr * scale
    return (
        lr[:, y0_lr : y0_lr + lr_crop, x0_lr : x0_lr + lr_crop],
        hr[:, y0_hr : y0_hr + hr_crop, x0_hr : x0_hr + hr_crop],
    )


def _find_div2k_pairs(hr_dir: Path, lr_dir: Path) -> list[tuple[str, Path, Path]]:
    pairs = []
    for hr_path in sorted(hr_dir.glob("*.png")):
        stem = hr_path.stem
        lr_path = lr_dir / f"{stem}x4.png"
        if not lr_path.is_file():
            raise FileNotFoundError(f"Missing LR pair for {hr_path}: {lr_path}")
        pairs.append((stem, lr_path, hr_path))
    return pairs


def find_urban100_pairs(urban_root: Path) -> list[tuple[str, Path, Path]]:
    """Locate paired Urban100 HR and X4 LR images regardless of subfolder layout."""
    hr_candidates = sorted(urban_root.rglob("*HR*.png"))
    if not hr_candidates:
        # Try directory named HR or Urban100_HR
        hr_dirs = [p for p in urban_root.rglob("*") if p.is_dir() and p.name.upper() in ("HR", "URBAN100_HR")]
        if hr_dirs:
            hr_candidates = sorted(hr_dirs[0].glob("*.png"))
    if not hr_candidates:
        raise FileNotFoundError(f"Could not find Urban100 HR PNGs under {urban_root}")

    pairs: list[tuple[str, Path, Path]] = []
    for hr_p in hr_candidates:
        stem = hr_p.stem
        # Try common LR naming conventions
        parent = hr_p.parent.parent
        candidates = [
            parent / "Urban100_LR_x4" / f"{stem}.png",
            parent / "LR_bicubic" / "X4" / f"{stem}x4.png",
            parent / "LR_bicubic" / "X4" / f"{stem}.png",
            parent / "LR_bicubic_X4" / f"{stem}x4.png",
            parent / "LR_bicubic_X4" / f"{stem}.png",
            hr_p.parent.parent / "X4" / f"{stem}x4.png",
        ]
        # Also support *_HR.png / *_LR4.png naming
        if stem.endswith("_HR"):
            base = stem[:-3]
            candidates.extend([
                hr_p.parent / f"{base}_LR4.png",
                hr_p.parent.parent / "LR" / f"{base}_LR4.png",
            ])
        lr_p = next((c for c in candidates if c.is_file()), None)
        if lr_p is None:
            raise FileNotFoundError(f"Missing X4 LR pair for Urban100 image {hr_p}")
        pairs.append((stem, lr_p, hr_p))
    return pairs


class CenterCropSRDataset(Dataset):
    """Deterministic center-cropped 4x SR evaluation/calibration dataset."""

    def __init__(self, pairs: list[tuple[str, Path, Path]], hr_crop: int = 256) -> None:
        def _load_crop(item: tuple[str, Path, Path]) -> tuple[str, Tensor, Tensor]:
            stem, lr_p, hr_p = item
            lr = _load_rgb_tensor(lr_p)
            hr = _load_rgb_tensor(hr_p)
            lr_c, hr_c = _center_crop_pair(lr, hr, hr_crop=hr_crop, scale=4)
            return (stem, lr_c, hr_c)

        with ThreadPoolExecutor(max_workers=8) as ex:
            self.items = list(ex.map(_load_crop, pairs))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        stem, lr, hr = self.items[idx]
        return {"id": stem, "lr": lr, "hr": hr}


class RandomCropSRDataset(Dataset):
    """Preloaded DIV2K training dataset returning paired 256x256 HR / 64x64 LR crops."""

    def __init__(self, pairs: list[tuple[str, Path, Path]], hr_crop: int = 256, seed: int = 20261130) -> None:
        self.hr_crop = int(hr_crop)
        self.lr_crop = self.hr_crop // 4
        self.rng = np.random.default_rng(seed)

        def _load_one(item: tuple[str, Path, Path]) -> tuple[str, Tensor, Tensor]:
            stem, lr_p, hr_p = item
            return (stem, _load_rgb_tensor(lr_p), _load_rgb_tensor(hr_p))

        with ThreadPoolExecutor(max_workers=16) as ex:
            self.items = list(ex.map(_load_one, pairs))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        stem, lr, hr = self.items[idx]
        _, h_lr, w_lr = lr.shape
        y0_lr = int(self.rng.integers(0, h_lr - self.lr_crop + 1))
        x0_lr = int(self.rng.integers(0, w_lr - self.lr_crop + 1))
        y0_hr = y0_lr * 4
        x0_hr = x0_lr * 4
        return {
            "id": stem,
            "lr": lr[:, y0_lr : y0_lr + self.lr_crop, x0_lr : x0_lr + self.lr_crop],
            "hr": hr[:, y0_hr : y0_hr + self.hr_crop, x0_hr : x0_hr + self.hr_crop],
        }


def load_train_only_dataset(
    data_root: Path = DEFAULT_DATA_ROOT,
    *,
    n_calib: int = 16,
    hr_crop: int = 256,
    seed: int = 20261130,
) -> RandomCropSRDataset:
    """Fast loader for fine-tuning workers (skips DIV2K-Val and Urban100)."""
    train_pairs = _find_div2k_pairs(data_root / "DIV2K_train_HR", data_root / "DIV2K_train_LR_bicubic" / "X4")
    return RandomCropSRDataset(train_pairs[n_calib:], hr_crop=hr_crop, seed=seed)


def load_eval_only_datasets(
    data_root: Path = DEFAULT_DATA_ROOT,
    *,
    hr_crop: int = 256,
) -> dict[str, CenterCropSRDataset]:
    """Fast loader for held-out evaluation only (DIV2K-Val + Urban100)."""
    val_pairs = _find_div2k_pairs(data_root / "DIV2K_valid_HR", data_root / "DIV2K_valid_LR_bicubic" / "X4")
    urban_pairs = find_urban100_pairs(data_root / "Urban100")
    return {
        "div2k_val": CenterCropSRDataset(val_pairs, hr_crop=hr_crop),
        "urban100": CenterCropSRDataset(urban_pairs, hr_crop=hr_crop),
    }


def load_gate1_datasets(
    data_root: Path = DEFAULT_DATA_ROOT,
    *,
    n_calib: int = 16,
    hr_crop: int = 256,
    seed: int = 20261130,
) -> dict[str, Dataset]:
    """Load calib (16), train (784), div2k_val (100), and urban100 (100)."""
    train_pairs = _find_div2k_pairs(data_root / "DIV2K_train_HR", data_root / "DIV2K_train_LR_bicubic" / "X4")
    val_pairs = _find_div2k_pairs(data_root / "DIV2K_valid_HR", data_root / "DIV2K_valid_LR_bicubic" / "X4")
    urban_pairs = find_urban100_pairs(data_root / "Urban100")

    return {
        "calib": CenterCropSRDataset(train_pairs[:n_calib], hr_crop=hr_crop),
        "train": RandomCropSRDataset(train_pairs[n_calib:], hr_crop=hr_crop, seed=seed),
        "div2k_val": CenterCropSRDataset(val_pairs, hr_crop=hr_crop),
        "urban100": CenterCropSRDataset(urban_pairs, hr_crop=hr_crop),
    }


def build_urban100_negative_control_split(
    urban_ds: CenterCropSRDataset,
    *,
    border_trim: int = 16,
    quantile: float = 0.25,
) -> dict[str, Any]:
    """Objective GT-only split of Urban100 into periodic-texture vs smooth/isotropic quarters."""
    scores: list[tuple[str, float]] = []
    for item in urban_ds.items:
        stem, _, hr = item
        spec = compute_windowed_power_spectrum(hr[None], border_trim=border_trim, window="hann")[0]
        h, w = spec.shape
        rings = make_radial_band_masks(h, w, n_bands=8, device=spec.device)
        mid_high = rings[2:6]
        ratios = []
        for m in mid_high:
            vals = spec[m]
            med = torch.median(vals).clamp_min(1e-12)
            p99 = torch.quantile(vals, 0.99)
            ratios.append(float((p99 / med).item()))
        scores.append((stem, float(np.mean(ratios))))

    ranked = sorted(scores, key=lambda kv: kv[1])
    k = max(1, int(math.floor(len(ranked) * quantile)))
    smooth_ids = [s for s, _ in ranked[:k]]
    periodic_ids = [s for s, _ in ranked[-k:]]
    return {
        "quantile": quantile,
        "border_trim": border_trim,
        "smooth_ids": smooth_ids,
        "periodic_texture_ids": periodic_ids,
        "scores": dict(scores),
    }
