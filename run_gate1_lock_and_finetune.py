#!/usr/bin/env python3
"""Gate 1 Blind Test: Pre-registered SHA-256 prediction lock & controlled fine-tuning."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import lpips
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from blind_spectral_probe import (  # noqa: E402
    _sha256_file,
    run_blind_probe,
    save_prediction_lock,
    verify_prediction_lock,
)
from sr_data import (  # noqa: E402
    DEFAULT_DATA_ROOT,
    build_urban100_negative_control_split,
    load_gate1_datasets,
    load_train_only_dataset,
)
from sr_models import compute_psnr, load_pretrained_sr  # noqa: E402

TARGET_RATIOS = (0.0, 0.3, 1.0, 3.0)
SAVE_STEPS = (100, 500, 1000, 2000)


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def verify_pretrained_psnr(
    model_name: str,
    val_ds: Any,
    device: torch.device,
    *,
    n_check: int = 10,
    min_psnr: float = 27.5,
) -> float:
    model = load_pretrained_sr(model_name, device, trainable=False)
    psnrs = []
    with torch.no_grad():
        for i in range(min(n_check, len(val_ds))):
            item = val_ds[i]
            lr = item["lr"][None].to(device)
            hr = item["hr"][None].to(device)
            pred = model(lr)
            psnrs.append(float(compute_psnr(pred, hr).item()))
    mean_psnr = float(np.mean(psnrs))
    if mean_psnr < min_psnr:
        raise AssertionError(f"{model_name} pretrained PSNR={mean_psnr:.2f} dB < {min_psnr} dB")
    return mean_psnr


def _compute_initial_grad_ratio(
    model: torch.nn.Module,
    calib_batches: list[dict[str, torch.Tensor]],
    lpips_fn: torch.nn.Module,
) -> float:
    params = [p for p in model.parameters() if p.requires_grad]
    g_l1 = [torch.zeros_like(p) for p in params]
    g_lp = [torch.zeros_like(p) for p in params]
    n = float(len(calib_batches))
    for b in calib_batches:
        model.zero_grad(set_to_none=True)
        pred = model(b["lr"])
        l1 = F.l1_loss(pred, b["hr"])
        for acc, g in zip(g_l1, torch.autograd.grad(l1, params)):
            acc.add_(g.detach() / n)

        model.zero_grad(set_to_none=True)
        pred = model(b["lr"])
        lp = lpips_fn(2.0 * pred - 1.0, 2.0 * b["hr"] - 1.0).mean()
        for acc, g in zip(g_lp, torch.autograd.grad(lp, params)):
            acc.add_(g.detach() / n)

    norm_l1 = math.sqrt(sum(float(g.double().square().sum().item()) for g in g_l1))
    norm_lp = math.sqrt(sum(float(g.double().square().sum().item()) for g in g_lp))
    return norm_lp / max(norm_l1, 1e-12)


def run_lock_phase(out_dir: Path, data_root: Path, device: torch.device) -> None:
    ds = load_gate1_datasets(data_root, n_calib=16, hr_crop=256, seed=20261130)
    neg_split = build_urban100_negative_control_split(ds["urban100"], border_trim=16, quantile=0.25)

    lpips_fn = lpips.LPIPS(net="vgg").to(device)
    lpips_fn.eval().requires_grad_(False)

    calib_batches = []
    for i in range(0, len(ds["calib"]), 4):
        items = [ds["calib"][j] for j in range(i, i + 4)]
        calib_batches.append({
            "lr": torch.stack([it["lr"] for it in items], dim=0).to(device),
            "hr": torch.stack([it["hr"] for it in items], dim=0).to(device),
        })

    model_specs = [
        ("edsr_x4", None),
        ("swinir_x4", 8),
    ]
    for mname, win_sz in model_specs:
        mean_psnr = verify_pretrained_psnr(mname, ds["div2k_val"], device)
        print(f"[verify] {mname} pretrained DIV2K-Val(10) PSNR = {mean_psnr:.2f} dB")

        model = load_pretrained_sr(mname, device, trainable=True)
        r0 = _compute_initial_grad_ratio(model, calib_batches, lpips_fn)
        w_schedule = {f"{r:.1f}": (0.0 if r == 0.0 else float(r / max(r0, 1e-12))) for r in TARGET_RATIOS}

        res = run_blind_probe(
            model,
            calib_batches,
            forward_fn=lambda m, b: m(b["lr"]),
            fidelity_loss_fn=lambda x, b: F.l1_loss(x, b["hr"]),
            proxy_loss_fn=lambda x, b: lpips_fn(2.0 * x - 1.0, 2.0 * b["hr"] - 1.0).mean(),
            get_hr_fn=lambda b: b["hr"],
            alpha=1e-4,
            hutchinson_samples=16,
            border_trim=16,
            window="hann",
            color_mode="rgb_sum",
            n_bands=8,
            strides=(2, 4),
            window_size=win_sz,
            harmonic_sigma=1.5,
            seed=20261130,
        )

        assert res.metadata["rollback"]["max_abs_param_diff"] == 0.0
        assert res.metadata["rollback"]["max_abs_output_diff"] == 0.0
        assert res.metadata["step_invariance_cos_alpha_01alpha"] > 0.99, (
            f"{mname} step invariance too low: {res.metadata['step_invariance_cos_alpha_01alpha']}"
        )

        lock_dir = out_dir / "lock" / mname
        lock_dir.mkdir(parents=True, exist_ok=True)
        neg_path = lock_dir / "urban100_neg_ctrl_split.json"
        neg_path.write_text(json.dumps(neg_split, indent=2))

        sha_path = save_prediction_lock(
            lock_dir,
            res,
            extra_meta={
                "model": mname,
                "pretrained_div2k_val10_psnr": mean_psnr,
                "initial_grad_norm_ratio_lpips_over_l1": r0,
                "w_schedule": w_schedule,
                "target_ratios": list(TARGET_RATIOS),
                "save_steps": list(SAVE_STEPS),
                "lr": 5e-5,
                "batch_size": 8,
            },
        )
        # Also append urban100_neg_ctrl_split.json to prediction_lock.sha256
        with sha_path.open("a") as f:
            f.write(f"{_sha256_file(neg_path)}  urban100_neg_ctrl_split.json\n")

        verify_prediction_lock(lock_dir)
        print(f"[locked] {mname}: r0={r0:.4f}, w_schedule={w_schedule}")
        print(sha_path.read_text().strip())


def run_finetune_phase(
    model_name: str,
    out_dir: Path,
    data_root: Path,
    device: torch.device,
    *,
    ratios: list[str] | None = None,
    overwrite: bool = False,
) -> None:
    lock_dir = out_dir / "lock" / model_name
    meta = verify_prediction_lock(lock_dir)
    w_schedule: dict[str, float] = meta["w_schedule"]
    selected_ratios = ratios if ratios is not None else list(w_schedule.keys())

    lpips_fn = lpips.LPIPS(net="vgg").to(device)
    lpips_fn.eval().requires_grad_(False)

    total_steps = max(SAVE_STEPS)
    batch_size = int(meta["batch_size"])
    lr_val = float(meta["lr"])

    for r_str in selected_ratios:
        if r_str not in w_schedule:
            raise ValueError(f"Unknown ratio {r_str!r}; expected one of {list(w_schedule.keys())}")
        w_val = float(w_schedule[r_str])
        run_dir = out_dir / "finetune" / model_name / f"ratio_{r_str}"
        final_ckpt = run_dir / f"step_{total_steps}.pt"
        if not overwrite and final_ckpt.is_file():
            print(f"[skip] {model_name} ratio={r_str} already has {final_ckpt.name}")
            continue

        _seed_all(20261130)
        train_ds = load_train_only_dataset(data_root, n_calib=16, hr_crop=256, seed=20261130)
        gen = torch.Generator().manual_seed(20261130)
        loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True, generator=gen)
        loader_iter = iter(loader)

        model = load_pretrained_sr(model_name, device, trainable=True)
        opt = torch.optim.Adam(model.parameters(), lr=lr_val)

        run_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()

        for step in range(1, total_steps + 1):
            try:
                batch = next(loader_iter)
            except StopIteration:
                loader_iter = iter(loader)
                batch = next(loader_iter)

            lr_in = batch["lr"].to(device)
            hr_gt = batch["hr"].to(device)

            opt.zero_grad(set_to_none=True)
            pred = model(lr_in)
            loss_l1 = F.l1_loss(pred, hr_gt)
            if w_val > 0.0:
                loss_lp = lpips_fn(2.0 * pred - 1.0, 2.0 * hr_gt - 1.0).mean()
                loss = loss_l1 + w_val * loss_lp
            else:
                loss = loss_l1
            loss.backward()
            opt.step()

            if step in SAVE_STEPS:
                ckpt_p = run_dir / f"step_{step}.pt"
                tmp_p = ckpt_p.with_suffix(".pt.tmp")
                torch.save(
                    {
                        "model": model_name,
                        "ratio": r_str,
                        "w": w_val,
                        "step": step,
                        "state_dict": model.state_dict(),
                    },
                    tmp_p,
                )
                tmp_p.replace(ckpt_p)
                print(
                    f"[{model_name} ratio={r_str} w={w_val:.5f}] step={step}/{total_steps} "
                    f"loss={float(loss.item()):.4f} elapsed={time.perf_counter()-t0:.1f}s"
                )


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate 1 lock and fine-tune runner.")
    parser.add_argument("--phase", choices=["lock", "finetune"], required=True)
    parser.add_argument("--model", choices=["edsr_x4", "swinir_x4"], default="edsr_x4")
    parser.add_argument("--ratios", nargs="+", default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    if args.phase == "lock":
        run_lock_phase(args.out_dir, args.data_root, device)
    else:
        run_finetune_phase(
            args.model, args.out_dir, args.data_root, device, ratios=args.ratios, overwrite=args.overwrite
        )


if __name__ == "__main__":
    main()
