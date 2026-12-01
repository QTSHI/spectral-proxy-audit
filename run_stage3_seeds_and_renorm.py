#!/usr/bin/env python3
"""Stage 3 Targeted Experiments:
1. Explicit norm-rescaling ablation (C4c_renorm vs unrescaled C4c_harmonic_notch) at r=10.
2. 3-seed variance audit (seeds 20261130, 20261131, 20261132) on core arms
   (C2_raw, C4a_step_azim, C4c_harmonic_notch, C4c_renorm) for EDSR-x4 & SwinIR-x4.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import lpips
import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from blind_spectral_probe import (  # noqa: E402
    compute_windowed_power_spectrum,
    make_harmonic_prior_b2,
    verify_prediction_lock,
)
from eval_spectral_prediction import _infer_dataset, _load_ckpt_model  # noqa: E402
from iso_gain_intervention import (  # noqa: E402
    SpectralGradientController,
    _GradTransformFn,
    build_isolated_harmonic_notch,
)
from sr_data import DEFAULT_DATA_ROOT, load_eval_only_datasets, load_train_only_dataset  # noqa: E402
from sr_models import compute_psnr, load_pretrained_sr  # noqa: E402

RUN_DIR = ROOT / "runs/gate1_blind_test"
STAGE3_DIR = ROOT / "runs/stage3_seeds_renorm"
SEEDS = (20261130, 20261131, 20261132)
CORE_ARMS = ("C2_raw", "C4a_step_azim", "C4c_harmonic_notch", "C4c_renorm")


class RenormNotchController(SpectralGradientController):
    """Harmonic notch WITH explicit gradient-norm rescaling (||T(g)||_2 == ||g||_2)."""

    def transform_grad(self, grad: Tensor) -> Tensor:
        out = self._apply_gain(grad, self.notch_gain)
        g_norm = grad.float().norm().clamp_min(1e-12)
        o_norm = out.float().norm().clamp_min(1e-12)
        out = out * (g_norm / o_norm).to(dtype=out.dtype)
        self.last_scale_ratio = float((out.float().norm() / g_norm).item())
        return out


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _ckpt_path(arch: str, arm: str, seed: int) -> Path:
    if seed == 20261130 and arm in ("C2_raw", "C4a_step_azim", "C4c_harmonic_notch"):
        p = RUN_DIR / "gate2_finetune" / arch / arm / "r_10.0" / "step_1500.pt"
        if p.is_file():
            return p
    return STAGE3_DIR / "finetune" / arch / arm / f"seed_{seed}" / "step_1500.pt"


def train_one(arch: str, arm: str, seed: int, device: torch.device, steps: int = 1500) -> None:
    torch.set_num_threads(4)
    ckpt_p = _ckpt_path(arch, arm, seed)
    if ckpt_p.is_file():
        print(f"[skip] {arch}/{arm}/seed_{seed} exists at {ckpt_p}", flush=True)
        return

    lock_meta = verify_prediction_lock(RUN_DIR / "lock" / arch)
    r0 = float(lock_meta["initial_grad_norm_ratio_lpips_over_l1"])
    w_lpips = float(10.0 / max(r0, 1e-12))

    _seed_all(seed)
    train_ds = load_train_only_dataset(DEFAULT_DATA_ROOT, n_calib=16, hr_crop=256, seed=20261130)
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(train_ds, batch_size=8, shuffle=True, drop_last=True, generator=gen)
    loader_iter = iter(loader)

    model = load_pretrained_sr(arch, device, trainable=True)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    lpips_fn = lpips.LPIPS(net="vgg").to(device).eval().requires_grad_(False)
    ws = 8 if arch == "swinir_x4" else None

    if arm == "C4c_renorm":
        ctrl: SpectralGradientController | None = RenormNotchController("C4c_harmonic_notch", 256, 256, device, window_size=ws)
    elif arm in ("C4a_step_azim", "C4c_harmonic_notch"):
        ctrl = SpectralGradientController(arm, 256, 256, device, window_size=ws)
    else:
        ctrl = None

    ckpt_p.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    ratios = []
    for _ in range(1, steps + 1):
        try:
            batch = next(loader_iter)
        except StopIteration:
            loader_iter = iter(loader)
            batch = next(loader_iter)
        lr_in = batch["lr"].to(device)
        hr_gt = batch["hr"].to(device)
        opt.zero_grad(set_to_none=True)
        pred = model(lr_in)
        l_fid = F.l1_loss(pred, hr_gt)
        if ctrl is not None:
            p_hook = _GradTransformFn.apply(pred, ctrl)
            l_pr = lpips_fn(2.0 * p_hook - 1.0, 2.0 * hr_gt - 1.0).mean()
        else:
            l_pr = lpips_fn(2.0 * pred - 1.0, 2.0 * hr_gt - 1.0).mean()
        loss = l_fid + w_lpips * l_pr
        loss.backward()
        if ctrl is not None:
            ratios.append(ctrl.last_scale_ratio)
        opt.step()

    elapsed = time.perf_counter() - t0
    tmp = ckpt_p.with_suffix(".pt.tmp")
    torch.save(
        {
            "model": arch,
            "arm": arm,
            "seed": seed,
            "ratio": 10.0,
            "w_lpips": w_lpips,
            "steps": steps,
            "elapsed_s": elapsed,
            "mean_grad_scale_ratio": float(np.mean(ratios)) if ratios else 1.0,
            "state_dict": model.state_dict(),
        },
        tmp,
    )
    tmp.replace(ckpt_p)
    print(f"[stage3 {arch}/{arm}/seed_{seed}] done in {elapsed:.1f}s (scale={float(np.mean(ratios)) if ratios else 1.0:.4f})", flush=True)


def eval_all(device: torch.device) -> None:
    torch.set_num_threads(4)
    ds_all = load_eval_only_datasets(DEFAULT_DATA_ROOT, hr_crop=256)
    div2k = ds_all["div2k_val"]
    urban = ds_all["urban100"]
    split = json.loads((RUN_DIR / "lock/edsr_x4/urban100_neg_ctrl_split.json").read_text())
    per_set = set(split["periodic_texture_ids"])
    smo_set = set(split["smooth_ids"])
    per_idx = [i for i in range(len(urban)) if str(urban[i].get("id", urban[i].get("name", f"img_{i+1:03d}"))) in per_set]
    smo_idx = [i for i in range(len(urban)) if str(urban[i].get("id", urban[i].get("name", f"img_{i+1:03d}"))) in smo_set]

    lp_vgg = lpips.LPIPS(net="vgg").to(device).eval().requires_grad_(False)
    lp_alex = lpips.LPIPS(net="alex").to(device).eval().requires_grad_(False)

    def _eval_lpips(fn, pred: Tensor, hr: Tensor) -> float:
        vals = []
        with torch.no_grad():
            for i in range(0, len(hr), 10):
                p = pred[i : i + 10].to(device)
                h = hr[i : i + 10].to(device)
                vals.append(fn(2.0 * p - 1.0, 2.0 * h - 1.0).view(-1).cpu().numpy())
        return float(np.concatenate(vals).mean())

    out: dict[str, Any] = {"seeds": list(SEEDS), "models": {}}
    for arch in ("edsr_x4", "swinir_x4"):
        ws = 8 if arch == "swinir_x4" else None
        notch_224 = build_isolated_harmonic_notch(224, 224, strides=(2, 4), window_size=ws, sigma=2.5, attenuation=0.92)
        m_harm = (notch_224 < 0.90)
        dil = F.max_pool2d(m_harm.float()[None, None], kernel_size=9, stride=1, padding=4)[0, 0] > 0.5
        m_adj = dil & (~m_harm)
        m_comp = (~m_harm) & (~m_adj)
        # Exact same Harm. Ex. core mask as iso_gain_intervention.py (attenuation=1.0, < 0.5)
        notch_core_mask_np = (
            build_isolated_harmonic_notch(224, 224, strides=(2, 4), window_size=ws, sigma=2.5, attenuation=1.0) < 0.5
        ).numpy()

        # w0 reference
        m0 = _load_ckpt_model(arch, RUN_DIR / f"conflict_finetune/{arch}/w0/step_1500.pt", device)
        _, hr_d, x0_d = _infer_dataset(m0, div2k, device)
        _, hr_u, x0_u = _infer_dataset(m0, urban, device)
        vgg_w0_d = _eval_lpips(lp_vgg, x0_d, hr_d)
        s_xhr_d = compute_windowed_power_spectrum(hr_d, border_trim=16, window="hann").numpy()
        notch_mask_np = notch_core_mask_np
        del m0
        torch.cuda.empty_cache()

        arch_out: dict[str, Any] = {"arms": {}}
        for arm in CORE_ARMS:
            seed_rows = []
            for s in SEEDS:
                cp = _ckpt_path(arch, arm, s)
                ck = torch.load(str(cp), map_location="cpu", weights_only=True)
                mw = _load_ckpt_model(arch, cp, device)
                _, _, xw_d = _infer_dataset(mw, div2k, device)
                _, _, xw_u = _infer_dataset(mw, urban, device)
                del mw
                torch.cuda.empty_cache()

                psnr_d = float(compute_psnr(xw_d, hr_d).mean().item())
                vgg_d = _eval_lpips(lp_vgg, xw_d, hr_d)
                alex_d = _eval_lpips(lp_alex, xw_d, hr_d)
                psnr_u_arr = compute_psnr(xw_u, hr_u).numpy()
                per_psnr = float(psnr_u_arr[per_idx].mean())
                smo_psnr = float(psnr_u_arr[smo_idx].mean())

                s_xw_d = compute_windowed_power_spectrum(xw_d, border_trim=16, window="hann").numpy()
                ex_2d = np.maximum(0.0, np.log((s_xw_d + 1e-12) / (s_xhr_d + 1e-12)))
                all2d_ex = float(ex_2d.mean(axis=(1, 2)).mean())
                harm_ex = float(ex_2d[:, notch_mask_np].mean(axis=1).mean())

                # Exact Parseval linear error power
                err = (xw_d - hr_d)[:, :, 16:-16, 16:-16].float()
                pwr = torch.fft.fftshift(torch.fft.fft2(err, norm="ortho"), dim=(-2, -1)).abs().square().mean(dim=(0, 1))
                p_tot = float(pwr.sum().item())
                p_h = float(pwr[m_harm].sum().item())
                p_a = float(pwr[m_adj].sum().item())
                p_c = float(pwr[m_comp].sum().item())

                seed_rows.append(
                    {
                        "seed": s,
                        "grad_scale_ratio": float(ck.get("mean_grad_scale_ratio", 1.0)),
                        "div2k_psnr": psnr_d,
                        "div2k_lpips_vgg": vgg_d,
                        "div2k_proxy_gain_vgg": vgg_w0_d - vgg_d,
                        "div2k_lpips_alex": alex_d,
                        "div2k_harm_ex": harm_ex,
                        "div2k_all2d_ex": all2d_ex,
                        "urban_periodic_psnr": per_psnr,
                        "urban_smooth_psnr": smo_psnr,
                        "err_pwr_total": p_tot,
                        "err_pwr_harm": p_h,
                        "err_pwr_adj": p_a,
                        "err_pwr_comp": p_c,
                    }
                )
            # Mean & sample std (ddof=1)
            keys = [k for k in seed_rows[0] if k != "seed"]
            agg = {
                k: {
                    "mean": float(np.mean([r[k] for r in seed_rows])),
                    "std": float(np.std([r[k] for r in seed_rows], ddof=1)),
                }
                for k in keys
            }
            arch_out["arms"][arm] = {"per_seed": seed_rows, "summary": agg}
        out["models"][arch] = arch_out

    out_p = ROOT / "paper" / "stage3_seeds_renorm.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2))
    print(f"SAVED {out_p}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["train", "eval"], required=True)
    parser.add_argument("--arch", choices=["edsr_x4", "swinir_x4"], default="edsr_x4")
    parser.add_argument("--arm", choices=list(CORE_ARMS), default="C4c_renorm")
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.phase == "train":
        train_one(args.arch, args.arm, args.seed, device)
    else:
        eval_all(device)


if __name__ == "__main__":
    main()
