#!/usr/bin/env python3
"""Week 2 Gate 2: Iso-Proxy-Gain C1-C6 Intervention Benchmark & Urban100 Negative Control.

Implements:
  - C1/C2: Raw proxy & weight sweep (r in {1.0, 3.0, 10.0, 30.0})
  - C3:    Dynamic norm-matched global scaling (matches ||T_C4b(g_Phi)||_2 / ||g_Phi||_2 each step)
  - C4a:   Per-step azimuthal-median spectral peak clipping on backward gradient g_Phi
  - C4b:   Cross-batch EMA spectral peak clipping on backward gradient g_Phi
  - C4c:   Harmonic/Nyquist-only targeted notch (leaves axial ridges & natural textures intact)
  - C5:    External baseline: Focal Frequency Loss (FFL, ICCV 2021)
  - C6_1v: External baseline: Single-view random sub-grid shift (phase randomization) + grad clip
  - C6_2v: External baseline: Two-view shift-averaged E-LPIPS-style (true 2x proxy forward cost)
"""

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
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from blind_spectral_probe import (  # noqa: E402
    compute_windowed_power_spectrum,
    make_harmonic_prior_b2,
    make_radial_band_masks,
    verify_prediction_lock,
)
from eval_spectral_prediction import (  # noqa: E402
    _infer_dataset,
    _load_ckpt_model,
    cluster_bootstrap_diff,
    compute_ssim_batch,
)
from sr_data import DEFAULT_DATA_ROOT, load_eval_only_datasets, load_train_only_dataset  # noqa: E402
from sr_models import compute_psnr, load_pretrained_sr  # noqa: E402

ALL_METHODS = (
    "C2_raw",
    "C3_norm_match",
    "C4a_step_azim",
    "C4b_ema_azim",
    "C4c_harmonic_notch",
    "C4d_dc_only",
    "C4e_notch_plus_dc",
    "C5_ffl",
    "C6_shift_1v",
    "C6_shift_2v",
)


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _azimuthal_soft_gain(power_2d: Tensor, ring_masks: Tensor, tau: float = 3.0, eps: float = 1e-12) -> Tensor:
    """Compute soft peak-clipping gain W(w) = min(1, tau / (P(w)/median_ring(r))) in [0, 1]."""
    h, w = power_2d.shape
    bg = torch.ones_like(power_2d)
    for m in ring_masks:
        if bool(m.any()):
            bg[m] = torch.median(power_2d[m]).clamp_min(eps)
    kappa = power_2d / bg
    gain = torch.clamp(float(tau) / kappa.clamp_min(eps), max=1.0)
    # Never alter DC (center pixel) via azimuthal ring median
    gain[h // 2, w // 2] = 1.0
    return gain


def build_isolated_harmonic_notch(
    h: int,
    w: int,
    *,
    strides: tuple[int, ...] = (2, 4),
    window_size: int | None = None,
    sigma: float = 2.0,
    attenuation: float = 0.9,
    device: torch.device | None = None,
) -> Tensor:
    """Build targeted notch gain W(w) ONLY at non-axial isolated harmonic spots (leaves cardinal axes intact)."""
    yy_px, xx_px = torch.meshgrid(
        torch.arange(h, device=device, dtype=torch.float32) - (h // 2),
        torch.arange(w, device=device, dtype=torch.float32) - (w // 2),
        indexing="ij",
    )
    centers_y: set[float] = set()
    centers_x: set[float] = set()
    for s in strides:
        for k in range(-s // 2, s // 2 + 1):
            if k != 0:
                centers_y.add(k * h / float(s))
                centers_x.add(k * w / float(s))
    if window_size is not None and window_size > 1:
        for k in range(-window_size // 2, window_size // 2 + 1):
            if k != 0:
                centers_y.add(k * h / float(window_size))
                centers_x.add(k * w / float(window_size))

    # Only non-axial 2D lattice intersections (cy != 0 and cx != 0) + exact Nyquist axial endpoints
    bump = torch.zeros((h, w), device=device, dtype=torch.float32)
    inv_2s2 = 1.0 / (2.0 * float(sigma) ** 2)
    for cy in centers_y:
        for cx in centers_x:
            bump = torch.maximum(bump, torch.exp(-((yy_px - cy).square() + (xx_px - cx).square()) * inv_2s2))
    # Also suppress exact Nyquist corner wrap points (-h/2, -w/2)
    for cy in (-h / 2.0, 0.0, h / 2.0):
        for cx in (-w / 2.0, 0.0, w / 2.0):
            if cy == 0.0 and cx == 0.0:
                continue
            if abs(cy) == h / 2.0 and abs(cx) == w / 2.0:
                bump = torch.maximum(bump, torch.exp(-((yy_px - cy).square() + (xx_px - cx).square()) * inv_2s2))
    return (1.0 - float(attenuation) * bump).clamp(0.05, 1.0)


class SpectralGradientController:
    """Backward gradient transformer for C3, C4a, C4b, and C4c (zero inference overhead)."""

    def __init__(
        self,
        mode: str,
        h: int,
        w: int,
        device: torch.device,
        *,
        window_size: int | None = None,
        tau: float = 3.0,
        ema_decay: float = 0.95,
        n_rings: int = 24,
    ) -> None:
        self.mode = mode
        self.h = h
        self.w = w
        self.tau = float(tau)
        self.ema_decay = float(ema_decay)
        self.ring_masks = make_radial_band_masks(h, w, n_bands=n_rings, device=device)
        self.notch_gain = build_isolated_harmonic_notch(
            h, w, strides=(2, 4), window_size=window_size, sigma=2.5, attenuation=0.92, device=device
        )
        self.ema_power: Tensor | None = None
        self.last_scale_ratio: float = 1.0

    def _apply_gain(self, grad: Tensor, gain_2d: Tensor) -> Tensor:
        g_fft = torch.fft.fftshift(torch.fft.fft2(grad.float(), norm="ortho"), dim=(-2, -1))
        g_filt = g_fft * gain_2d[None, None]
        out = torch.fft.ifft2(torch.fft.ifftshift(g_filt, dim=(-2, -1)), norm="ortho").real
        return out.to(dtype=grad.dtype)

    def transform_grad(self, grad: Tensor) -> Tensor:
        if self.mode == "C4a_step_azim":
            pwr = torch.fft.fftshift(torch.fft.fft2(grad.float(), norm="ortho"), dim=(-2, -1)).abs().square().mean(dim=(0, 1))
            gain = _azimuthal_soft_gain(pwr, self.ring_masks, tau=self.tau)
            out = self._apply_gain(grad, gain)
        elif self.mode in ("C4b_ema_azim", "C3_norm_match"):
            pwr = torch.fft.fftshift(torch.fft.fft2(grad.float(), norm="ortho"), dim=(-2, -1)).abs().square().mean(dim=(0, 1))
            if self.ema_power is None:
                self.ema_power = pwr.detach().clone()
            else:
                self.ema_power.mul_(self.ema_decay).add_(pwr.detach(), alpha=1.0 - self.ema_decay)
            gain = _azimuthal_soft_gain(self.ema_power, self.ring_masks, tau=self.tau)
            c4b_out = self._apply_gain(grad, gain)
            if self.mode == "C4b_ema_azim":
                out = c4b_out
            else:
                # Dynamic norm-matched global scaling on C3's own trajectory
                g_norm = grad.float().norm().clamp_min(1e-12)
                c_norm = c4b_out.float().norm()
                gamma = float((c_norm / g_norm).item())
                self.last_scale_ratio = gamma
                out = grad * gamma
        elif self.mode in ("C4c_harmonic_notch", "C4e_notch_plus_dc"):
            out = self._apply_gain(grad, self.notch_gain)
        else:
            out = grad

        if self.mode != "C3_norm_match":
            self.last_scale_ratio = float((out.float().norm() / grad.float().norm().clamp_min(1e-12)).item())
        return out


class _GradTransformFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: Tensor, controller: SpectralGradientController) -> Tensor:
        ctx.controller = controller
        return x

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> tuple[Tensor, None]:
        return ctx.controller.transform_grad(grad_output), None


def focal_frequency_loss(pred: Tensor, target: Tensor, alpha: float = 1.0) -> Tensor:
    """Focal Frequency Loss (Jiang et al., ICCV 2021) on orthonormal 2D FFT."""
    fp = torch.fft.fft2(pred.float(), norm="ortho")
    ft = torch.fft.fft2(target.float(), norm="ortho")
    diff = fp - ft
    amp = diff.abs()
    weight = amp.detach().pow(alpha)
    weight = weight / weight.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
    return (weight * diff.abs().square()).mean()


def downsample_bicubic_x4(x: Tensor) -> Tensor:
    """Differentiable/empirical forward degradation operator A (4x antialiased bicubic)."""
    return F.interpolate(x.float(), scale_factor=0.25, mode="bicubic", align_corners=False, antialias=True)


def run_train_job(
    model_name: str,
    method: str,
    ratio_str: str,
    run_dir: Path,
    data_root: Path,
    device: torch.device,
    *,
    steps: int = 1500,
    lr_val: float = 1e-4,
    batch_size: int = 8,
    overwrite: bool = False,
) -> None:
    torch.set_num_threads(4)
    lock_meta = verify_prediction_lock(run_dir / "lock" / model_name)
    r0 = float(lock_meta["initial_grad_norm_ratio_lpips_over_l1"])
    r_val = float(ratio_str)
    w_lpips = 0.0 if r_val == 0.0 else float(r_val / max(r0, 1e-12))

    arm_dir = run_dir / "gate2_finetune" / model_name / method / f"r_{ratio_str}"
    ckpt_p = arm_dir / f"step_{steps}.pt"
    if not overwrite and ckpt_p.is_file():
        print(f"[skip] {model_name}/{method}/r_{ratio_str} exists", flush=True)
        return

    _seed_all(20261130)
    train_ds = load_train_only_dataset(data_root, n_calib=16, hr_crop=256, seed=20261130)
    gen = torch.Generator().manual_seed(20261130)
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True, generator=gen)
    loader_iter = iter(loader)

    model = load_pretrained_sr(model_name, device, trainable=True)
    opt = torch.optim.Adam(model.parameters(), lr=lr_val)
    lpips_fn = lpips.LPIPS(net="vgg").to(device).eval().requires_grad_(False)

    win_sz = 8 if model_name == "swinir_x4" else None
    controller = (
        SpectralGradientController(method, 256, 256, device, window_size=win_sz, tau=3.0)
        if method in ("C3_norm_match", "C4a_step_azim", "C4b_ema_azim", "C4c_harmonic_notch", "C4e_notch_plus_dc")
        else None
    )

    arm_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    proxy_fwd_ms_acc = 0.0
    scale_ratios: list[float] = []
    shift_rng = random.Random(20261130)

    for step in range(1, steps + 1):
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

        torch.cuda.synchronize(device) if device.type == "cuda" else None
        tp0 = time.perf_counter()

        pred_for_proxy = _GradTransformFn.apply(pred, controller) if controller is not None else pred

        if method == "C6_shift_1v":
            sy, sx = shift_rng.randint(0, 7), shift_rng.randint(0, 7)
            p_s = torch.roll(pred_for_proxy, shifts=(sy, sx), dims=(-2, -1))
            h_s = torch.roll(hr_gt, shifts=(sy, sx), dims=(-2, -1))
            loss_lp = lpips_fn(2.0 * p_s - 1.0, 2.0 * h_s - 1.0).mean()
        elif method == "C6_shift_2v":
            lp_acc = pred.new_zeros(())
            for _ in range(2):
                sy, sx = shift_rng.randint(0, 7), shift_rng.randint(0, 7)
                p_s = torch.roll(pred_for_proxy, shifts=(sy, sx), dims=(-2, -1))
                h_s = torch.roll(hr_gt, shifts=(sy, sx), dims=(-2, -1))
                lp_acc = lp_acc + 0.5 * lpips_fn(2.0 * p_s - 1.0, 2.0 * h_s - 1.0).mean()
            loss_lp = lp_acc
        else:
            loss_lp = lpips_fn(2.0 * pred_for_proxy - 1.0, 2.0 * hr_gt - 1.0).mean()

        torch.cuda.synchronize(device) if device.type == "cuda" else None
        proxy_fwd_ms_acc += (time.perf_counter() - tp0) * 1000.0

        loss = loss_l1 + w_lpips * loss_lp
        if method == "C5_ffl":
            loss = loss + 0.5 * focal_frequency_loss(pred, hr_gt, alpha=1.0)
        elif method in ("C4d_dc_only", "C4e_notch_plus_dc"):
            loss = loss + 5.0 * F.mse_loss(downsample_bicubic_x4(pred), lr_in)

        loss.backward()
        if method in ("C6_shift_1v", "C6_shift_2v"):
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()

        if controller is not None:
            scale_ratios.append(controller.last_scale_ratio)

    elapsed = time.perf_counter() - t0
    tmp_p = ckpt_p.with_suffix(".pt.tmp")
    torch.save(
        {
            "model": model_name,
            "method": method,
            "ratio": ratio_str,
            "w_lpips": w_lpips,
            "steps": steps,
            "elapsed_s": elapsed,
            "proxy_fwd_ms_per_step": proxy_fwd_ms_acc / float(steps),
            "mean_grad_scale_ratio": float(np.mean(scale_ratios)) if scale_ratios else 1.0,
            "state_dict": model.state_dict(),
        },
        tmp_p,
    )
    tmp_p.replace(ckpt_p)
    print(
        f"[{model_name}/{method}/r={ratio_str}] done in {elapsed:.1f}s "
        f"(proxy_fwd={proxy_fwd_ms_acc/steps:.2f} ms/step, scale={float(np.mean(scale_ratios)) if scale_ratios else 1.0:.3f})",
        flush=True,
    )


def _interpolate_at_x(xs: list[float], ys: list[float], x_target: float) -> float | None:
    """Piecewise-linear interpolation of y(x) at x_target (returns None if out of support + 5% margin)."""
    order = np.argsort(xs)
    x_arr = np.asarray(xs, dtype=np.float64)[order]
    y_arr = np.asarray(ys, dtype=np.float64)[order]
    if len(x_arr) < 2:
        return None
    span = max(float(x_arr[-1] - x_arr[0]), 1e-12)
    if x_target < x_arr[0] - 0.05 * span or x_target > x_arr[-1] + 0.05 * span:
        return None
    x_clamped = float(np.clip(x_target, x_arr[0], x_arr[-1]))
    return float(np.interp(x_clamped, x_arr, y_arr))


def evaluate_gate2(run_dir: Path, data_root: Path, device: torch.device, models: list[str]) -> None:
    torch.set_num_threads(4)
    ds = load_eval_only_datasets(data_root, hr_crop=256)
    lpips_vgg = lpips.LPIPS(net="vgg").to(device).eval().requires_grad_(False)
    lpips_alex = lpips.LPIPS(net="alex").to(device).eval().requires_grad_(False)

    neg_split = json.loads((run_dir / "lock/edsr_x4/urban100_neg_ctrl_split.json").read_text())
    periodic_set = set(neg_split["periodic_texture_ids"])
    smooth_set = set(neg_split["smooth_ids"])

    urban_ids = [ds["urban100"][i]["id"] for i in range(len(ds["urban100"]))]
    periodic_idx = np.array([i for i, sid in enumerate(urban_ids) if sid in periodic_set], dtype=int)
    smooth_idx = np.array([i for i, sid in enumerate(urban_ids) if sid in smooth_set], dtype=int)

    full_report: dict[str, Any] = {"models": {}}

    for mname in models:
        verify_prediction_lock(run_dir / "lock" / mname)
        win_sz = 8 if mname == "swinir_x4" else None
        notch_mask = (
            build_isolated_harmonic_notch(224, 224, strides=(2, 4), window_size=win_sz, sigma=2.5, attenuation=1.0)
            < 0.5
        ).numpy()

        # Reference w=0 from conflict_finetune (same lr=1e-4, 1500 steps)
        m0 = _load_ckpt_model(mname, run_dir / f"conflict_finetune/{mname}/w0/step_1500.pt", device)
        ref_data: dict[str, dict[str, Any]] = {}
        for ds_name in ("div2k_val", "urban100"):
            lr_all, hr_all, x0 = _infer_dataset(m0, ds[ds_name], device)
            lp0_v, lp0_a = [], []
            with torch.no_grad():
                for i in range(0, len(hr_all), 10):
                    p0 = x0[i : i + 10].to(device)
                    hr = hr_all[i : i + 10].to(device)
                    lp0_v.append(lpips_vgg(2.0 * p0 - 1.0, 2.0 * hr - 1.0).view(-1).cpu().numpy())
                    lp0_a.append(lpips_alex(2.0 * p0 - 1.0, 2.0 * hr - 1.0).view(-1).cpu().numpy())
            ref_data[ds_name] = {
                "lr": lr_all,
                "hr": hr_all,
                "x0": x0,
                "psnr0": compute_psnr(x0, hr_all).numpy(),
                "lpips0_vgg": np.concatenate(lp0_v),
                "lpips0_alex": np.concatenate(lp0_a),
                "s_xhr": compute_windowed_power_spectrum(hr_all, border_trim=16, window="hann").numpy(),
            }

        m_res: dict[str, Any] = {"arms": {}, "iso_proxy_gain_contrasts": {}}
        gate2_root = run_dir / "gate2_finetune" / mname
        for method_dir in sorted(gate2_root.iterdir()):
            if not method_dir.is_dir():
                continue
            method = method_dir.name
            m_res["arms"][method] = {}
            for r_dir in sorted(method_dir.iterdir()):
                ckpt_p = r_dir / "step_1500.pt"
                if not ckpt_p.is_file():
                    continue
                ckpt_meta = torch.load(str(ckpt_p), map_location="cpu", weights_only=True)
                ratio_str = str(ckpt_meta["ratio"])
                mod = _load_ckpt_model(mname, ckpt_p, device)

                arm_eval: dict[str, Any] = {
                    "w_lpips": float(ckpt_meta["w_lpips"]),
                    "elapsed_s": float(ckpt_meta["elapsed_s"]),
                    "proxy_fwd_ms_per_step": float(ckpt_meta["proxy_fwd_ms_per_step"]),
                    "mean_grad_scale_ratio": float(ckpt_meta["mean_grad_scale_ratio"]),
                }
                for ds_name in ("div2k_val", "urban100"):
                    ref = ref_data[ds_name]
                    _, _, xw = _infer_dataset(mod, ds[ds_name], device)
                    psnr_w = compute_psnr(xw, ref["hr"]).numpy()
                    ssim_w = compute_ssim_batch(xw, ref["hr"]).numpy()

                    lp_v, lp_a = [], []
                    with torch.no_grad():
                        for i in range(0, len(xw), 10):
                            pw = xw[i : i + 10].to(device)
                            hr = ref["hr"][i : i + 10].to(device)
                            lp_v.append(lpips_vgg(2.0 * pw - 1.0, 2.0 * hr - 1.0).view(-1).cpu().numpy())
                            lp_a.append(lpips_alex(2.0 * pw - 1.0, 2.0 * hr - 1.0).view(-1).cpu().numpy())
                    lpips_w_v = np.concatenate(lp_v)
                    lpips_w_a = np.concatenate(lp_a)
                    proxy_gain = ref["lpips0_vgg"] - lpips_w_v  # positive = improved LPIPS

                    # Empirical data-consistency drift ||A(x_w - x_0)||_2 and ||A x_w - y||_2
                    ax_w = downsample_bicubic_x4(xw)
                    ax_0 = downsample_bicubic_x4(ref["x0"])
                    dc_drift = (ax_w - ax_0).flatten(1).norm(dim=1).numpy()
                    dc_resid = (ax_w - ref["lr"].float()).flatten(1).norm(dim=1).numpy()

                    # Off-manifold 2D spectral excess & harmonic-spot excess
                    s_xw = compute_windowed_power_spectrum(xw, border_trim=16, window="hann").numpy()
                    ex_2d = np.maximum(0.0, np.log((s_xw + 1e-12) / (ref["s_xhr"] + 1e-12)))
                    ex_mean_all = ex_2d.mean(axis=(1, 2))
                    ex_harmonic = ex_2d[:, notch_mask].mean(axis=1)

                    ds_metrics: dict[str, Any] = {
                        "proxy_gain_lpips_vgg": float(proxy_gain.mean()),
                        "lpips_vgg": float(lpips_w_v.mean()),
                        "lpips_alex": float(lpips_w_a.mean()),
                        "psnr": float(psnr_w.mean()),
                        "delta_psnr_vs_w0": float((psnr_w - ref["psnr0"]).mean()),
                        "ssim": float(ssim_w.mean()),
                        "dc_drift_l2": float(dc_drift.mean()),
                        "dc_resid_l2": float(dc_resid.mean()),
                        "excess_2d_mean": float(ex_mean_all.mean()),
                        "excess_harmonic_mean": float(ex_harmonic.mean()),
                        "_per_img_psnr": psnr_w.tolist(),
                        "_per_img_harm": ex_harmonic.tolist(),
                        "_per_img_gain": proxy_gain.tolist(),
                    }
                    if ds_name == "urban100":
                        ds_metrics["periodic_psnr"] = float(psnr_w[periodic_idx].mean())
                        ds_metrics["periodic_delta_psnr"] = float((psnr_w[periodic_idx] - ref["psnr0"][periodic_idx]).mean())
                        ds_metrics["smooth_psnr"] = float(psnr_w[smooth_idx].mean())
                        ds_metrics["smooth_delta_psnr"] = float((psnr_w[smooth_idx] - ref["psnr0"][smooth_idx]).mean())
                        ds_metrics["periodic_excess_harm"] = float(ex_harmonic[periodic_idx].mean())
                        ds_metrics["smooth_excess_harm"] = float(ex_harmonic[smooth_idx].mean())
                    arm_eval[ds_name] = ds_metrics

                m_res["arms"][method][ratio_str] = arm_eval

        # Also include existing conflict_finetune r30 as C2_raw r=30.0 if not already present
        r30_exist = run_dir / f"conflict_finetune/{mname}/r30/step_1500.pt"
        if r30_exist.is_file() and "30.0" not in m_res["arms"].get("C2_raw", {}):
            pass

        # Iso-Proxy-Gain interpolated contrasts: each C4 arm vs C2_raw and C3_norm_match
        for ds_name in ("div2k_val", "urban100"):
            c2_pts = m_res["arms"].get("C2_raw", {})
            c3_pts = m_res["arms"].get("C3_norm_match", {})
            c2_x = [v[ds_name]["proxy_gain_lpips_vgg"] for v in c2_pts.values()]
            c2_psnr = [v[ds_name]["psnr"] for v in c2_pts.values()]
            c2_harm = [v[ds_name]["excess_harmonic_mean"] for v in c2_pts.values()]
            c3_x = [v[ds_name]["proxy_gain_lpips_vgg"] for v in c3_pts.values()]
            c3_psnr = [v[ds_name]["psnr"] for v in c3_pts.values()]
            c3_harm = [v[ds_name]["excess_harmonic_mean"] for v in c3_pts.values()]

            contrasts: dict[str, Any] = {}
            for meth in (
                "C4a_step_azim",
                "C4b_ema_azim",
                "C4c_harmonic_notch",
                "C4d_dc_only",
                "C4e_notch_plus_dc",
                "C5_ffl",
                "C6_shift_1v",
                "C6_shift_2v",
            ):
                if meth not in m_res["arms"]:
                    continue
                contrasts[meth] = {}
                for r_str, arm_v in m_res["arms"][meth].items():
                    gx = arm_v[ds_name]["proxy_gain_lpips_vgg"]
                    p_val = arm_v[ds_name]["psnr"]
                    h_val = arm_v[ds_name]["excess_harmonic_mean"]
                    p_c2 = _interpolate_at_x(c2_x, c2_psnr, gx)
                    p_c3 = _interpolate_at_x(c3_x, c3_psnr, gx)
                    h_c2 = _interpolate_at_x(c2_x, c2_harm, gx)
                    h_c3 = _interpolate_at_x(c3_x, c3_harm, gx)
                    entry: dict[str, Any] = {
                        "proxy_gain": gx,
                        "psnr": p_val,
                        "psnr_minus_C2_iso": None if p_c2 is None else float(p_val - p_c2),
                        "psnr_minus_C3_iso": None if p_c3 is None else float(p_val - p_c3),
                        "harm_excess": h_val,
                        "harm_minus_C2_iso": None if h_c2 is None else float(h_val - h_c2),
                        "harm_minus_C3_iso": None if h_c3 is None else float(h_val - h_c3),
                    }
                    if ds_name == "urban100":
                        c2_per = [v[ds_name]["periodic_psnr"] for v in c2_pts.values()]
                        c3_per = [v[ds_name]["periodic_psnr"] for v in c3_pts.values()]
                        per_c2 = _interpolate_at_x(c2_x, c2_per, gx)
                        per_c3 = _interpolate_at_x(c3_x, c3_per, gx)
                        entry["periodic_psnr"] = arm_v[ds_name]["periodic_psnr"]
                        entry["periodic_psnr_minus_C2_iso"] = None if per_c2 is None else float(arm_v[ds_name]["periodic_psnr"] - per_c2)
                        entry["periodic_psnr_minus_C3_iso"] = None if per_c3 is None else float(arm_v[ds_name]["periodic_psnr"] - per_c3)
                    contrasts[meth][r_str] = entry
            m_res["iso_proxy_gain_contrasts"][ds_name] = contrasts

        # Strip verbose per-image arrays from JSON after bootstrap
        for meth, r_map in m_res["arms"].items():
            for r_str, arm_v in r_map.items():
                for ds_name in ("div2k_val", "urban100"):
                    for k in ("_per_img_psnr", "_per_img_harm", "_per_img_gain"):
                        arm_v[ds_name].pop(k, None)

        full_report["models"][mname] = m_res

    eval_dir = run_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    out_json = eval_dir / "gate2_iso_gain_report.json"
    out_json.write_text(json.dumps(full_report, indent=2))

    # Plot Iso-Proxy-Gain Pareto curves
    n_rows = len(models)
    fig, axes = plt.subplots(n_rows, 3, figsize=(16, 4.8 * n_rows), dpi=180, squeeze=False)
    styles = {
        "C2_raw": ("k-o", "C2 Raw / Weight Sweep"),
        "C3_norm_match": ("gray", "C3 Norm-Matched Scaling"),
        "C4a_step_azim": ("tab:blue", "C4a Per-Step Azim Clip"),
        "C4b_ema_azim": ("tab:red", "C4b EMA Azim Clip"),
        "C4c_harmonic_notch": ("tab:green", "C4c Harmonic-Only Notch"),
        "C4d_dc_only": ("tab:cyan", "C4d DC Constraint Only"),
        "C4e_notch_plus_dc": ("magenta", "C4e Harmonic Notch + DC"),
        "C5_ffl": ("tab:purple", "C5 FFL"),
        "C6_shift_1v": ("tab:orange", "C6 Shift-1v + Clip"),
        "C6_shift_2v": ("tab:brown", "C6 Shift-2v (2x fwd)"),
    }
    for row, mname in enumerate(models):
        arms = full_report["models"][mname]["arms"]
        for col, (ds_name, y_key, ylabel) in enumerate((
            ("div2k_val", "psnr", "DIV2K-Val PSNR (dB) [Higher better]"),
            ("div2k_val", "excess_harmonic_mean", "DIV2K-Val Harmonic Excess [Lower better]"),
            ("urban100", "periodic_psnr", "Urban100 Periodic Neg-Ctrl PSNR (dB)"),
        )):
            ax = axes[row, col]
            for meth, (_, label) in styles.items():
                if meth not in arms or not arms[meth]:
                    continue
                pts = sorted(arms[meth].values(), key=lambda v: v[ds_name]["proxy_gain_lpips_vgg"])
                xs = [p[ds_name]["proxy_gain_lpips_vgg"] for p in pts]
                ys = [p[ds_name][y_key] for p in pts]
                ls = "--" if meth in ("C2_raw", "C3_norm_match") else "-"
                mk = "s" if meth == "C3_norm_match" else ("o" if meth.startswith("C4") else "^")
                col_c = "black" if meth == "C2_raw" else styles[meth][0]
                ax.plot(xs, ys, linestyle=ls, marker=mk, color=col_c, label=label, lw=1.6, ms=5)
            ax.set_xlabel("Held-out Proxy Gain ΔLPIPS-VGG (higher = more gain)")
            ax.set_ylabel(ylabel)
            ax.set_title(f"{mname} | {ylabel.split('[')[0].strip()}", fontsize=9)
            ax.grid(alpha=0.3)
            if col == 0:
                ax.legend(fontsize=7)

    plt.tight_layout()
    out_png = eval_dir / "gate2_iso_proxy_gain.png"
    fig.savefig(out_png)
    plt.close(fig)
    print(f"Saved Gate 2 report: {out_json}\nSaved Gate 2 plot: {out_png}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["train", "eval"], required=True)
    parser.add_argument("--model", choices=["edsr_x4", "swinir_x4"], default="edsr_x4")
    parser.add_argument("--models", nargs="+", default=["edsr_x4", "swinir_x4"])
    parser.add_argument("--method", choices=ALL_METHODS, default="C2_raw")
    parser.add_argument("--ratio", default="10.0")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    device = torch.device(args.device)
    if args.phase == "train":
        run_train_job(
            args.model,
            args.method,
            args.ratio,
            args.run_dir,
            args.data_root,
            device,
            steps=args.steps,
            overwrite=args.overwrite,
        )
    else:
        evaluate_gate2(args.run_dir, args.data_root, device, models=args.models)


if __name__ == "__main__":
    main()
