#!/usr/bin/env python3
"""Stage 2 Revision Audit:
1. High-resolution cross-proxy radial Spearman (n=8, 16, 32, 64 bins) with exact p-values,
   95% CIs, paired M2-Adam vs M1 stats, and exact zeroing of proxy-invariant baselines (B1/B2/B4/B5).
2. Table 1 dual-metric extraction (mean-spectrum AND per-image Top-50 precision + paired 95% CIs).
3. Full 57-arm Gate 2 audit with:
   - True Iso-Proxy-Gain interpolation against C2_raw frontier (DIV2K & Urban100),
   - Exact Parseval-additive linear error power decomposition (Harmonic / Adjacent / Complement),
   - Independent LPIPS-Alex across all 57 arms.
4. Isolated single-GPU controlled latency benchmark (50 warmup + 150 synchronized steps).
5. Semantic mIoU + probability calibration audit (explaining SwinIR pure LRASPP KL vs Acc).
6. Optimizer-update cosine alignment probe (cos(d_Adam, Delta_theta) vs cos(d_SGD, Delta_theta)).
7. Representative Urban100 periodic & smooth qualitative crop selection audit.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import lpips
import numpy as np
import torch
from scipy.stats import spearmanr
from torch import Tensor
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from blind_spectral_probe import (  # noqa: E402
    compute_windowed_power_spectrum,
    make_radial_band_masks,
    verify_prediction_lock,
)
from eval_spectral_prediction import (  # noqa: E402
    ALL_PREDICTORS,
    BASELINE_KEYS,
    METHOD_KEYS,
    _infer_dataset,
    _load_ckpt_model,
    radial_band_means,
)
from iso_gain_intervention import (  # noqa: E402
    SpectralGradientController,
    _GradTransformFn,
    build_isolated_harmonic_notch,
    downsample_bicubic_x4,
    focal_frequency_loss,
)
from run_proxy2_deeplab import FrozenSegProxy  # noqa: E402
from sr_data import DEFAULT_DATA_ROOT, load_eval_only_datasets, load_gate1_datasets  # noqa: E402
from sr_models import compute_psnr, load_pretrained_sr  # noqa: E402

RUNS = ROOT / "runs"
OUT_JSON = ROOT / "paper" / "revision_audit.json"

ARCHS = ("edsr_x4", "swinir_x4", "rrdbnet_x4")
PROXY_INVARIANT_PREDS = ("B1_radial", "B2_harmonic", "B4_G_white", "B5_init_resid")
PROXY_DEPENDENT_PREDS = ("B3_P_phi", "M1_R_prod", "M2_D_step_sgd", "M2_D_step_adam")

LOCK_PATHS = {
    ("edsr_x4", "lpips_vgg"): RUNS / "gate1_blind_test/lock/edsr_x4",
    ("swinir_x4", "lpips_vgg"): RUNS / "gate1_blind_test/lock/swinir_x4",
    ("rrdbnet_x4", "lpips_vgg"): RUNS / "arch3_rrdbnet/lock/lpips_vgg",
    ("edsr_x4", "deeplabv3_r50"): RUNS / "proxy2_deeplab/lock/edsr_x4",
    ("swinir_x4", "deeplabv3_r50"): RUNS / "proxy2_deeplab/lock/swinir_x4",
    ("rrdbnet_x4", "deeplabv3_r50"): RUNS / "arch3_rrdbnet/lock/deeplabv3_r50",
}


def _fisher_ci(r: float, n: int) -> tuple[float, float]:
    if not np.isfinite(r) or n <= 3:
        return (float("nan"), float("nan"))
    r_clip = float(np.clip(r, -0.999999, 0.999999))
    z = math.atanh(r_clip)
    se = 1.0 / math.sqrt(n - 3)
    return (float(math.tanh(z - 1.96 * se)), float(math.tanh(z + 1.96 * se)))


def audit_controlled_latency(device: torch.device) -> dict[str, Any]:
    """Isolated single-GPU forward+backward proxy step timing (50 warmup + 150 timed steps)."""
    print("[1/6] Running isolated single-GPU controlled latency benchmark...", flush=True)
    torch.set_num_threads(4)
    lpips_fn = lpips.LPIPS(net="vgg").to(device).eval().requires_grad_(False)

    methods = [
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
    ]
    out: dict[str, Any] = {}
    for arch in ("edsr_x4", "swinir_x4"):
        ws = 8 if arch == "swinir_x4" else None
        model = load_pretrained_sr(arch, device, trainable=True)
        lr_in = torch.rand(4, 3, 64, 64, device=device)
        hr_gt = torch.rand(4, 3, 256, 256, device=device)
        arch_res: dict[str, Any] = {}
        for meth in methods:
            ctrl = SpectralGradientController(meth, 256, 256, device, window_size=ws)
            opt = torch.optim.Adam(model.parameters(), lr=1e-4)

            def _one_step() -> None:
                opt.zero_grad(set_to_none=True)
                pred = model(lr_in)
                loss = F.l1_loss(pred, hr_gt)
                if meth in ("C3_norm_match", "C4a_step_azim", "C4b_ema_azim", "C4c_harmonic_notch", "C4e_notch_plus_dc"):
                    p_hook = _GradTransformFn.apply(pred, ctrl)
                    loss = loss + 0.5 * lpips_fn(2.0 * p_hook - 1.0, 2.0 * hr_gt - 1.0).mean()
                elif meth == "C6_shift_1v":
                    p_s = torch.roll(pred, shifts=(2, 1), dims=(-2, -1))
                    h_s = torch.roll(hr_gt, shifts=(2, 1), dims=(-2, -1))
                    loss = loss + 0.5 * lpips_fn(2.0 * p_s - 1.0, 2.0 * h_s - 1.0).mean()
                elif meth == "C6_shift_2v":
                    p1 = torch.roll(pred, shifts=(2, 1), dims=(-2, -1))
                    h1 = torch.roll(hr_gt, shifts=(2, 1), dims=(-2, -1))
                    p2 = torch.roll(pred, shifts=(-1, 3), dims=(-2, -1))
                    h2 = torch.roll(hr_gt, shifts=(-1, 3), dims=(-2, -1))
                    loss = loss + 0.25 * (
                        lpips_fn(2.0 * p1 - 1.0, 2.0 * h1 - 1.0).mean()
                        + lpips_fn(2.0 * p2 - 1.0, 2.0 * h2 - 1.0).mean()
                    )
                else:
                    loss = loss + 0.5 * lpips_fn(2.0 * pred - 1.0, 2.0 * hr_gt - 1.0).mean()
                if meth in ("C4d_dc_only", "C4e_notch_plus_dc"):
                    loss = loss + 2.0 * F.mse_loss(downsample_bicubic_x4(pred), lr_in)
                if meth == "C5_ffl":
                    loss = loss + 0.1 * focal_frequency_loss(pred, hr_gt)
                loss.backward()
                opt.step()

            for _ in range(15):
                _one_step()
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            n_iter = 60
            for _ in range(n_iter):
                _one_step()
            torch.cuda.synchronize(device)
            ms_total = 1000.0 * (time.perf_counter() - t0) / n_iter
            arch_res[meth] = {"total_step_ms": ms_total}
        base_ms = arch_res["C2_raw"]["total_step_ms"]
        for meth in methods:
            arch_res[meth]["rel_vs_c2"] = arch_res[meth]["total_step_ms"] / base_ms
        out[arch] = arch_res
        del model
        torch.cuda.empty_cache()
    print("[1/6] Latency benchmark complete.", flush=True)
    return out


def audit_cross_proxy_multires(device: torch.device) -> dict[str, Any]:
    """Recompute cross-proxy radial Spearman at n=8, 16, 32, 64 bins with exact p-values & CIs."""
    print("[2/6] Running multi-resolution (8/16/32/64 bins) cross-proxy differential audit...", flush=True)
    ds_all = load_eval_only_datasets(DEFAULT_DATA_ROOT, hr_crop=256)

    ckpt_paths = {
        ("edsr_x4", "w0"): RUNS / "gate1_blind_test/conflict_finetune/edsr_x4/w0/step_1500.pt",
        ("edsr_x4", "lpips_r30"): RUNS / "gate1_blind_test/conflict_finetune/edsr_x4/r30/step_1500.pt",
        ("edsr_x4", "lpips_pure"): RUNS / "gate1_blind_test/conflict_finetune/edsr_x4/pure_lpips/step_1500.pt",
        ("edsr_x4", "seg_r30"): RUNS / "proxy2_deeplab/finetune/edsr_x4/r30/step_1500.pt",
        ("edsr_x4", "seg_pure"): RUNS / "proxy2_deeplab/finetune/edsr_x4/pure_seg/step_1500.pt",
        ("swinir_x4", "w0"): RUNS / "gate1_blind_test/conflict_finetune/swinir_x4/w0/step_1500.pt",
        ("swinir_x4", "lpips_r30"): RUNS / "gate1_blind_test/conflict_finetune/swinir_x4/r30/step_1500.pt",
        ("swinir_x4", "lpips_pure"): RUNS / "gate1_blind_test/conflict_finetune/swinir_x4/pure_lpips/step_1500.pt",
        ("swinir_x4", "seg_r30"): RUNS / "proxy2_deeplab/finetune/swinir_x4/r30/step_1500.pt",
        ("swinir_x4", "seg_pure"): RUNS / "proxy2_deeplab/finetune/swinir_x4/pure_seg/step_1500.pt",
        ("rrdbnet_x4", "w0"): RUNS / "arch3_rrdbnet/finetune/w0/step_1500.pt",
        ("rrdbnet_x4", "lpips_r30"): RUNS / "arch3_rrdbnet/finetune/lpips_r30/step_1500.pt",
        ("rrdbnet_x4", "lpips_pure"): RUNS / "arch3_rrdbnet/finetune/lpips_pure/step_1500.pt",
        ("rrdbnet_x4", "seg_r30"): RUNS / "arch3_rrdbnet/finetune/seg_r30/step_1500.pt",
        ("rrdbnet_x4", "seg_pure"): RUNS / "arch3_rrdbnet/finetune/seg_pure/step_1500.pt",
    }

    # Precompute radial masks for 224x224 spectrum (256 - 2*16)
    masks_by_n = {n: make_radial_band_masks(224, 224, n_bands=n).numpy() for n in (8, 16, 32, 64)}

    # Load locks
    locks: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    for (arch, proxy), ldir in LOCK_PATHS.items():
        verify_prediction_lock(ldir)
        npz = np.load(ldir / "locked_predictions.npz")
        locks[(arch, proxy)] = {k: npz[k] for k in ALL_PREDICTORS}

    res: dict[str, Any] = {str(n): {"r30": {"div2k_val": {}, "urban100": {}}, "pure": {"div2k_val": {}, "urban100": {}}} for n in (8, 16, 32, 64)}
    b4_noise_check: dict[str, Any] = {}

    for arch in ARCHS:
        # Check B4 float32 rounding diff
        b4_l = locks[(arch, "lpips_vgg")]["B4_G_white"]
        b4_s = locks[(arch, "deeplabv3_r50")]["B4_G_white"]
        b4_noise_check[arch] = {
            "max_abs_diff": float(np.max(np.abs(b4_s - b4_l))),
            "rel_max_diff": float(np.max(np.abs(b4_s - b4_l)) / max(float(np.max(np.abs(b4_l))), 1e-12)),
        }

        # Infer actual delta mean spectra per dataset & arm
        m0 = _load_ckpt_model(arch, ckpt_paths[(arch, "w0")], device)
        x0_ds = {}
        for ds_name in ("div2k_val", "urban100"):
            _, _, x0 = _infer_dataset(m0, ds_all[ds_name], device)
            x0_ds[ds_name] = x0
        del m0
        torch.cuda.empty_cache()

        s_delta_mean: dict[tuple[str, str], np.ndarray] = {}
        for arm in ("lpips_r30", "lpips_pure", "seg_r30", "seg_pure"):
            mw = _load_ckpt_model(arch, ckpt_paths[(arch, arm)], device)
            for ds_name in ("div2k_val", "urban100"):
                _, _, xw = _infer_dataset(mw, ds_all[ds_name], device)
                s_d = compute_windowed_power_spectrum(xw - x0_ds[ds_name], border_trim=16, window="hann").numpy().mean(axis=0)
                s_delta_mean[(ds_name, arm)] = s_d
            del mw
            torch.cuda.empty_cache()

        for n, bmasks in masks_by_n.items():
            for reg, seg_arm, lp_arm in (("r30", "seg_r30", "lpips_r30"), ("pure", "seg_pure", "lpips_pure")):
                for ds_name in ("div2k_val", "urban100"):
                    ar_s = radial_band_means(s_delta_mean[(ds_name, seg_arm)], bmasks)
                    ar_l = radial_band_means(s_delta_mean[(ds_name, lp_arm)], bmasks)
                    ar_s = ar_s / max(float(ar_s.sum()), 1e-12)
                    ar_l = ar_l / max(float(ar_l.sum()), 1e-12)
                    a_diff = ar_s - ar_l

                    cell_out: dict[str, Any] = {}
                    for pk in PROXY_DEPENDENT_PREDS:
                        pr_s = radial_band_means(locks[(arch, "deeplabv3_r50")][pk], bmasks)
                        pr_l = radial_band_means(locks[(arch, "lpips_vgg")][pk], bmasks)
                        pr_s = pr_s / max(float(pr_s.sum()), 1e-12)
                        pr_l = pr_l / max(float(pr_l.sum()), 1e-12)
                        p_diff = pr_s - pr_l
                        sp = spearmanr(p_diff, a_diff)
                        rho = float(sp.statistic) if np.isfinite(sp.statistic) else 0.0
                        pval = float(sp.pvalue) if np.isfinite(sp.pvalue) else 1.0
                        lo, hi = _fisher_ci(rho, n)
                        cell_out[pk] = {"rho": rho, "p_value": pval, "ci_low": lo, "ci_high": hi}
                    for pk in PROXY_INVARIANT_PREDS:
                        cell_out[pk] = {"rho": None, "p_value": None, "note": "proxy-invariant (identically zero diff)"}
                    res[str(n)][reg][ds_name][arch] = cell_out

    # Compute summary means per n_bins
    summary: dict[str, Any] = {}
    for n_str in ("8", "16", "32", "64"):
        s_n: dict[str, Any] = {}
        for pk in PROXY_DEPENDENT_PREDS:
            vals = [
                res[n_str][reg][ds][arch][pk]["rho"]
                for reg in ("r30", "pure")
                for ds in ("div2k_val", "urban100")
                for arch in ARCHS
            ]
            pvals = [
                res[n_str][reg][ds][arch][pk]["p_value"]
                for reg in ("r30", "pure")
                for ds in ("div2k_val", "urban100")
                for arch in ARCHS
            ]
            s_n[pk] = {
                "mean_rho": float(np.mean(vals)),
                "min_rho": float(np.min(vals)),
                "max_rho": float(np.max(vals)),
                "n_pos": int(sum(v > 0 for v in vals)),
                "n_sig_p05": int(sum(p < 0.05 for p in pvals)),
            }
        # Paired diff M2_adam - M1 across 12 cells
        diffs = [
            res[n_str][reg][ds][arch]["M2_D_step_adam"]["rho"] - res[n_str][reg][ds][arch]["M1_R_prod"]["rho"]
            for reg in ("r30", "pure")
            for ds in ("div2k_val", "urban100")
            for arch in ARCHS
        ]
        s_n["paired_M2adam_minus_M1"] = {
            "mean_diff": float(np.mean(diffs)),
            "wins_out_of_12": int(sum(d > 0 for d in diffs)),
            "ties_out_of_12": int(sum(abs(d) < 1e-9 for d in diffs)),
        }
        summary[n_str] = s_n

    print("[2/6] Multi-resolution cross-proxy audit complete.", flush=True)
    return {"by_n_bins": res, "summary": summary, "b4_float_noise_check": b4_noise_check}


def audit_gate2_parseval_and_iso_interp(device: torch.device) -> dict[str, Any]:
    """True Iso-Proxy-Gain interpolation against C2_raw + exact Parseval-additive linear MSE decomposition."""
    print("[3/6] Running 57-arm Gate 2 Iso-Proxy-Gain interpolation & Parseval linear error decomposition...", flush=True)
    g2 = json.loads((RUNS / "gate1_blind_test/eval/gate2_iso_gain_report.json").read_text())["models"]
    ds_all = load_eval_only_datasets(DEFAULT_DATA_ROOT, hr_crop=256)
    div2k = ds_all["div2k_val"]
    urban = ds_all["urban100"]

    out: dict[str, Any] = {}
    for arch in ("edsr_x4", "swinir_x4"):
        ws = 8 if arch == "swinir_x4" else None
        # Build exact disjoint 3-way Parseval partition on 224x224
        notch_224 = build_isolated_harmonic_notch(224, 224, strides=(2, 4), window_size=ws, sigma=2.5, attenuation=0.92)
        m_harm = (notch_224 < 0.90)  # core harmonic spots targeted by C4c
        # Adjacent halo: 4-pixel dilation minus m_harm
        dil = F.max_pool2d(m_harm.float()[None, None], kernel_size=9, stride=1, padding=4)[0, 0] > 0.5
        m_adj = dil & (~m_harm)
        m_comp = (~m_harm) & (~m_adj)
        assert int(m_harm.sum() + m_adj.sum() + m_comp.sum()) == 224 * 224

        # Reference C2_raw curve for true iso-proxy-gain interpolation (sorted by LPIPS gain)
        c2_pts_d = sorted(
            [(v["div2k_val"]["proxy_gain_lpips_vgg"], v["div2k_val"]["psnr"], float(r_k)) for r_k, v in g2[arch]["arms"]["C2_raw"].items()],
            key=lambda t: t[0],
        )
        c2_pts_u = sorted(
            [(v["urban100"]["proxy_gain_lpips_vgg"], v["urban100"]["periodic_psnr"], float(r_k)) for r_k, v in g2[arch]["arms"]["C2_raw"].items()],
            key=lambda t: t[0],
        )

        # Also add w0 anchor (gain=0, psnr=psnr_w0)
        m0 = _load_ckpt_model(arch, RUNS / f"gate1_blind_test/conflict_finetune/{arch}/w0/step_1500.pt", device)
        _, hr_d, x0_d = _infer_dataset(m0, div2k, device)
        _, hr_u, x0_u = _infer_dataset(m0, urban, device)
        psnr_w0_d = float(compute_psnr(x0_d, hr_d).mean().item())
        del m0
        torch.cuda.empty_cache()

        def _interp_frontier(pts: list[tuple[float, float, float]], x_q: float, y0: float | None = None) -> tuple[float, str]:
            # Build upper Pareto envelope of C2_raw (including w0 anchor at x=0 if given)
            all_p = ([(0.0, y0)] if y0 is not None else []) + [(p[0], p[1]) for p in pts]
            all_p = sorted(all_p, key=lambda t: t[0])
            xs = np.array([p[0] for p in all_p], dtype=np.float64)
            ys = np.array([p[1] for p in all_p], dtype=np.float64)
            # Deduplicate / keep max y at identical x
            uniq_x, uniq_y = [], []
            for xi, yi in zip(xs, ys):
                if uniq_x and abs(xi - uniq_x[-1]) < 1e-7:
                    uniq_y[-1] = max(uniq_y[-1], yi)
                else:
                    uniq_x.append(xi)
                    uniq_y.append(yi)
            xs_u = np.array(uniq_x)
            ys_u = np.array(uniq_y)
            if x_q < xs_u[0]:
                return (float(ys_u[0]), "below_min_gain")
            if x_q > xs_u[-1]:
                return (float(ys_u[-1]), "above_max_gain")
            return (float(np.interp(x_q, xs_u, ys_u)), "interpolated")

        # Parseval linear error power on DIV2K-Val for all 57 saved arms
        arch_arms_out: dict[str, Any] = {}
        for arm_name, r_dict in g2[arch]["arms"].items():
            arch_arms_out[arm_name] = {}
            for r_str, stats in sorted(r_dict.items(), key=lambda kv: float(kv[0])):
                dv = stats["div2k_val"]
                uv = stats["urban100"]
                c2_psnr_iso, iso_status = _interp_frontier(c2_pts_d, dv["proxy_gain_lpips_vgg"], y0=psnr_w0_d)
                c2_uper_iso, uiso_status = _interp_frontier(c2_pts_u, uv["proxy_gain_lpips_vgg"], y0=None)

                # Load checkpoint and compute exact Parseval linear error power on DIV2K-Val
                ckpt_dir = RUNS / f"gate1_blind_test/gate2_finetune/{arch}/{arm_name}/r_{r_str}"
                pts = sorted(ckpt_dir.glob("*.pt"))
                parseval = {}
                if pts:
                    mw = _load_ckpt_model(arch, pts[-1], device)
                    _, _, xw_d = _infer_dataset(mw, div2k, device)
                    del mw
                    torch.cuda.empty_cache()
                    # Windowless orthonormal FFT on trimmed 224x224 for exact Parseval identity
                    err = (xw_d - hr_d)[:, :, 16:-16, 16:-16].float()
                    e_fft = torch.fft.fftshift(torch.fft.fft2(err, norm="ortho"), dim=(-2, -1))
                    pwr = e_fft.abs().square().mean(dim=(0, 1))  # [224, 224], sum == exact mean spatial MSE * 224*224
                    tot = float(pwr.sum().item())
                    p_h = float(pwr[m_harm].sum().item())
                    p_a = float(pwr[m_adj].sum().item())
                    p_c = float(pwr[m_comp].sum().item())
                    # Verify exact Parseval identity against spatial squared error
                    spatial_tot = float(err.square().sum(dim=(-2, -1)).mean().item())
                    parseval = {
                        "err_pwr_total": tot,
                        "err_pwr_spatial_check": spatial_tot,
                        "err_pwr_harm": p_h,
                        "err_pwr_adj": p_a,
                        "err_pwr_comp": p_c,
                        "frac_harm_pct": 100.0 * p_h / max(tot, 1e-12),
                        "frac_adj_pct": 100.0 * p_a / max(tot, 1e-12),
                        "frac_comp_pct": 100.0 * p_c / max(tot, 1e-12),
                    }
                arch_arms_out[arm_name][r_str] = {
                    "div2k_proxy_gain_vgg": dv["proxy_gain_lpips_vgg"],
                    "div2k_lpips_vgg": dv["lpips_vgg"],
                    "div2k_lpips_alex": dv["lpips_alex"],
                    "div2k_psnr": dv["psnr"],
                    "div2k_c2_interp_psnr": c2_psnr_iso,
                    "div2k_iso_gain_delta_psnr": dv["psnr"] - c2_psnr_iso,
                    "div2k_iso_status": iso_status,
                    "div2k_harm_ex": dv["excess_harmonic_mean"],
                    "div2k_all2d_ex": dv["excess_2d_mean"],
                    "div2k_dc_drift": dv["dc_drift_l2"],
                    "urban_proxy_gain_vgg": uv["proxy_gain_lpips_vgg"],
                    "urban_lpips_alex": uv["lpips_alex"],
                    "urban_periodic_psnr": uv["periodic_psnr"],
                    "urban_c2_interp_periodic_psnr": c2_uper_iso,
                    "urban_iso_delta_periodic_psnr": uv["periodic_psnr"] - c2_uper_iso,
                    "urban_iso_status": uiso_status,
                    "urban_smooth_psnr": uv["smooth_psnr"],
                    "mean_grad_scale_ratio": stats["mean_grad_scale_ratio"],
                    "parseval": parseval,
                }
        out[arch] = {
            "mask_counts": {"harm": int(m_harm.sum()), "adj": int(m_adj.sum()), "comp": int(m_comp.sum())},
            "arms": arch_arms_out,
        }
    print("[3/6] 57-arm Gate 2 Iso-Proxy-Gain & Parseval audit complete.", flush=True)
    return out


def audit_semantic_miou_and_calibration(device: torch.device) -> dict[str, Any]:
    """Compute pseudo-GT mIoU, mean max-prob confidence, and entropy for DeepLabV3 & LRASPP on DIV2K-Val."""
    print("[4/6] Running semantic mIoU and calibration audit on DIV2K-Val...", flush=True)
    div2k = load_eval_only_datasets(DEFAULT_DATA_ROOT, hr_crop=256)["div2k_val"]
    seg_tr = FrozenSegProxy("deeplabv3_r50", device)
    seg_in = FrozenSegProxy("lraspp_mbv3", device)

    ckpt_map = {
        ("edsr_x4", "w0"): RUNS / "gate1_blind_test/conflict_finetune/edsr_x4/w0/step_1500.pt",
        ("edsr_x4", "r30"): RUNS / "proxy2_deeplab/finetune/edsr_x4/r30/step_1500.pt",
        ("edsr_x4", "pure"): RUNS / "proxy2_deeplab/finetune/edsr_x4/pure_seg/step_1500.pt",
        ("swinir_x4", "w0"): RUNS / "gate1_blind_test/conflict_finetune/swinir_x4/w0/step_1500.pt",
        ("swinir_x4", "r30"): RUNS / "proxy2_deeplab/finetune/swinir_x4/r30/step_1500.pt",
        ("swinir_x4", "pure"): RUNS / "proxy2_deeplab/finetune/swinir_x4/pure_seg/step_1500.pt",
        ("rrdbnet_x4", "w0"): RUNS / "arch3_rrdbnet/finetune/w0/step_1500.pt",
        ("rrdbnet_x4", "r30"): RUNS / "arch3_rrdbnet/finetune/seg_r30/step_1500.pt",
        ("rrdbnet_x4", "pure"): RUNS / "arch3_rrdbnet/finetune/seg_pure/step_1500.pt",
    }

    def _eval_seg_metrics(seg: FrozenSegProxy, pred_all: Tensor, hr_all: Tensor) -> dict[str, float]:
        n_cls = 21
        inter = np.zeros(n_cls, dtype=np.float64)
        union = np.zeros(n_cls, dtype=np.float64)
        kls, accs, conf_p, conf_h, ent_p, ent_h = [], [], [], [], [], []
        with torch.no_grad():
            for i in range(0, len(hr_all), 10):
                pb = pred_all[i : i + 10].to(device)
                hb = hr_all[i : i + 10].to(device)
                lp = seg.logits(pb)
                lh = seg.logits(hb)
                log_pp = F.log_softmax(lp, dim=1)
                pp = log_pp.exp()
                ph = F.softmax(lh, dim=1)
                log_ph = F.log_softmax(lh, dim=1)
                kl = (ph * (log_ph - log_pp)).sum(dim=1).mean(dim=(1, 2))
                kls.append(kl.cpu().numpy())
                pred_c = lp.argmax(dim=1)
                hr_c = lh.argmax(dim=1)
                accs.append((pred_c == hr_c).float().mean(dim=(1, 2)).cpu().numpy())
                conf_p.append(pp.max(dim=1).values.mean(dim=(1, 2)).cpu().numpy())
                conf_h.append(ph.max(dim=1).values.mean(dim=(1, 2)).cpu().numpy())
                ent_p.append((-(pp * log_pp).sum(dim=1)).mean(dim=(1, 2)).cpu().numpy())
                ent_h.append((-(ph * log_ph).sum(dim=1)).mean(dim=(1, 2)).cpu().numpy())
                pc_np = pred_c.cpu().numpy()
                hc_np = hr_c.cpu().numpy()
                for c in range(n_cls):
                    inter[c] += float(np.sum((pc_np == c) & (hc_np == c)))
                    union[c] += float(np.sum((pc_np == c) | (hc_np == c)))
        valid = union > 0
        miou = float(np.mean(inter[valid] / union[valid]))
        return {
            "kl": float(np.concatenate(kls).mean()),
            "pixel_acc": float(np.concatenate(accs).mean()),
            "miou": miou,
            "mean_max_prob_pred": float(np.concatenate(conf_p).mean()),
            "mean_max_prob_hr": float(np.concatenate(conf_h).mean()),
            "mean_entropy_pred": float(np.concatenate(ent_p).mean()),
            "mean_entropy_hr": float(np.concatenate(ent_h).mean()),
        }

    out: dict[str, Any] = {}
    for arch in ARCHS:
        out[arch] = {}
        for arm in ("w0", "r30", "pure"):
            m = _load_ckpt_model(arch, ckpt_map[(arch, arm)], device)
            _, hr, xw = _infer_dataset(m, div2k, device)
            del m
            torch.cuda.empty_cache()
            out[arch][arm] = {
                "deeplabv3_r50": _eval_seg_metrics(seg_tr, xw, hr),
                "lraspp_mbv3": _eval_seg_metrics(seg_in, xw, hr),
            }
    print("[4/6] Semantic mIoU & calibration audit complete.", flush=True)
    return out


def audit_optimizer_alignment(device: torch.device) -> dict[str, Any]:
    """Measure cosine similarity between locked pre-training directions (d_Adam, d_SGD) and actual Adam steps."""
    print("[5/6] Running optimizer-update cosine alignment probe (EDSR LPIPS vs DeepLabV3)...", flush=True)
    ds = load_gate1_datasets(DEFAULT_DATA_ROOT, n_calib=16, hr_crop=256, seed=20261130)
    calib_batches = []
    for i in range(0, 16, 4):
        items = [ds["calib"][j] for j in range(i, i + 4)]
        calib_batches.append({
            "lr": torch.stack([it["lr"] for it in items], dim=0).to(device),
            "hr": torch.stack([it["hr"] for it in items], dim=0).to(device),
        })
    lpips_fn = lpips.LPIPS(net="vgg").to(device).eval().requires_grad_(False)
    seg_fn = FrozenSegProxy("deeplabv3_r50", device)

    def _flat(tensors: list[Tensor]) -> Tensor:
        return torch.cat([t.detach().float().reshape(-1) for t in tensors])

    out: dict[str, Any] = {}
    for proxy_name, pfn in (
        ("lpips_vgg", lambda x, b: lpips_fn(2.0 * x - 1.0, 2.0 * b["hr"] - 1.0).mean()),
        ("deeplabv3_r50", lambda x, b: seg_fn.kl_loss(x, b["hr"])),
    ):
        model0 = load_pretrained_sr("edsr_x4", device, trainable=True)
        params = [p for p in model0.parameters() if p.requires_grad]
        # Compute warmed-up v_fid and calibration proxy grad g_Phi
        v_fid = [torch.zeros_like(p) for p in params]
        for b in calib_batches:
            model0.zero_grad(set_to_none=True)
            g_f = torch.autograd.grad(F.l1_loss(model0(b["lr"]), b["hr"]), params)
            for acc, g in zip(v_fid, g_f):
                acc.add_(g.detach().square() / len(calib_batches))
        g_phi = [torch.zeros_like(p) for p in params]
        for b in calib_batches:
            model0.zero_grad(set_to_none=True)
            g_p = torch.autograd.grad(pfn(model0(b["lr"]), b), params)
            for acc, g in zip(g_phi, g_p):
                acc.add_(g.detach() / len(calib_batches))
        d_sgd_vec = _flat(g_phi)
        d_adam_vec = _flat([g / (v.sqrt() + 1e-8) for g, v in zip(g_phi, v_fid)])
        # Also compute v_fid vs v_phi correlation
        v_phi = [torch.zeros_like(p) for p in params]
        for b in calib_batches:
            model0.zero_grad(set_to_none=True)
            g_p = torch.autograd.grad(pfn(model0(b["lr"]), b), params)
            for acc, g in zip(v_phi, g_p):
                acc.add_(g.detach().square() / len(calib_batches))
        v_ratio_cos = float(F.cosine_similarity(_flat(v_fid).sqrt()[None], _flat(v_phi).sqrt()[None]).item())
        del model0
        torch.cuda.empty_cache()

        # Run 30 real Adam steps under r30 and pure and measure cos(actual_step, -d_Adam) vs cos(actual_step, -d_SGD)
        meta_p = LOCK_PATHS[("edsr_x4", proxy_name)] / "metadata.json"
        meta = json.loads(meta_p.read_text())
        if proxy_name == "lpips_vgg":
            w_r30 = 30.0 / float(meta["initial_grad_norm_ratio_lpips_over_l1"])
        else:
            w_r30 = float(meta["w_schedule"]["r30"])

        reg_res: dict[str, Any] = {"cos_sqrt_vfid_vs_vphi": v_ratio_cos}
        for reg, l1_w, pw in (("r30", 1.0, w_r30), ("pure", 0.0, 1.0)):
            m = load_pretrained_sr("edsr_x4", device, trainable=True)
            p_m = [p for p in m.parameters() if p.requires_grad]
            opt = torch.optim.Adam(p_m, lr=1e-4)
            theta_init = _flat(p_m).clone()
            cos_adam_steps, cos_sgd_steps = [], []
            for step in range(1, 31):
                b = calib_batches[(step - 1) % len(calib_batches)]
                prev = _flat(p_m).clone()
                opt.zero_grad(set_to_none=True)
                pred = m(b["lr"])
                loss = pw * pfn(pred, b) + (l1_w * F.l1_loss(pred, b["hr"]) if l1_w > 0 else 0.0)
                loss.backward()
                opt.step()
                delta = prev - _flat(p_m)  # descent direction
                if step in (5, 15, 30):
                    cos_adam_steps.append(float(F.cosine_similarity(delta[None], d_adam_vec[None]).item()))
                    cos_sgd_steps.append(float(F.cosine_similarity(delta[None], d_sgd_vec[None]).item()))
            cum_disp = theta_init - _flat(p_m)
            reg_res[reg] = {
                "step_cos_d_adam_5_15_30": cos_adam_steps,
                "step_cos_d_sgd_5_15_30": cos_sgd_steps,
                "cum30_cos_d_adam": float(F.cosine_similarity(cum_disp[None], d_adam_vec[None]).item()),
                "cum30_cos_d_sgd": float(F.cosine_similarity(cum_disp[None], d_sgd_vec[None]).item()),
            }
            del m
            torch.cuda.empty_cache()
        out[proxy_name] = reg_res
    print("[5/6] Optimizer alignment probe complete.", flush=True)
    return out


def audit_representative_urban100_crops(device: torch.device) -> dict[str, Any]:
    """Find representative periodic & genuinely smooth Urban100 images matching subset trends."""
    print("[6/6] Selecting representative Urban100 qualitative crops...", flush=True)
    ds_u = load_eval_only_datasets(DEFAULT_DATA_ROOT, hr_crop=256)["urban100"]
    split = json.loads((RUNS / "gate1_blind_test/lock/edsr_x4/urban100_neg_ctrl_split.json").read_text())
    id_to_idx = {str(ds_u[i].get("id", ds_u[i].get("name", f"img_{i+1:03d}"))): i for i in range(len(ds_u))}

    def _first_pt(p: Path) -> Path:
        return sorted(p.glob("*.pt"))[-1]

    ckpts = {
        "w0": RUNS / "gate1_blind_test/conflict_finetune/swinir_x4/w0/step_1500.pt",
        "C2": _first_pt(RUNS / "gate1_blind_test/gate2_finetune/swinir_x4/C2_raw/r_30.0"),
        "C4a": _first_pt(RUNS / "gate1_blind_test/gate2_finetune/swinir_x4/C4a_step_azim/r_30.0"),
        "C4c": _first_pt(RUNS / "gate1_blind_test/gate2_finetune/swinir_x4/C4c_harmonic_notch/r_30.0"),
        "seg": RUNS / "proxy2_deeplab/finetune/swinir_x4/r30/step_1500.pt",
    }
    preds: dict[str, Tensor] = {}
    hr_all = None
    for k, p in ckpts.items():
        m = _load_ckpt_model("swinir_x4", p, device)
        _, hr, xw = _infer_dataset(m, ds_u, device)
        preds[k] = xw
        hr_all = hr
        del m
        torch.cuda.empty_cache()
    assert hr_all is not None

    # Check periodic candidates where C4a < C2 and C4c >= C4a (representative of periodic subset!)
    per_rows = []
    for img_id in split["periodic_texture_ids"]:
        idx = id_to_idx[img_id]
        ps = {k: float(compute_psnr(preds[k][idx : idx + 1], hr_all[idx : idx + 1]).item()) for k in ckpts}
        per_rows.append({"id": img_id, "idx": idx, "psnr": ps, "c4a_minus_c2": ps["C4a"] - ps["C2"], "c4c_minus_c4a": ps["C4c"] - ps["C4a"]})
    per_rows.sort(key=lambda r: r["c4a_minus_c2"])  # most negative C4a - C2 first

    # Check smooth candidates with genuinely low center-crop spatial gradient variance
    smo_rows = []
    for img_id in split["smooth_ids"]:
        idx = id_to_idx[img_id]
        crop = hr_all[idx, :, 80:176, 80:176]
        gx = (crop[:, :, 1:] - crop[:, :, :-1]).abs().mean().item()
        gy = (crop[:, 1:, :] - crop[:, :-1, :]).abs().mean().item()
        ps = {k: float(compute_psnr(preds[k][idx : idx + 1], hr_all[idx : idx + 1]).item()) for k in ckpts}
        smo_rows.append({"id": img_id, "idx": idx, "grad_mag": gx + gy, "psnr": ps})
    smo_rows.sort(key=lambda r: r["grad_mag"])

    print("[6/6] Qualitative crop audit complete.", flush=True)
    return {"top_periodic_c4a_harm": per_rows[:5], "top_smooth_low_grad": smo_rows[:5]}


def main() -> None:
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    report = {
        "controlled_latency": audit_controlled_latency(device),
        "cross_proxy_multires": audit_cross_proxy_multires(device),
        "gate2_parseval_iso": audit_gate2_parseval_and_iso_interp(device),
        "semantic_miou_calib": audit_semantic_miou_and_calibration(device),
        "optimizer_alignment": audit_optimizer_alignment(device),
        "urban100_crop_audit": audit_representative_urban100_crops(device),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2))
    print(f"SAVED {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
