#!/usr/bin/env python3
"""Meta-Review P0 & P1 Recomputation Audit (zero large-scale retraining):
1. P0-1: Non-dominated upper Pareto envelope for C2_raw + strict extrapolation tagging (N/A).
2. P0-2 & P0-5: Unified Harm. Ex. mask verification + exact Parseval band absolute % shares
   + paired per-seed (3-seed) diff stats for Stage 3 arms vs C2_raw.
3. P0-3: Image-level paired cluster bootstrap (2,000 resamples of 100 images) for Table 2
   cross-proxy differential (rho_Adam and paired rho_Adam - rho_M1 95% CIs, zero pseudoreplication).
4. P1-3a: 1-step probe with v_Phi and v_total (v_fid + w^2 v_Phi) on EDSR + DeepLabV3.
5. P1-3b: Top-K sensitivity (K in {25, 50, 100}) + per-image paired 95% CI of M2-Adam vs M1 & M2-SGD.
6. P1-3c: Layer-wise gradient scale ratio on SwinIR vs EDSR (explaining negative M2-SGD on SwinIR).
"""

from __future__ import annotations

import json
import sys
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
    ExactRollbackContext,
    _central_diff_step_spectrum,
    compute_windowed_power_spectrum,
    deradialize_spectrum,
    make_radial_band_masks,
    verify_prediction_lock,
)
from eval_spectral_prediction import (  # noqa: E402
    ALL_PREDICTORS,
    _infer_dataset,
    _load_ckpt_model,
    cluster_bootstrap_diff,
    radial_band_means,
    topk_peak_metrics,
)
from run_proxy2_deeplab import FrozenSegProxy  # noqa: E402
from sr_data import DEFAULT_DATA_ROOT, load_eval_only_datasets, load_gate1_datasets  # noqa: E402
from sr_models import compute_psnr, load_pretrained_sr  # noqa: E402

RUNS = ROOT / "runs"
PAPER = ROOT / "paper"
ARCHS = ("edsr_x4", "swinir_x4", "rrdbnet_x4")

LOCK_PATHS = {
    ("edsr_x4", "lpips_vgg"): RUNS / "gate1_blind_test/lock/edsr_x4",
    ("swinir_x4", "lpips_vgg"): RUNS / "gate1_blind_test/lock/swinir_x4",
    ("rrdbnet_x4", "lpips_vgg"): RUNS / "arch3_rrdbnet/lock/lpips_vgg",
    ("edsr_x4", "deeplabv3_r50"): RUNS / "proxy2_deeplab/lock/edsr_x4",
    ("swinir_x4", "deeplabv3_r50"): RUNS / "proxy2_deeplab/lock/swinir_x4",
    ("rrdbnet_x4", "deeplabv3_r50"): RUNS / "arch3_rrdbnet/lock/deeplabv3_r50",
}

CKPT_MAP = {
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


def build_nondominated_upper_envelope(points: list[tuple[float, float, str]]) -> tuple[list[tuple[float, float, str]], list[tuple[float, float, str]]]:
    """Keep strictly non-dominated points (maximize x=proxy_gain AND maximize y=psnr).
    A point (x_i, y_i) is dominated if there exists j with x_j >= x_i and y_j >= y_i (strictly on at least one).
    Returns (kept_sorted_by_x, dropped_dominated).
    """
    kept, dropped = [], []
    for i, (xi, yi, lbl) in enumerate(points):
        dominated = False
        for j, (xj, yj, _) in enumerate(points):
            if i == j:
                continue
            if xj >= xi - 1e-12 and yj >= yi - 1e-12 and (xj > xi + 1e-12 or yj > yi + 1e-12):
                dominated = True
                break
        if dominated:
            dropped.append((xi, yi, lbl))
        else:
            kept.append((xi, yi, lbl))
    kept.sort(key=lambda t: t[0])
    return kept, dropped


def audit_p01_pareto_envelope(device: torch.device) -> dict[str, Any]:
    """P0-1: Non-dominated upper Pareto envelope interpolation + strict N/A extrapolation tagging."""
    print("[1/5] P0-1: Recomputing Gate 2 Iso-Proxy-Gain on strict non-dominated Pareto upper envelope...", flush=True)
    rev = json.loads((PAPER / "revision_audit.json").read_text())
    g2_old = rev["gate2_parseval_iso"]
    ds_all = load_eval_only_datasets(DEFAULT_DATA_ROOT, hr_crop=256)
    split = json.loads((RUNS / "gate1_blind_test/lock/edsr_x4/urban100_neg_ctrl_split.json").read_text())
    per_set = set(split["periodic_texture_ids"])
    u_ds = ds_all["urban100"]
    per_idx = [i for i in range(len(u_ds)) if str(u_ds[i].get("id", u_ds[i].get("name", f"img_{i+1:03d}"))) in per_set]

    out: dict[str, Any] = {}
    sign_flips: list[dict[str, Any]] = []

    for arch in ("edsr_x4", "swinir_x4"):
        m0 = _load_ckpt_model(arch, CKPT_MAP[(arch, "w0")], device)
        _, hr_d, x0_d = _infer_dataset(m0, ds_all["div2k_val"], device)
        _, hr_u, x0_u = _infer_dataset(m0, u_ds, device)
        psnr_w0_d = float(compute_psnr(x0_d, hr_d).mean().item())
        psnr_w0_u_per = float(compute_psnr(x0_u, hr_u).numpy()[per_idx].mean())
        del m0
        torch.cuda.empty_cache()

        arms = g2_old[arch]["arms"]
        c2_d_raw = [(0.0, psnr_w0_d, "w0")] + [
            (float(v["div2k_proxy_gain_vgg"]), float(v["div2k_psnr"]), f"r={r_k}")
            for r_k, v in sorted(arms["C2_raw"].items(), key=lambda kv: float(kv[0]))
        ]
        c2_u_raw = [(0.0, psnr_w0_u_per, "w0")] + [
            (float(v["urban_proxy_gain_vgg"]), float(v["urban_periodic_psnr"]), f"r={r_k}")
            for r_k, v in sorted(arms["C2_raw"].items(), key=lambda kv: float(kv[0]))
        ]
        env_d, drop_d = build_nondominated_upper_envelope(c2_d_raw)
        env_u, drop_u = build_nondominated_upper_envelope(c2_u_raw)

        xs_d = np.array([p[0] for p in env_d], dtype=np.float64)
        ys_d = np.array([p[1] for p in env_d], dtype=np.float64)
        xs_u = np.array([p[0] for p in env_u], dtype=np.float64)
        ys_u = np.array([p[1] for p in env_u], dtype=np.float64)

        def _interp_strict(xs: np.ndarray, ys: np.ndarray, xq: float) -> tuple[float | None, str]:
            # Allow tiny float tolerance at exact C2 endpoints
            if xq > xs[-1] + 1e-7:
                return (None, "extrap_above")
            if xq < xs[0] - 1e-7:
                return (None, "extrap_below")
            xq_c = float(np.clip(xq, xs[0], xs[-1]))
            return (float(np.interp(xq_c, xs, ys)), "interpolated")

        arch_arms: dict[str, Any] = {}
        for arm_name, r_dict in arms.items():
            arch_arms[arm_name] = {}
            for r_str, v in sorted(r_dict.items(), key=lambda kv: float(kv[0])):
                c2_d_val, st_d = _interp_strict(xs_d, ys_d, float(v["div2k_proxy_gain_vgg"]))
                c2_u_val, st_u = _interp_strict(xs_u, ys_u, float(v["urban_proxy_gain_vgg"]))
                new_dd = None if c2_d_val is None else float(v["div2k_psnr"]) - c2_d_val
                new_du = None if c2_u_val is None else float(v["urban_periodic_psnr"]) - c2_u_val

                old_dd = float(v["div2k_iso_gain_delta_psnr"])
                if new_dd is not None and arm_name != "C2_raw":
                    if (old_dd > 1e-6 and new_dd < -1e-6) or (old_dd < -1e-6 and new_dd > 1e-6) or abs(old_dd - new_dd) > 0.05:
                        sign_flips.append({
                            "arch": arch,
                            "arm": arm_name,
                            "r": r_str,
                            "old_div2k_iso_delta": old_dd,
                            "new_div2k_iso_delta": new_dd,
                        })
                elif new_dd is None:
                    sign_flips.append({
                        "arch": arch,
                        "arm": arm_name,
                        "r": r_str,
                        "old_div2k_iso_delta": old_dd,
                        "new_div2k_iso_delta": "N/A (extrap_above)",
                    })

                nv = dict(v)
                nv["div2k_c2_pareto_psnr"] = c2_d_val
                nv["div2k_pareto_iso_delta_psnr"] = new_dd
                nv["div2k_pareto_status"] = st_d
                nv["urban_c2_pareto_periodic_psnr"] = c2_u_val
                nv["urban_pareto_iso_delta_periodic_psnr"] = new_du
                nv["urban_pareto_status"] = st_u
                arch_arms[arm_name][r_str] = nv

        out[arch] = {
            "pareto_envelope_div2k": [{"gain": p[0], "psnr": p[1], "label": p[2]} for p in env_d],
            "dropped_dominated_div2k": [{"gain": p[0], "psnr": p[1], "label": p[2]} for p in drop_d],
            "pareto_envelope_urban_per": [{"gain": p[0], "psnr": p[1], "label": p[2]} for p in env_u],
            "dropped_dominated_urban_per": [{"gain": p[0], "psnr": p[1], "label": p[2]} for p in drop_u],
            "mask_counts": g2_old[arch]["mask_counts"],
            "arms": arch_arms,
        }
    print(f"[1/5] P0-1 complete. Sign flips / extrapolations flagged: {len(sign_flips)}", flush=True)
    return {"models": out, "sign_flips_and_extrap": sign_flips}


def audit_p05_stage3_paired_and_shares() -> dict[str, Any]:
    """P0-2 & P0-5: Paired per-seed differences (arm_seed_i - C2_seed_i) + absolute Parseval MSE % shares."""
    print("[2/5] P0-2/P0-5: Computing Stage 3 paired per-seed diffs & absolute Parseval MSE % shares...", flush=True)
    s3 = json.loads((PAPER / "stage3_seeds_renorm.json").read_text())
    out: dict[str, Any] = {}
    for arch in ("edsr_x4", "swinir_x4"):
        arms = s3["models"][arch]["arms"]
        c2_seeds = {r["seed"]: r for r in arms["C2_raw"]["per_seed"]}
        # Absolute MSE band shares for C2_raw (3-seed mean)
        c2_shares = {}
        for k_b, lbl in (("err_pwr_harm", "harm_pct"), ("err_pwr_adj", "adj_pct"), ("err_pwr_comp", "comp_pct")):
            vals = [100.0 * r[k_b] / r["err_pwr_total"] for r in arms["C2_raw"]["per_seed"]]
            c2_shares[lbl] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1))}

        paired_out: dict[str, Any] = {}
        for arm in ("C4a_step_azim", "C4c_harmonic_notch", "C4c_renorm"):
            rows = arms[arm]["per_seed"]
            p_harm_pct, p_adj_pct, p_comp_pct, p_tot_pct = [], [], [], []
            p_psnr, p_alex, p_uper, p_allex, p_harmex = [], [], [], [], []
            for r in rows:
                c2 = c2_seeds[r["seed"]]
                p_harm_pct.append(100.0 * (r["err_pwr_harm"] - c2["err_pwr_harm"]) / c2["err_pwr_harm"])
                p_adj_pct.append(100.0 * (r["err_pwr_adj"] - c2["err_pwr_adj"]) / c2["err_pwr_adj"])
                p_comp_pct.append(100.0 * (r["err_pwr_comp"] - c2["err_pwr_comp"]) / c2["err_pwr_comp"])
                p_tot_pct.append(100.0 * (r["err_pwr_total"] - c2["err_pwr_total"]) / c2["err_pwr_total"])
                p_psnr.append(r["div2k_psnr"] - c2["div2k_psnr"])
                p_alex.append(r["div2k_lpips_alex"] - c2["div2k_lpips_alex"])
                p_uper.append(r["urban_periodic_psnr"] - c2["urban_periodic_psnr"])
                p_allex.append(r["div2k_all2d_ex"] - c2["div2k_all2d_ex"])
                p_harmex.append(r["div2k_harm_ex"] - c2["div2k_harm_ex"])

            def _agg(arr: list[float]) -> dict[str, Any]:
                return {
                    "per_seed": [float(x) for x in arr],
                    "mean": float(np.mean(arr)),
                    "std": float(np.std(arr, ddof=1)),
                    "min": float(np.min(arr)),
                    "max": float(np.max(arr)),
                    "all_same_sign": bool(all(x > 0 for x in arr) or all(x < 0 for x in arr)),
                }

            paired_out[arm] = {
                "harm_mse_pct": _agg(p_harm_pct),
                "adj_mse_pct": _agg(p_adj_pct),
                "comp_mse_pct": _agg(p_comp_pct),
                "tot_mse_pct": _agg(p_tot_pct),
                "delta_psnr": _agg(p_psnr),
                "delta_alex": _agg(p_alex),
                "delta_uper": _agg(p_uper),
                "delta_all2d_ex": _agg(p_allex),
                "delta_harm_ex": _agg(p_harmex),
            }
        out[arch] = {"c2_abs_mse_shares": c2_shares, "paired_vs_c2": paired_out}
    print("[2/5] P0-2/P0-5 paired stats complete.", flush=True)
    return out


def audit_p03_image_bootstrap_cross_proxy(device: torch.device, n_boot: int = 2000) -> dict[str, Any]:
    """P0-3: Image-level paired cluster bootstrap (2,000 resamples of 100 images) for Table 2 (n=32, plus n=16,64)."""
    print("[3/5] P0-3: Running image-level paired cluster bootstrap (2,000 resamples) for Cross-Proxy Diff...", flush=True)
    ds_all = load_eval_only_datasets(DEFAULT_DATA_ROOT, hr_crop=256)
    locks: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    for (arch, proxy), ldir in LOCK_PATHS.items():
        verify_prediction_lock(ldir)
        npz = np.load(ldir / "locked_predictions.npz")
        locks[(arch, proxy)] = {k: npz[k] for k in ALL_PREDICTORS}

    masks_by_n = {n: make_radial_band_masks(224, 224, n_bands=n).numpy() for n in (16, 32, 64)}
    rng = np.random.default_rng(20261201)
    # Shared bootstrap index matrix [n_boot, 100] so paired M2-Adam vs M1 uses exact same image resamples
    boot_idx = rng.integers(0, 100, size=(n_boot, 100))

    out: dict[str, Any] = {str(n): {"r30": {"div2k_val": {}, "urban100": {}}, "pure": {"div2k_val": {}, "urban100": {}}} for n in (16, 32, 64)}

    for arch in ARCHS:
        m0 = _load_ckpt_model(arch, CKPT_MAP[(arch, "w0")], device)
        x0_ds = {}
        for ds_name in ("div2k_val", "urban100"):
            _, _, x0 = _infer_dataset(m0, ds_all[ds_name], device)
            x0_ds[ds_name] = x0
        del m0
        torch.cuda.empty_cache()

        # Store per-image radial band vectors [100, n] for each (ds, arm, n)
        per_img_rad: dict[tuple[str, str, int], np.ndarray] = {}
        for arm in ("lpips_r30", "lpips_pure", "seg_r30", "seg_pure"):
            mw = _load_ckpt_model(arch, CKPT_MAP[(arch, arm)], device)
            for ds_name in ("div2k_val", "urban100"):
                _, _, xw = _infer_dataset(mw, ds_all[ds_name], device)
                s_d = compute_windowed_power_spectrum(xw - x0_ds[ds_name], border_trim=16, window="hann").numpy()  # [100, 224, 224]
                for n, bmasks in masks_by_n.items():
                    # Vectorized radial band means [100, n]
                    counts = bmasks.sum(axis=(1, 2)).clip(min=1)
                    rad = np.einsum("ihw,nhw->in", s_d, bmasks.astype(np.float64)) / counts[None, :]
                    per_img_rad[(ds_name, arm, n)] = rad
            del mw
            torch.cuda.empty_cache()

        for n, bmasks in masks_by_n.items():
            # Precompute locked predictor diffs p_diff[pk] of shape [n]
            p_diffs: dict[str, np.ndarray] = {}
            for pk in ("B3_P_phi", "M1_R_prod", "M2_D_step_sgd", "M2_D_step_adam"):
                pr_s = radial_band_means(locks[(arch, "deeplabv3_r50")][pk], bmasks)
                pr_l = radial_band_means(locks[(arch, "lpips_vgg")][pk], bmasks)
                pr_s = pr_s / max(float(pr_s.sum()), 1e-12)
                pr_l = pr_l / max(float(pr_l.sum()), 1e-12)
                p_diffs[pk] = pr_s - pr_l

            for reg, seg_arm, lp_arm in (("r30", "seg_r30", "lpips_r30"), ("pure", "seg_pure", "lpips_pure")):
                for ds_name in ("div2k_val", "urban100"):
                    rad_s = per_img_rad[(ds_name, seg_arm, n)]  # [100, n]
                    rad_l = per_img_rad[(ds_name, lp_arm, n)]   # [100, n]

                    # Point estimate on full 100 images
                    ms = rad_s.mean(axis=0); ms = ms / max(float(ms.sum()), 1e-12)
                    ml = rad_l.mean(axis=0); ml = ml / max(float(ml.sum()), 1e-12)
                    a_diff_full = ms - ml
                    point = {pk: float(spearmanr(p_diffs[pk], a_diff_full).statistic) for pk in p_diffs}

                    # Image-level cluster bootstrap [n_boot, n]
                    bs_s = rad_s[boot_idx].mean(axis=1)  # [n_boot, n]
                    bs_l = rad_l[boot_idx].mean(axis=1)
                    bs_s = bs_s / np.maximum(bs_s.sum(axis=1, keepdims=True), 1e-12)
                    bs_l = bs_l / np.maximum(bs_l.sum(axis=1, keepdims=True), 1e-12)
                    bs_diff = bs_s - bs_l  # [n_boot, n]

                    # Fast vectorized Spearman via rank along axis=1
                    def _batch_spearman(p_vec: np.ndarray, a_mat: np.ndarray) -> np.ndarray:
                        pr = np.argsort(np.argsort(p_vec)).astype(np.float64)
                        pr = pr - pr.mean()
                        pr_norm = np.linalg.norm(pr)
                        ar = np.argsort(np.argsort(a_mat, axis=1), axis=1).astype(np.float64)
                        ar = ar - ar.mean(axis=1, keepdims=True)
                        ar_norm = np.linalg.norm(ar, axis=1)
                        return (ar @ pr) / np.maximum(ar_norm * pr_norm, 1e-12)

                    r_adam = _batch_spearman(p_diffs["M2_D_step_adam"], bs_diff)
                    r_m1 = _batch_spearman(p_diffs["M1_R_prod"], bs_diff)
                    r_b3 = _batch_spearman(p_diffs["B3_P_phi"], bs_diff)
                    r_sgd = _batch_spearman(p_diffs["M2_D_step_sgd"], bs_diff)
                    diff_vs_m1 = r_adam - r_m1
                    diff_vs_b3 = r_adam - r_b3

                    out[str(n)][reg][ds_name][arch] = {
                        "point": point,
                        "M2_adam_boot_ci": [float(np.quantile(r_adam, 0.025)), float(np.quantile(r_adam, 0.975))],
                        "M2_adam_ci_gt0": bool(np.quantile(r_adam, 0.025) > 0.0),
                        "diff_adam_minus_m1_mean": float(diff_vs_m1.mean()),
                        "diff_adam_minus_m1_ci": [float(np.quantile(diff_vs_m1, 0.025)), float(np.quantile(diff_vs_m1, 0.975))],
                        "beats_m1_95ci": bool(np.quantile(diff_vs_m1, 0.025) > 0.0),
                        "diff_adam_minus_b3_ci": [float(np.quantile(diff_vs_b3, 0.025)), float(np.quantile(diff_vs_b3, 0.975))],
                        "beats_b3_95ci": bool(np.quantile(diff_vs_b3, 0.025) > 0.0),
                        "M1_boot_ci": [float(np.quantile(r_m1, 0.025)), float(np.quantile(r_m1, 0.975))],
                        "M2_sgd_boot_ci": [float(np.quantile(r_sgd, 0.025)), float(np.quantile(r_sgd, 0.975))],
                    }
    print("[3/5] P0-3 image-level bootstrap complete.", flush=True)
    return out


def audit_p13_precond_and_topk_and_layer_scales(device: torch.device) -> dict[str, Any]:
    """P1-3: (a) v_Phi & v_total probes on EDSR+DeepLabV3; (b) Top-K (25/50/100) + M2-Adam vs M1/SGD paired CIs;
    (c) SwinIR vs EDSR layer-wise gradient scale imbalance."""
    print("[4/5] P1-3a/c: Running v_Phi & v_total probes on EDSR+DeepLabV3 and SwinIR/EDSR layer scale audit...", flush=True)
    ds_g1 = load_gate1_datasets(DEFAULT_DATA_ROOT, n_calib=16, hr_crop=256, seed=20261130)
    calib_batches = []
    for i in range(0, 16, 4):
        items = [ds_g1["calib"][j] for j in range(i, i + 4)]
        calib_batches.append({
            "lr": torch.stack([it["lr"] for it in items], dim=0).to(device),
            "hr": torch.stack([it["hr"] for it in items], dim=0).to(device),
        })

    seg_fn = FrozenSegProxy("deeplabv3_r50", device)
    lpips_fn = lpips.LPIPS(net="vgg").to(device).eval().requires_grad_(False)

    # (a) EDSR + DeepLabV3: compare v_fid, v_Phi, v_total (at r30), SGD
    model = load_pretrained_sr("edsr_x4", device, trainable=True)
    params = [p for p in model.parameters() if p.requires_grad]
    meta_seg = json.loads((LOCK_PATHS[("edsr_x4", "deeplabv3_r50")] / "metadata.json").read_text())
    w_r30 = float(meta_seg["w_schedule"]["r30"])

    v_fid = [torch.zeros_like(p) for p in params]
    v_phi = [torch.zeros_like(p) for p in params]
    g_phi = [torch.zeros_like(p) for p in params]
    with ExactRollbackContext(model, disable_tf32=True) as ctx:
        for b in calib_batches:
            model.zero_grad(set_to_none=True)
            gf = torch.autograd.grad(F.l1_loss(model(b["lr"]), b["hr"]), params)
            for acc, g in zip(v_fid, gf):
                acc.add_(g.detach().square() / len(calib_batches))
            model.zero_grad(set_to_none=True)
            gp = torch.autograd.grad(seg_fn.kl_loss(model(b["lr"]), b["hr"]), params)
            for acc_v, acc_g, g in zip(v_phi, g_phi, gp):
                acc_v.add_(g.detach().square() / len(calib_batches))
                acc_g.add_(g.detach() / len(calib_batches))

        dirs = {
            "d_sgd": g_phi,
            "d_vfid": [g / (vf.sqrt() + 1e-8) for g, vf in zip(g_phi, v_fid)],
            "d_vphi": [g / (vp.sqrt() + 1e-8) for g, vp in zip(g_phi, v_phi)],
            "d_vtotal_r30": [g / ((vf + (w_r30 ** 2) * vp).sqrt() + 1e-8) for g, vf, vp in zip(g_phi, v_fid, v_phi)],
        }
        probe_specs = {}
        for dname, dvec in dirs.items():
            sp = _central_diff_step_spectrum(
                model, params, dvec, calib_batches,
                forward_fn=lambda m, b: m(b["lr"]),
                rng_snap=ctx._rng_snap,
                alpha=1e-4, border_trim=16, window="hann", color_mode="rgb_sum",
            )
            probe_specs[dname] = deradialize_spectrum(sp).cpu().numpy()
    del model
    torch.cuda.empty_cache()

    # Evaluate those 4 probes on EDSR DeepLabV3 r30 & pure (DIV2K & Urban100)
    ds_eval = load_eval_only_datasets(DEFAULT_DATA_ROOT, hr_crop=256)
    m0 = _load_ckpt_model("edsr_x4", CKPT_MAP[("edsr_x4", "w0")], device)
    precond_eval: dict[str, Any] = {}
    for ds_name in ("div2k_val", "urban100"):
        _, hr, x0 = _infer_dataset(m0, ds_eval[ds_name], device)
        s_xhr = compute_windowed_power_spectrum(hr, border_trim=16, window="hann").numpy().mean(axis=0)
        precond_eval[ds_name] = {}
        for reg, arm in (("r30", "seg_r30"), ("pure", "seg_pure")):
            mw = _load_ckpt_model("edsr_x4", CKPT_MAP[("edsr_x4", arm)], device)
            _, _, xw = _infer_dataset(mw, ds_eval[ds_name], device)
            del mw
            torch.cuda.empty_cache()
            sd = deradialize_spectrum(torch.from_numpy(compute_windowed_power_spectrum(xw - x0, border_trim=16, window="hann").numpy().mean(axis=0))).numpy()
            sxw = compute_windowed_power_spectrum(xw, border_trim=16, window="hann").numpy().mean(axis=0)
            se = deradialize_spectrum(torch.from_numpy(np.maximum(0.0, np.log((sxw + 1e-12) / (s_xhr + 1e-12))))).numpy()
            precond_eval[ds_name][reg] = {
                dn: {
                    "dP50_mean": float(topk_peak_metrics(p_arr, sd, k=50)["precision_at_k"]),
                    "exP50_mean": float(topk_peak_metrics(p_arr, se, k=50)["precision_at_k"]),
                }
                for dn, p_arr in probe_specs.items()
            }
    del m0
    torch.cuda.empty_cache()

    # (c) Layer-wise gradient norm CV/ratio on SwinIR vs EDSR (DeepLabV3 & LPIPS)
    layer_stats: dict[str, Any] = {}
    for arch in ("edsr_x4", "swinir_x4"):
        m = load_pretrained_sr(arch, device, trainable=True)
        named_p = [(n, p) for n, p in m.named_parameters() if p.requires_grad and p.ndim >= 2]
        ps = [p for _, p in named_p]
        b0 = calib_batches[0]
        m.zero_grad(set_to_none=True)
        g_lp = torch.autograd.grad(lpips_fn(2.0 * m(b0["lr"]) - 1.0, 2.0 * b0["hr"] - 1.0).mean(), ps)
        m.zero_grad(set_to_none=True)
        g_sg = torch.autograd.grad(seg_fn.kl_loss(m(b0["lr"]), b0["hr"]), ps)
        rms_lp = np.array([float(g.detach().float().square().mean().sqrt().item()) for g in g_lp])
        rms_sg = np.array([float(g.detach().float().square().mean().sqrt().item()) for g in g_sg])
        # Separate upsampler/head vs body layers
        up_idx = [i for i, (n, _) in enumerate(named_p) if ("upsample" in n or "tail" in n or "conv_before_upsample" in n or "conv_last" in n)]
        body_idx = [i for i in range(len(named_p)) if i not in up_idx]
        layer_stats[arch] = {
            "lpips_rms_max_over_median": float(rms_lp.max() / max(float(np.median(rms_lp)), 1e-12)),
            "seg_rms_max_over_median": float(rms_sg.max() / max(float(np.median(rms_sg)), 1e-12)),
            "lpips_up_over_body_rms": float(rms_lp[up_idx].mean() / max(float(rms_lp[body_idx].mean()), 1e-12)),
            "seg_up_over_body_rms": float(rms_sg[up_idx].mean() / max(float(rms_sg[body_idx].mean()), 1e-12)),
        }
        del m
        torch.cuda.empty_cache()

    print("[5/5] P1-3b: Computing Top-K (25/50/100) sensitivity & M2-Adam vs M1/M2-SGD per-image paired CIs...", flush=True)
    topk_and_paired: dict[str, Any] = {}
    for arch in ARCHS:
        m0 = _load_ckpt_model(arch, CKPT_MAP[(arch, "w0")], device)
        _, hr_d, x0_d = _infer_dataset(m0, ds_eval["div2k_val"], device)
        del m0
        torch.cuda.empty_cache()

        arch_tk: dict[str, Any] = {}
        for proxy, arm in (("lpips_vgg", "lpips_pure"), ("deeplabv3_r50", "seg_pure")):
            npz = np.load(LOCK_PATHS[(arch, proxy)] / "locked_predictions.npz")
            p_derad = {k: deradialize_spectrum(torch.from_numpy(npz[k])).numpy() for k in ("B2_harmonic", "B3_P_phi", "B4_G_white", "M1_R_prod", "M2_D_step_sgd", "M2_D_step_adam")}
            mw = _load_ckpt_model(arch, CKPT_MAP[(arch, arm)], device)
            _, _, xw_d = _infer_dataset(mw, ds_eval["div2k_val"], device)
            del mw
            torch.cuda.empty_cache()

            s_d = compute_windowed_power_spectrum(xw_d - x0_d, border_trim=16, window="hann").numpy()
            s_d_mean_derad = deradialize_spectrum(torch.from_numpy(s_d.mean(axis=0))).numpy()
            d_imgs = [deradialize_spectrum(torch.from_numpy(s_d[i])).numpy() for i in range(len(s_d))]

            k_res = {}
            for k_val in (25, 50, 100):
                k_res[str(k_val)] = {
                    pk: float(topk_peak_metrics(p_derad[pk], s_d_mean_derad, k=k_val)["precision_at_k"])
                    for pk in p_derad
                }
            # Per-image paired CI of M2-Adam vs M1 and M2-SGD at K=50
            p50_img = {
                pk: np.array([topk_peak_metrics(p_derad[pk], dd, k=50)["precision_at_k"] for dd in d_imgs])
                for pk in ("M1_R_prod", "M2_D_step_sgd", "M2_D_step_adam")
            }
            arch_tk[proxy] = {
                "topk_mean_spec": k_res,
                "paired_img50_adam_vs_m1": cluster_bootstrap_diff(p50_img["M2_D_step_adam"], p50_img["M1_R_prod"], n_boot=2000),
                "paired_img50_adam_vs_sgd": cluster_bootstrap_diff(p50_img["M2_D_step_adam"], p50_img["M2_D_step_sgd"], n_boot=2000),
            }
        topk_and_paired[arch] = arch_tk

    return {
        "edsr_deeplab_precond_ablation": precond_eval,
        "layer_grad_scale_imbalance": layer_stats,
        "topk_and_method_paired_ci": topk_and_paired,
    }


def main() -> None:
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    report = {
        "p01_pareto_envelope": audit_p01_pareto_envelope(device),
        "p05_stage3_paired_and_shares": audit_p05_stage3_paired_and_shares(),
        "p03_image_bootstrap_cross_proxy": audit_p03_image_bootstrap_cross_proxy(device, n_boot=2000),
        "p13_probe_ablations": audit_p13_precond_and_topk_and_layer_scales(device),
    }
    out_p = PAPER / "meta_review_audit.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"SAVED {out_p}", flush=True)


if __name__ == "__main__":
    main()
