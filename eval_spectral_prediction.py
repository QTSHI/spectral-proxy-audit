#!/usr/bin/env python3
"""Gate 1 Blind Unblinding Evaluator: verifies SHA-256 lock and scores B1-B5, M1, M2."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import lpips
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import kendalltau, spearmanr
from torch import Tensor
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from blind_spectral_probe import (  # noqa: E402
    compute_band_metrics,
    compute_windowed_power_spectrum,
    deradialize_spectrum,
    verify_prediction_lock,
)
from sr_data import DEFAULT_DATA_ROOT, load_eval_only_datasets  # noqa: E402
from sr_models import build_sr_model, compute_psnr  # noqa: E402

BASELINE_KEYS = ("B1_radial", "B2_harmonic", "B3_P_phi", "B4_G_white", "B5_init_resid")
METHOD_KEYS = ("M1_R_prod", "M2_D_step_sgd", "M2_D_step_adam")
ALL_PREDICTORS = BASELINE_KEYS + METHOD_KEYS


def compute_ssim_batch(pred: Tensor, target: Tensor) -> Tensor:
    """Compute per-image SSIM [B] on [0, 1] tensors."""
    x = pred.clamp(0.0, 1.0).float()
    y = target.clamp(0.0, 1.0).float()
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    mu_x = F.avg_pool2d(x, 11, stride=1, padding=5)
    mu_y = F.avg_pool2d(y, 11, stride=1, padding=5)
    sigma_x = F.avg_pool2d(x * x, 11, stride=1, padding=5) - mu_x * mu_x
    sigma_y = F.avg_pool2d(y * y, 11, stride=1, padding=5) - mu_y * mu_y
    sigma_xy = F.avg_pool2d(x * y, 11, stride=1, padding=5) - mu_x * mu_y
    num = (2.0 * mu_x * mu_y + c1) * (2.0 * sigma_xy + c2)
    den = (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x + sigma_y + c2)
    return (num / den.clamp_min(1e-12)).mean(dim=(1, 2, 3))


def radial_band_means(spec_2d: np.ndarray, band_masks: np.ndarray) -> np.ndarray:
    """Reduce a 2D spectrum [H, W] to [n_bands] radial ring means."""
    return np.array([float(spec_2d[m].mean()) for m in band_masks], dtype=np.float64)


def safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    if np.std(x) < 1e-15 or np.std(y) < 1e-15:
        return 0.0
    val = float(spearmanr(x, y).statistic)
    return 0.0 if np.isnan(val) else val


def safe_kendall(x: np.ndarray, y: np.ndarray) -> float:
    if np.std(x) < 1e-15 or np.std(y) < 1e-15:
        return 0.0
    val = float(kendalltau(x, y).statistic)
    return 0.0 if np.isnan(val) else val


def topk_peak_metrics(pred_derad: np.ndarray, actual_derad: np.ndarray, k: int = 50) -> dict[str, float]:
    """Compute Precision@K and IoU on top-K de-radialized 2D spectral peaks (excluding center DC)."""
    h, w = pred_derad.shape
    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    valid = ((yy - cy) ** 2 + (xx - cx) ** 2) > 4 ** 2

    p_vals = np.where(valid, pred_derad, -np.inf).ravel()
    a_vals = np.where(valid, actual_derad, -np.inf).ravel()

    k_eff = min(int(k), int(valid.sum()))
    p_idx = set(np.argpartition(p_vals, -k_eff)[-k_eff:].tolist())
    a_idx = set(np.argpartition(a_vals, -k_eff)[-k_eff:].tolist())
    inter = len(p_idx & a_idx)
    union = len(p_idx | a_idx)
    return {
        "precision_at_k": float(inter / max(k_eff, 1)),
        "iou": float(inter / max(union, 1)),
    }


def cluster_bootstrap_diff(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 20261130,
) -> dict[str, float]:
    """Paired image-level cluster bootstrap 95% CI for mean(scores_a - scores_b)."""
    diff = np.asarray(scores_a, dtype=np.float64) - np.asarray(scores_b, dtype=np.float64)
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = diff[idx].mean(axis=1)
    return {
        "mean_diff": float(diff.mean()),
        "ci_low": float(np.quantile(boot, 0.025)),
        "ci_high": float(np.quantile(boot, 0.975)),
    }


def _load_ckpt_model(model_name: str, ckpt_path: Path, device: torch.device) -> torch.nn.Module:
    model = build_sr_model(model_name).to(device)
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=True)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval().requires_grad_(False)
    return model


@torch.no_grad()
def _infer_dataset(
    model: torch.nn.Module,
    ds: Any,
    device: torch.device,
    batch_size: int = 10,
) -> tuple[Tensor, Tensor, Tensor]:
    lrs, hrs, preds = [], [], []
    for i in range(0, len(ds), batch_size):
        items = [ds[j] for j in range(i, min(i + batch_size, len(ds)))]
        lr_b = torch.stack([it["lr"] for it in items], dim=0).to(device)
        hr_b = torch.stack([it["hr"] for it in items], dim=0).to(device)
        pred_b = model(lr_b)
        lrs.append(lr_b.cpu())
        hrs.append(hr_b.cpu())
        preds.append(pred_b.cpu())
    return torch.cat(lrs, dim=0), torch.cat(hrs, dim=0), torch.cat(preds, dim=0)


def evaluate_pair(
    preds_map: dict[str, np.ndarray],
    band_masks: np.ndarray,
    x_w: Tensor,
    x_0: Tensor,
    x_hr: Tensor,
    lpips_fn: torch.nn.Module,
    device: torch.device,
    *,
    lpips_alex_fn: torch.nn.Module | None = None,
    border_trim: int = 16,
    top_k: int = 50,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Score all predictors against held-out predictions x_w vs x_0 and x_hr."""
    n_img = x_w.shape[0]
    n_bands = band_masks.shape[0]
    bm_t = torch.from_numpy(band_masks)

    psnr_w = compute_psnr(x_w, x_hr).numpy()
    psnr_0 = compute_psnr(x_0, x_hr).numpy()
    ssim_w = compute_ssim_batch(x_w, x_hr).numpy()
    ssim_0 = compute_ssim_batch(x_0, x_hr).numpy()

    lp_w, lp_0 = [], []
    la_w, la_0 = [], []
    with torch.no_grad():
        for i in range(0, n_img, 10):
            pw = x_w[i : i + 10].to(device)
            p0 = x_0[i : i + 10].to(device)
            hr = x_hr[i : i + 10].to(device)
            lp_w.append(lpips_fn(2.0 * pw - 1.0, 2.0 * hr - 1.0).view(-1).cpu().numpy())
            lp_0.append(lpips_fn(2.0 * p0 - 1.0, 2.0 * hr - 1.0).view(-1).cpu().numpy())
            if lpips_alex_fn is not None:
                la_w.append(lpips_alex_fn(2.0 * pw - 1.0, 2.0 * hr - 1.0).view(-1).cpu().numpy())
                la_0.append(lpips_alex_fn(2.0 * p0 - 1.0, 2.0 * hr - 1.0).view(-1).cpu().numpy())
    lpips_w = np.concatenate(lp_w)
    lpips_0 = np.concatenate(lp_0)
    alex_w = np.concatenate(la_w) if la_w else np.zeros_like(lpips_w)
    alex_0 = np.concatenate(la_0) if la_0 else np.zeros_like(lpips_0)

    c_mat = np.zeros((n_img, n_bands), dtype=np.float64)
    h_mat = np.zeros((n_img, n_bands), dtype=np.float64)
    e_mat = np.zeros((n_img, n_bands), dtype=np.float64)
    for idx in range(n_img):
        bm = compute_band_metrics(
            x_w[idx : idx + 1], x_0[idx : idx + 1], x_hr[idx : idx + 1], bm_t, border_trim=border_trim, window="hann"
        )
        c_mat[idx] = bm["C_b"]
        h_mat[idx] = bm["H_b"]
        e_mat[idx] = bm["E_b"]

    s_delta_imgs = compute_windowed_power_spectrum(x_w - x_0, border_trim=border_trim, window="hann").numpy()
    s_xw_imgs = compute_windowed_power_spectrum(x_w, border_trim=border_trim, window="hann").numpy()
    s_xhr_imgs = compute_windowed_power_spectrum(x_hr, border_trim=border_trim, window="hann").numpy()
    s_delta_mean = s_delta_imgs.mean(axis=0)
    s_excess_ratio_mean = np.log((s_xw_imgs.mean(axis=0) + 1e-12) / (s_xhr_imgs.mean(axis=0) + 1e-12))

    s_delta_derad = deradialize_spectrum(torch.from_numpy(s_delta_mean)).numpy()

    per_img_scores: dict[str, dict[str, np.ndarray]] = {}
    summary_scores: dict[str, Any] = {}
    for pk in ALL_PREDICTORS:
        p2d = preds_map[pk]
        p_rad = radial_band_means(p2d, band_masks)
        p_derad = deradialize_spectrum(torch.from_numpy(p2d)).numpy()

        rho_c = np.array([safe_spearman(p_rad, c_mat[i]) for i in range(n_img)])
        rho_h = np.array([safe_spearman(p_rad, h_mat[i]) for i in range(n_img)])
        rho_e = np.array([safe_spearman(p_rad, e_mat[i]) for i in range(n_img)])
        prec_imgs = np.array([
            topk_peak_metrics(p_derad, deradialize_spectrum(torch.from_numpy(s_delta_imgs[i])).numpy(), k=top_k)[
                "precision_at_k"
            ]
            for i in range(n_img)
        ])
        per_img_scores[pk] = {
            "rho_C": rho_c,
            "rho_H": rho_h,
            "rho_E": rho_e,
            "prec_at_k": prec_imgs,
        }
        mean_peaks = topk_peak_metrics(p_derad, s_delta_derad, k=top_k)
        summary_scores[pk] = {
            "mean_rho_C": safe_spearman(p_rad, c_mat.mean(axis=0)),
            "mean_tau_C": safe_kendall(p_rad, c_mat.mean(axis=0)),
            "mean_rho_H": safe_spearman(p_rad, h_mat.mean(axis=0)),
            "mean_rho_E": safe_spearman(p_rad, e_mat.mean(axis=0)),
            "img_rho_C_mean": float(rho_c.mean()),
            "img_rho_H_mean": float(rho_h.mean()),
            "img_rho_E_mean": float(rho_e.mean()),
            "img_prec_at_k_mean": float(prec_imgs.mean()),
            "mean_spec_prec_at_k": mean_peaks["precision_at_k"],
            "mean_spec_iou": mean_peaks["iou"],
        }

    # Bootstrap comparisons: each M vs every B1-B5
    bootstrap: dict[str, Any] = {}
    for mk in METHOD_KEYS:
        bootstrap[mk] = {}
        for bk in BASELINE_KEYS:
            bootstrap[mk][bk] = {
                metric: cluster_bootstrap_diff(
                    per_img_scores[mk][metric], per_img_scores[bk][metric], n_boot=n_boot
                )
                for metric in ("rho_C", "rho_H", "rho_E", "prec_at_k")
            }

    return {
        "quality": {
            "psnr_w0": float(psnr_0.mean()),
            "psnr_w": float(psnr_w.mean()),
            "delta_psnr": float((psnr_w - psnr_0).mean()),
            "ssim_w0": float(ssim_0.mean()),
            "ssim_w": float(ssim_w.mean()),
            "lpips_w0": float(lpips_0.mean()),
            "lpips_w": float(lpips_w.mean()),
            "delta_lpips": float((lpips_w - lpips_0).mean()),
            "lpips_alex_w0": float(alex_0.mean()),
            "lpips_alex_w": float(alex_w.mean()),
            "delta_lpips_alex": float((alex_w - alex_0).mean()),
        },
        "bands": {
            "C_b_mean": c_mat.mean(axis=0).tolist(),
            "H_b_mean": h_mat.mean(axis=0).tolist(),
            "E_b_mean": e_mat.mean(axis=0).tolist(),
        },
        "predictors": summary_scores,
        "bootstrap_vs_baselines": bootstrap,
        "spectra_2d": {
            "s_delta_derad": s_delta_derad,
            "s_excess_ratio": s_excess_ratio_mean,
        },
    }


def _plot_unblinding(
    out_png: Path,
    locks: dict[str, dict[str, np.ndarray]],
    evals: dict[str, dict[str, Any]],
    traj: dict[str, list[dict[str, Any]]],
) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), dpi=180)
    models = ["edsr_x4", "swinir_x4"]
    titles = {
        "edsr_x4": "EDSR-x4 (CNN)",
        "swinir_x4": "SwinIR-x4 (Window-8)",
    }

    for row, mname in enumerate(models):
        p_map = locks[mname]
        ev = evals[mname]
        m1_d = np.log10(deradialize_spectrum(torch.from_numpy(p_map["M1_R_prod"])).numpy() + 1e-6)
        m2_d = np.log10(deradialize_spectrum(torch.from_numpy(p_map["M2_D_step_adam"])).numpy() + 1e-6)
        act_d = np.log10(ev["spectra_2d"]["s_delta_derad"] + 1e-6)

        for col, (arr, sub) in enumerate((
            (m1_d, f"{titles[mname]}\nLocked M1 (R_prod) De-rad"),
            (m2_d, f"{titles[mname]}\nLocked M2 (D_step Adam) De-rad"),
            (act_d, f"{titles[mname]}\nActual Delta De-rad (2k steps)"),
        )):
            ax = axes[row, col]
            vmin, vmax = np.quantile(arr, [0.02, 0.98])
            ax.imshow(arr, cmap="inferno", vmin=vmin, vmax=vmax)
            ax.set_title(sub, fontsize=9)
            ax.axis("off")

        ax_b = axes[row, 3]
        bands = np.arange(len(ev["bands"]["C_b_mean"]))
        ax_b.plot(bands, ev["bands"]["C_b_mean"], "o-", label="C_b (change)")
        ax_b.plot(bands, ev["bands"]["H_b_mean"], "s--", label="H_b (err inc)")
        ax_b.plot(bands, ev["bands"]["E_b_mean"], "^:", label="E_b (excess)")
        ax_b.axhline(0.0, color="gray", lw=0.8)
        ax_b.set_title(f"{titles[mname]}\nRadial Band Targets", fontsize=9)
        ax_b.set_xlabel("Radial Band (0=DC -> 7=Nyquist)")
        ax_b.legend(fontsize=7)

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate 1 blind unblinding evaluator.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--target-ratio", default="1.0")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--report-name", default="gate1_report.json")
    parser.add_argument("--plot-name", default="gate1_blind_unblinding.png")
    args = parser.parse_args()

    device = torch.device(args.device)
    ds = load_eval_only_datasets(args.data_root, hr_crop=256)
    lpips_fn = lpips.LPIPS(net="vgg").to(device)
    lpips_fn.eval().requires_grad_(False)
    lpips_alex_fn = lpips.LPIPS(net="alex").to(device)
    lpips_alex_fn.eval().requires_grad_(False)

    locks: dict[str, dict[str, np.ndarray]] = {}
    band_masks_map: dict[str, np.ndarray] = {}
    metas: dict[str, dict[str, Any]] = {}
    for mname in ("edsr_x4", "swinir_x4"):
        lock_dir = args.run_dir / "lock" / mname
        metas[mname] = verify_prediction_lock(lock_dir)
        npz = np.load(lock_dir / "locked_predictions.npz")
        locks[mname] = {k: npz[k] for k in ALL_PREDICTORS}
        band_masks_map[mname] = npz["band_masks"]

    report: dict[str, Any] = {"datasets": {}, "cross_arch_diff": {}, "trajectories": {}}

    for ds_name in ("div2k_val", "urban100"):
        eval_ds = ds[ds_name]
        ds_res: dict[str, Any] = {}
        traj_map: dict[str, list[dict[str, Any]]] = {}
        final_evals: dict[str, Any] = {}

        for mname in ("edsr_x4", "swinir_x4"):
            traj_list = []
            for step in (100, 500, 1000, 2000):
                ckpt_0 = args.run_dir / "finetune" / mname / "ratio_0.0" / f"step_{step}.pt"
                ckpt_w = args.run_dir / "finetune" / mname / f"ratio_{args.target_ratio}" / f"step_{step}.pt"
                m0 = _load_ckpt_model(mname, ckpt_0, device)
                mw = _load_ckpt_model(mname, ckpt_w, device)
                _, hr, x0 = _infer_dataset(m0, eval_ds, device)
                _, _, xw = _infer_dataset(mw, eval_ds, device)
                ev = evaluate_pair(
                    locks[mname],
                    band_masks_map[mname],
                    xw,
                    x0,
                    hr,
                    lpips_fn,
                    device,
                    lpips_alex_fn=lpips_alex_fn,
                    border_trim=16,
                    top_k=50,
                    n_boot=args.n_boot if step == 2000 else 200,
                )
                traj_list.append({
                    "step": step,
                    "quality": ev["quality"],
                    "M1_rho_C": ev["predictors"]["M1_R_prod"]["img_rho_C_mean"],
                    "M2_sgd_rho_C": ev["predictors"]["M2_D_step_sgd"]["img_rho_C_mean"],
                    "M2_adam_rho_C": ev["predictors"]["M2_D_step_adam"]["img_rho_C_mean"],
                    "M2_adam_prec50": ev["predictors"]["M2_D_step_adam"]["mean_spec_prec_at_k"],
                })
                if step == 2000:
                    final_evals[mname] = ev

            traj_map[mname] = traj_list
            # Strip non-JSON 2D arrays for report
            ev_json = {k: v for k, v in final_evals[mname].items() if k != "spectra_2d"}
            ds_res[mname] = ev_json

        # Cross-architecture differential prediction (SwinIR - EDSR)
        bm = band_masks_map["edsr_x4"]
        diff_actual_c = np.array(final_evals["swinir_x4"]["bands"]["C_b_mean"]) - np.array(
            final_evals["edsr_x4"]["bands"]["C_b_mean"]
        )
        diff_actual_2d = final_evals["swinir_x4"]["spectra_2d"]["s_delta_derad"] - final_evals["edsr_x4"]["spectra_2d"]["s_delta_derad"]
        diff_scores = {}
        for pk in ALL_PREDICTORS:
            sw_r = radial_band_means(locks["swinir_x4"][pk], bm)
            ed_r = radial_band_means(locks["edsr_x4"][pk], bm)
            sw_r /= max(sw_r.sum(), 1e-12)
            ed_r /= max(ed_r.sum(), 1e-12)
            sw_d = deradialize_spectrum(torch.from_numpy(locks["swinir_x4"][pk])).numpy()
            ed_d = deradialize_spectrum(torch.from_numpy(locks["edsr_x4"][pk])).numpy()
            diff_scores[pk] = {
                "radial_diff_spearman_C": safe_spearman(sw_r - ed_r, diff_actual_c),
                "derad_2d_diff_spearman": safe_spearman((sw_d - ed_d).ravel(), diff_actual_2d.ravel()),
            }

        report["datasets"][ds_name] = ds_res
        report["cross_arch_diff"][ds_name] = diff_scores
        report["trajectories"][ds_name] = traj_map

        if ds_name == "div2k_val":
            _plot_unblinding(
                args.run_dir / "eval" / args.plot_name,
                locks,
                final_evals,
                traj_map,
            )

    eval_dir = args.run_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    report_path = eval_dir / args.report_name
    report_path.write_text(json.dumps(report, indent=2))
    print(f"Saved Gate 1 report to {report_path}")


if __name__ == "__main__":
    main()
