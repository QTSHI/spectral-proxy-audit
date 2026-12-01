#!/usr/bin/env python3
"""Gate 1 Conflict-Regime Stress Test (r=30 & pure LPIPS, lr=1e-4, 1500 steps).

Strictly reuses the ORIGINAL pre-registered SHA-256 locked predictions from
`runs/gate1_blind_test/lock/{edsr_x4,swinir_x4}` with zero re-probing.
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
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from blind_spectral_probe import (  # noqa: E402
    compute_windowed_power_spectrum,
    deradialize_spectrum,
    verify_prediction_lock,
)
from eval_spectral_prediction import (  # noqa: E402
    ALL_PREDICTORS,
    BASELINE_KEYS,
    METHOD_KEYS,
    _infer_dataset,
    _load_ckpt_model,
    cluster_bootstrap_diff,
    evaluate_pair,
    radial_band_means,
    safe_spearman,
    topk_peak_metrics,
)
from sr_data import DEFAULT_DATA_ROOT, load_eval_only_datasets, load_train_only_dataset  # noqa: E402
from sr_models import compute_psnr, load_pretrained_sr  # noqa: E402

SAVE_STEPS = (100, 500, 1000, 1500)


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_train_arm(
    model_name: str,
    arm: str,
    run_dir: Path,
    data_root: Path,
    device: torch.device,
    *,
    lr_val: float = 1e-4,
    batch_size: int = 8,
) -> None:
    torch.set_num_threads(4)
    lock_meta = verify_prediction_lock(run_dir / "lock" / model_name)
    r0 = float(lock_meta["initial_grad_norm_ratio_lpips_over_l1"])

    if arm == "w0":
        l1_w, lp_w = 1.0, 0.0
    elif arm == "r30":
        l1_w, lp_w = 1.0, 30.0 / max(r0, 1e-12)
    elif arm == "pure_lpips":
        l1_w, lp_w = 0.0, 1.0
    else:
        raise ValueError(f"Unknown arm={arm!r}")

    arm_dir = run_dir / "conflict_finetune" / model_name / arm
    total_steps = max(SAVE_STEPS)
    if (arm_dir / f"step_{total_steps}.pt").is_file():
        print(f"[skip] {model_name}/{arm} already finished")
        return

    _seed_all(20261130)
    train_ds = load_train_only_dataset(data_root, n_calib=16, hr_crop=256, seed=20261130)
    gen = torch.Generator().manual_seed(20261130)
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True, generator=gen)
    loader_iter = iter(loader)

    model = load_pretrained_sr(model_name, device, trainable=True)
    opt = torch.optim.Adam(model.parameters(), lr=lr_val)
    lpips_fn = lpips.LPIPS(net="vgg").to(device)
    lpips_fn.eval().requires_grad_(False)

    arm_dir.mkdir(parents=True, exist_ok=True)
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
        loss = pred.new_zeros(())
        if l1_w > 0.0:
            loss = loss + l1_w * F.l1_loss(pred, hr_gt)
        if lp_w > 0.0:
            loss = loss + lp_w * lpips_fn(2.0 * pred - 1.0, 2.0 * hr_gt - 1.0).mean()
        loss.backward()
        opt.step()

        if step in SAVE_STEPS:
            ckpt_p = arm_dir / f"step_{step}.pt"
            tmp_p = ckpt_p.with_suffix(".pt.tmp")
            torch.save(
                {
                    "model": model_name,
                    "arm": arm,
                    "l1_w": l1_w,
                    "lp_w": lp_w,
                    "lr": lr_val,
                    "step": step,
                    "state_dict": model.state_dict(),
                },
                tmp_p,
            )
            tmp_p.replace(ckpt_p)
            print(
                f"[{model_name}/{arm}] step={step}/{total_steps} loss={float(loss.item()):.4f} "
                f"elapsed={time.perf_counter()-t0:.1f}s",
                flush=True,
            )


def _evaluate_excess_2d_peaks(
    preds_map: dict[str, np.ndarray],
    x_w: torch.Tensor,
    x_hr: torch.Tensor,
    *,
    border_trim: int = 16,
    top_k: int = 50,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Evaluate 2D anomaly peak hit rate directly against off-manifold spectral excess log(S_xw / S_xhr)."""
    s_xw = compute_windowed_power_spectrum(x_w, border_trim=border_trim, window="hann").numpy()
    s_xhr = compute_windowed_power_spectrum(x_hr, border_trim=border_trim, window="hann").numpy()
    excess_mean = np.maximum(0.0, np.log((s_xw.mean(axis=0) + 1e-12) / (s_xhr.mean(axis=0) + 1e-12)))
    excess_mean_derad = deradialize_spectrum(torch.from_numpy(excess_mean)).numpy()

    n_img = x_w.shape[0]
    excess_imgs_derad = [
        deradialize_spectrum(
            torch.from_numpy(np.maximum(0.0, np.log((s_xw[i] + 1e-12) / (s_xhr[i] + 1e-12))))
        ).numpy()
        for i in range(n_img)
    ]

    per_img: dict[str, np.ndarray] = {}
    scores: dict[str, dict[str, float]] = {}
    for pk in ALL_PREDICTORS:
        p_derad = deradialize_spectrum(torch.from_numpy(preds_map[pk])).numpy()
        mean_m = topk_peak_metrics(p_derad, excess_mean_derad, k=top_k)
        img_m = np.array([topk_peak_metrics(p_derad, ex_d, k=top_k)["precision_at_k"] for ex_d in excess_imgs_derad])
        per_img[pk] = img_m
        scores[pk] = {
            "excess_prec50_mean": mean_m["precision_at_k"],
            "excess_iou_mean": mean_m["iou"],
            "excess_prec50_img": float(img_m.mean()),
        }

    boot: dict[str, Any] = {}
    for mk in METHOD_KEYS:
        boot[mk] = {
            bk: cluster_bootstrap_diff(per_img[mk], per_img[bk], n_boot=n_boot)
            for bk in BASELINE_KEYS
        }
    return {
        "scores": scores,
        "bootstrap_vs_baselines": boot,
        "excess_mean_derad": excess_mean_derad,
        "excess_mean_raw": excess_mean,
    }


def _plot_conflict_unblinding(
    out_png: Path,
    locks: dict[str, dict[str, np.ndarray]],
    evals: dict[str, dict[str, Any]],
    excess_maps: dict[str, dict[str, Any]],
    arm: str,
) -> None:
    fig, axes = plt.subplots(2, 5, figsize=(19, 7.8), dpi=180)
    titles = {"edsr_x4": "EDSR-x4 (CNN)", "swinir_x4": "SwinIR-x4 (Window-8)"}
    for row, mname in enumerate(("edsr_x4", "swinir_x4")):
        p_map = locks[mname]
        ev = evals[mname]
        ex = excess_maps[mname]
        panels = [
            (np.log10(deradialize_spectrum(torch.from_numpy(p_map["M1_R_prod"])).numpy() + 1e-6), f"{titles[mname]}\nLocked M1 (R_prod)"),
            (np.log10(deradialize_spectrum(torch.from_numpy(p_map["M2_D_step_adam"])).numpy() + 1e-6), f"{titles[mname]}\nLocked M2 (D_step Adam)"),
            (np.log10(ev["spectra_2d"]["s_delta_derad"] + 1e-6), f"{titles[mname]}\nActual Delta ({arm})"),
            (np.log10(ex["excess_mean_derad"] + 1e-6), f"{titles[mname]}\nOff-Manifold Excess ({arm})"),
        ]
        for col, (arr, sub) in enumerate(panels):
            ax = axes[row, col]
            vmin, vmax = np.quantile(arr, [0.02, 0.98])
            ax.imshow(arr, cmap="inferno", vmin=vmin, vmax=vmax)
            ax.set_title(sub, fontsize=9)
            ax.axis("off")

        ax_b = axes[row, 4]
        bands = np.arange(len(ev["bands"]["C_b_mean"]))
        ax_b.plot(bands, ev["bands"]["C_b_mean"], "o-", label="C_b")
        ax_b.plot(bands, ev["bands"]["H_b_mean"], "s--", label="H_b")
        ax_b.plot(bands, ev["bands"]["E_b_mean"], "^:", label="E_b (excess)")
        ax_b.axhline(0.0, color="gray", lw=0.8)
        ax_b.set_title(f"{titles[mname]}\nRadial C_b / H_b / E_b", fontsize=9)
        ax_b.set_xlabel("Band (0=DC -> 7=Nyquist)")
        ax_b.legend(fontsize=7)

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def _plot_conflict_crops(
    out_png: Path,
    run_dir: Path,
    eval_ds: Any,
    device: torch.device,
    arm: str,
) -> None:
    neg_split = json.loads((run_dir / "lock/edsr_x4/urban100_neg_ctrl_split.json").read_text())
    pick_ids = [neg_split["periodic_texture_ids"][0], neg_split["smooth_ids"][0]]
    items = [next(it for it in (eval_ds[i] for i in range(len(eval_ds))) if it["id"] == pid) for pid in pick_ids]

    models = {
        "edsr_0": _load_ckpt_model("edsr_x4", run_dir / "conflict_finetune/edsr_x4/w0/step_1500.pt", device),
        "edsr_w": _load_ckpt_model("edsr_x4", run_dir / f"conflict_finetune/edsr_x4/{arm}/step_1500.pt", device),
        "swin_0": _load_ckpt_model("swinir_x4", run_dir / "conflict_finetune/swinir_x4/w0/step_1500.pt", device),
        "swin_w": _load_ckpt_model("swinir_x4", run_dir / f"conflict_finetune/swinir_x4/{arm}/step_1500.pt", device),
    }

    fig, axes = plt.subplots(2, 5, figsize=(15, 6.2), dpi=180)
    col_titles = ["GT", "EDSR w0", f"EDSR {arm}", "SwinIR w0", f"SwinIR {arm}"]
    with torch.no_grad():
        for row, it in enumerate(items):
            lr = it["lr"][None].to(device)
            hr = it["hr"][None].to(device)
            imgs = [hr] + [models[k](lr) for k in ("edsr_0", "edsr_w", "swin_0", "swin_w")]
            tag = "Periodic" if row == 0 else "Smooth"
            for col, img in enumerate(imgs):
                ax = axes[row, col]
                arr = img[0].clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy()[64:192, 64:192]
                ax.imshow(arr)
                psnr_v = float(compute_psnr(img, hr).item())
                title = f"{col_titles[col]}\n{tag} ({it['id']}): {psnr_v:.2f} dB" if col > 0 else f"{col_titles[col]}\n{tag} ({it['id']})"
                ax.set_title(title, fontsize=8)
                ax.axis("off")

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def run_eval_arm(arm: str, run_dir: Path, data_root: Path, device: torch.device, n_boot: int = 2000) -> None:
    torch.set_num_threads(4)
    locks: dict[str, dict[str, np.ndarray]] = {}
    band_masks_map: dict[str, np.ndarray] = {}
    for mname in ("edsr_x4", "swinir_x4"):
        verify_prediction_lock(run_dir / "lock" / mname)
        npz = np.load(run_dir / "lock" / mname / "locked_predictions.npz")
        locks[mname] = {k: npz[k] for k in ALL_PREDICTORS}
        band_masks_map[mname] = npz["band_masks"]

    ds = load_eval_only_datasets(data_root, hr_crop=256)
    lpips_fn = lpips.LPIPS(net="vgg").to(device).eval().requires_grad_(False)
    lpips_alex_fn = lpips.LPIPS(net="alex").to(device).eval().requires_grad_(False)

    report: dict[str, Any] = {"arm": arm, "datasets": {}, "cross_arch_diff": {}, "trajectories": {}}

    for ds_name in ("div2k_val", "urban100"):
        eval_ds = ds[ds_name]
        ds_res: dict[str, Any] = {}
        traj_map: dict[str, list[dict[str, Any]]] = {}
        final_evals: dict[str, Any] = {}
        final_excess: dict[str, Any] = {}

        for mname in ("edsr_x4", "swinir_x4"):
            traj_list = []
            for step in SAVE_STEPS:
                m0 = _load_ckpt_model(mname, run_dir / f"conflict_finetune/{mname}/w0/step_{step}.pt", device)
                mw = _load_ckpt_model(mname, run_dir / f"conflict_finetune/{mname}/{arm}/step_{step}.pt", device)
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
                    n_boot=n_boot if step == 1500 else 200,
                )
                traj_list.append({
                    "step": step,
                    "quality": ev["quality"],
                    "E_b_mean": ev["bands"]["E_b_mean"],
                    "M1_prec50": ev["predictors"]["M1_R_prod"]["mean_spec_prec_at_k"],
                    "M2_adam_prec50": ev["predictors"]["M2_D_step_adam"]["mean_spec_prec_at_k"],
                    "M2_adam_rho_C": ev["predictors"]["M2_D_step_adam"]["img_rho_C_mean"],
                })
                if step == 1500:
                    final_evals[mname] = ev
                    final_excess[mname] = _evaluate_excess_2d_peaks(
                        locks[mname], xw, hr, border_trim=16, top_k=50, n_boot=n_boot
                    )

            traj_map[mname] = traj_list
            ev_json = {k: v for k, v in final_evals[mname].items() if k != "spectra_2d"}
            ev_json["excess_2d_peaks"] = {
                "scores": final_excess[mname]["scores"],
                "bootstrap_vs_baselines": final_excess[mname]["bootstrap_vs_baselines"],
            }
            ds_res[mname] = ev_json

        # Cross-arch diff
        bm = band_masks_map["edsr_x4"]
        diff_actual_c = np.array(final_evals["swinir_x4"]["bands"]["C_b_mean"]) - np.array(
            final_evals["edsr_x4"]["bands"]["C_b_mean"]
        )
        diff_actual_e = np.array(final_evals["swinir_x4"]["bands"]["E_b_mean"]) - np.array(
            final_evals["edsr_x4"]["bands"]["E_b_mean"]
        )
        diff_scores = {}
        for pk in ALL_PREDICTORS:
            sw_r = radial_band_means(locks["swinir_x4"][pk], bm)
            ed_r = radial_band_means(locks["edsr_x4"][pk], bm)
            sw_r /= max(sw_r.sum(), 1e-12)
            ed_r /= max(ed_r.sum(), 1e-12)
            diff_scores[pk] = {
                "radial_diff_spearman_C": safe_spearman(sw_r - ed_r, diff_actual_c),
                "radial_diff_spearman_E": safe_spearman(sw_r - ed_r, diff_actual_e),
            }

        report["datasets"][ds_name] = ds_res
        report["cross_arch_diff"][ds_name] = diff_scores
        report["trajectories"][ds_name] = traj_map

        if ds_name == "div2k_val":
            _plot_conflict_unblinding(
                run_dir / "eval" / f"gate1_conflict_unblinding_{arm}.png",
                locks,
                final_evals,
                final_excess,
                arm,
            )
        if ds_name == "urban100":
            _plot_conflict_crops(
                run_dir / "eval" / f"gate1_conflict_visual_crops_{arm}.png",
                run_dir,
                eval_ds,
                device,
                arm,
            )

    out_p = run_dir / "eval" / f"gate1_conflict_report_{arm}.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2))
    print(f"Saved conflict report: {out_p}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["train", "eval"], required=True)
    parser.add_argument("--model", choices=["edsr_x4", "swinir_x4"], default="edsr_x4")
    parser.add_argument("--arm", choices=["w0", "r30", "pure_lpips"], required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    if args.phase == "train":
        run_train_arm(args.model, args.arm, args.run_dir, args.data_root, device)
    else:
        run_eval_arm(args.arm, args.run_dir, args.data_root, device)


if __name__ == "__main__":
    main()
