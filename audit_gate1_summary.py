#!/usr/bin/env python3
"""Aggregate Gate 1 reports (r=0.3, 1.0, 3.0), check Urban100 neg-ctrl, and render visual crops."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from blind_spectral_probe import verify_prediction_lock  # noqa: E402
from sr_data import DEFAULT_DATA_ROOT, load_eval_only_datasets  # noqa: E402
from sr_models import build_sr_model, compute_psnr  # noqa: E402


def _load_model(model_name: str, ckpt_path: Path, device: torch.device) -> torch.nn.Module:
    m = build_sr_model(model_name).to(device)
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=True)
    m.load_state_dict(ckpt["state_dict"], strict=True)
    m.eval().requires_grad_(False)
    return m


def render_visual_crops(run_dir: Path, data_root: Path, device: torch.device, ratio: str = "1.0") -> Path:
    ds = load_eval_only_datasets(data_root, hr_crop=256)
    urban = ds["urban100"]
    neg_split = json.loads((run_dir / "lock" / "edsr_x4" / "urban100_neg_ctrl_split.json").read_text())
    per_id = neg_split["periodic_texture_ids"][0]
    smo_id = neg_split["smooth_ids"][0]
    pick_ids = [per_id, smo_id]
    items = [next(it for it in (urban[i] for i in range(len(urban))) if it["id"] == pid) for pid in pick_ids]

    fig, axes = plt.subplots(2, 5, figsize=(15, 6.2), dpi=180)
    col_titles = [
        "GT (256x256)",
        "EDSR w=0",
        f"EDSR r={ratio}",
        "SwinIR w=0",
        f"SwinIR r={ratio}",
    ]

    models = {
        "edsr_0": _load_model("edsr_x4", run_dir / "finetune/edsr_x4/ratio_0.0/step_2000.pt", device),
        "edsr_w": _load_model("edsr_x4", run_dir / f"finetune/edsr_x4/ratio_{ratio}/step_2000.pt", device),
        "swin_0": _load_model("swinir_x4", run_dir / "finetune/swinir_x4/ratio_0.0/step_2000.pt", device),
        "swin_w": _load_model("swinir_x4", run_dir / f"finetune/swinir_x4/ratio_{ratio}/step_2000.pt", device),
    }

    with torch.no_grad():
        for row, it in enumerate(items):
            lr = it["lr"][None].to(device)
            hr = it["hr"][None].to(device)
            imgs = [hr] + [models[k](lr) for k in ("edsr_0", "edsr_w", "swin_0", "swin_w")]
            tag = "Periodic" if row == 0 else "Smooth"
            for col, img in enumerate(imgs):
                ax = axes[row, col]
                arr = img[0].clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy()
                # Zoom into center 128x128 for artifact visibility
                arr_z = arr[64:192, 64:192]
                ax.imshow(arr_z)
                psnr_val = float(compute_psnr(img, hr).item())
                title = f"{col_titles[col]}\n{tag} ({it['id']}): {psnr_val:.2f} dB" if col > 0 else f"{col_titles[col]}\n{tag} ({it['id']})"
                ax.set_title(title, fontsize=8)
                ax.axis("off")

    plt.tight_layout()
    out_png = run_dir / "eval" / "gate1_visual_crops.png"
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


def summarize_reports(run_dir: Path) -> dict[str, Any]:
    for mname in ("edsr_x4", "swinir_x4"):
        verify_prediction_lock(run_dir / "lock" / mname)

    report_files = {
        "0.3": run_dir / "eval" / "gate1_report_r0.3.json",
        "1.0": run_dir / "eval" / "gate1_report.json",
        "3.0": run_dir / "eval" / "gate1_report_r3.0.json",
    }
    summary: dict[str, Any] = {"ratios": {}}
    for r, rp in report_files.items():
        if not rp.is_file():
            continue
        rep = json.loads(rp.read_text())
        r_sum: dict[str, Any] = {"datasets": {}, "cross_arch_diff": rep["cross_arch_diff"]}
        for ds_name in ("div2k_val", "urban100"):
            ds_sum = {}
            for mname in ("edsr_x4", "swinir_x4"):
                ev = rep["datasets"][ds_name][mname]
                # Check which methods beat all 5 baselines on img_rho_C / img_rho_E / prec_at_k (95% CI low > 0)
                boot = ev["bootstrap_vs_baselines"]
                wins = {}
                for mk in ("M1_R_prod", "M2_D_step_sgd", "M2_D_step_adam"):
                    wins[mk] = {
                        metric: all(boot[mk][bk][metric]["ci_low"] > 0.0 for bk in boot[mk])
                        for metric in ("rho_C", "rho_H", "rho_E", "prec_at_k")
                    }
                ds_sum[mname] = {
                    "quality": ev["quality"],
                    "predictors": {
                        k: {
                            "rho_C": v["img_rho_C_mean"],
                            "rho_H": v["img_rho_H_mean"],
                            "rho_E": v["img_rho_E_mean"],
                            "prec50_mean": v["mean_spec_prec_at_k"],
                            "prec50_img": v["img_prec_at_k_mean"],
                        }
                        for k, v in ev["predictors"].items()
                    },
                    "beats_all_baselines_95ci": wins,
                }
            r_sum["datasets"][ds_name] = ds_sum
        summary["ratios"][r] = r_sum

    out_json = run_dir / "eval" / "gate1_summary.json"
    out_json.write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    summary = summarize_reports(args.run_dir)
    vis_path = render_visual_crops(args.run_dir, args.data_root, device, ratio="1.0")
    print(f"Summary saved. Visual crops: {vis_path}")
    print(json.dumps(summary["ratios"].get("1.0", {}), indent=2)[:2000])


if __name__ == "__main__":
    main()
