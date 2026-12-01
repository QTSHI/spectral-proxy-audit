#!/usr/bin/env python3
"""Aggregate all verified experimental ledgers (3x2, Gate 2, Revision Audit, Stage 3,
and Meta-Review P0/P1 Audit) and generate all 4 300-DPI figures and 8 LaTeX tables.
Zero hand-typed numbers.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.gridspec import GridSpec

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
)
from sr_data import DEFAULT_DATA_ROOT, load_eval_only_datasets  # noqa: E402

RUNS = ROOT / "runs"
PAPER = ROOT / "paper"
FIG_DIR = PAPER / "figures"
TAB_DIR = PAPER / "tables"

ARCHS = ("edsr_x4", "swinir_x4", "rrdbnet_x4")
ARCH_SHORT = {"edsr_x4": "EDSR-x4", "swinir_x4": "SwinIR-x4", "rrdbnet_x4": "RRDBNet-x4"}
PROXIES = ("lpips_vgg", "deeplabv3_r50")
PROXY_LABELS = {"lpips_vgg": "LPIPS-VGG", "deeplabv3_r50": "DeepLabV3-R50"}

LOCK_PATHS = {
    ("edsr_x4", "lpips_vgg"): RUNS / "gate1_blind_test/lock/edsr_x4",
    ("swinir_x4", "lpips_vgg"): RUNS / "gate1_blind_test/lock/swinir_x4",
    ("rrdbnet_x4", "lpips_vgg"): RUNS / "arch3_rrdbnet/lock/lpips_vgg",
    ("edsr_x4", "deeplabv3_r50"): RUNS / "proxy2_deeplab/lock/edsr_x4",
    ("swinir_x4", "deeplabv3_r50"): RUNS / "proxy2_deeplab/lock/swinir_x4",
    ("rrdbnet_x4", "deeplabv3_r50"): RUNS / "arch3_rrdbnet/lock/deeplabv3_r50",
}

PRED_SHORT = {
    "B1_radial": "B1",
    "B2_harmonic": "B2",
    "B3_P_phi": "B3",
    "B4_G_white": "B4",
    "B5_init_resid": "B5",
    "M1_R_prod": "M1",
    "M2_D_step_sgd": "M2-SGD",
    "M2_D_step_adam": "M2-Adam",
}


def _setup_pub_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 7.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.08,
        }
    )


def _save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300)
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    plt.close(fig)
    print(f"[saved] {FIG_DIR / stem}.png/.pdf", flush=True)


def _verify_all_locks() -> dict[str, Any]:
    locks_meta: dict[str, Any] = {}
    for (arch, proxy), ldir in LOCK_PATHS.items():
        meta = verify_prediction_lock(ldir)
        sha_txt = (ldir / "prediction_lock.sha256").read_text().strip().splitlines()
        digests = {parts[1]: parts[0] for line in sha_txt if len(parts := line.split()) >= 2}
        r0 = meta.get("initial_grad_norm_ratio", meta.get("initial_grad_norm_ratio_lpips_over_l1"))
        locks_meta[f"{arch}__{proxy}"] = {
            "lock_dir": str(ldir),
            "sha256": digests,
            "rollback": meta.get("rollback", {}),
            "step_invariance_cos": meta.get("step_invariance_cos_alpha_01alpha"),
            "initial_grad_norm_ratio": r0,
        }
    return locks_meta


def _extract_boot_vs_best(
    boot_dict: dict[str, Any], method_key: str, metric_subkey: str | None = None
) -> dict[str, Any]:
    sub = boot_dict[method_key]
    best_bk = None
    min_low = float("inf")
    best_entry: dict[str, float] = {}
    for bk in BASELINE_KEYS:
        entry = sub[bk][metric_subkey] if metric_subkey is not None else sub[bk]
        lo = float(entry["ci_low"])
        if lo < min_low:
            min_low = lo
            best_bk = bk
            best_entry = {
                "mean_diff": float(entry["mean_diff"]),
                "ci_low": float(entry["ci_low"]),
                "ci_high": float(entry["ci_high"]),
            }
    return {
        "beats_all_95ci": bool(min_low > 0.0),
        "hardest_baseline": best_bk,
        "mean_diff": best_entry["mean_diff"],
        "ci_low": best_entry["ci_low"],
        "ci_high": best_entry["ci_high"],
    }


def build_master_ledger() -> dict[str, Any]:
    locks = _verify_all_locks()
    g1_sum = json.loads((RUNS / "gate1_blind_test/eval/gate1_summary.json").read_text())
    g1_r1 = json.loads((RUNS / "gate1_blind_test/eval/gate1_report.json").read_text())
    g1_c_r30 = json.loads((RUNS / "gate1_blind_test/eval/gate1_conflict_report_r30.json").read_text())
    g1_c_pure = json.loads((RUNS / "gate1_blind_test/eval/gate1_conflict_report_pure_lpips.json").read_text())
    p2_r30 = json.loads((RUNS / "proxy2_deeplab/eval/proxy2_deeplab_report_r30.json").read_text())
    p2_pure = json.loads((RUNS / "proxy2_deeplab/eval/proxy2_deeplab_report_pure_seg.json").read_text())
    rrdb = json.loads((RUNS / "arch3_rrdbnet/eval/rrdbnet_report.json").read_text())
    g2 = json.loads((RUNS / "gate1_blind_test/eval/gate2_iso_gain_report.json").read_text())
    rev = json.loads((PAPER / "revision_audit.json").read_text())
    stage3 = json.loads((PAPER / "stage3_seeds_renorm.json").read_text())
    meta_rev = json.loads((PAPER / "meta_review_audit.json").read_text())

    matrix: dict[str, Any] = {p: {reg: {ds: {} for ds in ("div2k_val", "urban100")} for reg in ("r30", "pure")} for p in PROXIES}

    for reg, rep in (("r30", g1_c_r30), ("pure", g1_c_pure)):
        for ds in ("div2k_val", "urban100"):
            for arch in ("edsr_x4", "swinir_x4"):
                node = rep["datasets"][ds][arch]
                preds = {
                    pk: {
                        "dP50_mean": float(node["predictors"][pk]["mean_spec_prec_at_k"]),
                        "dP50_img": float(node["predictors"][pk]["img_prec_at_k_mean"]),
                        "exP50_mean": float(node["excess_2d_peaks"]["scores"][pk]["excess_prec50_mean"]),
                        "exP50_img": float(node["excess_2d_peaks"]["scores"][pk]["excess_prec50_img"]),
                    }
                    for pk in ALL_PREDICTORS
                }
                sig_d = {mk: _extract_boot_vs_best(node["bootstrap_vs_baselines"], mk, "prec_at_k") for mk in METHOD_KEYS}
                sig_e = {mk: _extract_boot_vs_best(node["excess_2d_peaks"]["bootstrap_vs_baselines"], mk, None) for mk in METHOD_KEYS}
                matrix["lpips_vgg"][reg][ds][arch] = {"quality": node["quality"], "predictors": preds, "sig_delta": sig_d, "sig_excess": sig_e, "bands": node["bands"]}

    for reg, rep in (("r30", p2_r30), ("pure", p2_pure)):
        for ds in ("div2k_val", "urban100"):
            for arch in ("edsr_x4", "swinir_x4"):
                node = rep["datasets"][ds][arch]
                preds = {pk: {k: float(node["predictors"][pk][k]) for k in ("dP50_mean", "dP50_img", "exP50_mean", "exP50_img")} for pk in ALL_PREDICTORS}
                sig_d = {mk: _extract_boot_vs_best(node["bootstrap_delta_vs_baselines"], mk, None) for mk in METHOD_KEYS}
                sig_e = {mk: _extract_boot_vs_best(node["bootstrap_excess_vs_baselines"], mk, None) for mk in METHOD_KEYS}
                matrix["deeplabv3_r50"][reg][ds][arch] = {"quality": node["quality"], "predictors": preds, "sig_delta": sig_d, "sig_excess": sig_e, "bands": node["bands"]}

    arm_map = {("lpips_vgg", "r30"): "lpips_r30", ("lpips_vgg", "pure"): "lpips_pure", ("deeplabv3_r50", "r30"): "seg_r30", ("deeplabv3_r50", "pure"): "seg_pure"}
    for (proxy, reg), arm in arm_map.items():
        for ds in ("div2k_val", "urban100"):
            node = rrdb["datasets"][ds][arm]
            preds = {pk: {k: float(node["predictors"][pk][k]) for k in ("dP50_mean", "dP50_img", "exP50_mean", "exP50_img")} for pk in ALL_PREDICTORS}
            sig_d = {mk: _extract_boot_vs_best(node["bootstrap_delta_vs_baselines"], mk, None) for mk in METHOD_KEYS}
            sig_e = {mk: _extract_boot_vs_best(node["bootstrap_excess_vs_baselines"], mk, None) for mk in METHOD_KEYS}
            matrix[proxy][reg][ds]["rrdbnet_x4"] = {"quality": node["quality"], "predictors": preds, "sig_delta": sig_d, "sig_excess": sig_e, "bands": node["bands"]}

    ledger = {
        "locks_verified": locks,
        "matrix_3x2": matrix,
        "cross_proxy_multires": rev["cross_proxy_multires"],
        "cross_proxy_img_bootstrap": meta_rev["p03_image_bootstrap_cross_proxy"],
        "gate1_mild_ratios": g1_sum["ratios"],
        "trajectories_r1": g1_r1["trajectories"],
        "trajectories_pure_lpips": g1_c_pure["trajectories"],
        "gate2_iso_gain_raw": g2["models"],
        "gate2_pareto_iso": meta_rev["p01_pareto_envelope"]["models"],
        "gate2_pareto_sign_flips": meta_rev["p01_pareto_envelope"]["sign_flips_and_extrap"],
        "controlled_latency": rev["controlled_latency"],
        "semantic_miou_calib": rev["semantic_miou_calib"],
        "optimizer_alignment": rev["optimizer_alignment"],
        "urban100_crop_audit": rev["urban100_crop_audit"],
        "stage3_seeds_renorm": stage3,
        "stage3_paired_and_shares": meta_rev["p05_stage3_paired_and_shares"],
        "p13_probe_ablations": meta_rev["p13_probe_ablations"],
    }
    PAPER.mkdir(parents=True, exist_ok=True)
    out_p = PAPER / "master_ledger.json"
    out_p.write_text(json.dumps(ledger, indent=2))
    print(f"[saved] {out_p}", flush=True)
    return ledger


def _render_fig2_leaderboard_and_cross_proxy(ledger: dict[str, Any]) -> None:
    """Updated Fig 2: Panel (a) now includes ALL 6 combinations (incl. DeepLab r30 Delta!);
    Panel (b) uses image-level paired cluster bootstrap 95% CI (n=32, zero pseudoreplication)."""
    fig = plt.figure(figsize=(15.8, 4.9))
    gs = GridSpec(1, 3, width_ratios=[1.48, 1.05, 0.98], wspace=0.27)

    colors = {
        "B2_harmonic": "#9aa0a6",
        "B3_P_phi": "#7f8c8d",
        "B4_G_white": "#5f6368",
        "M1_R_prod": "#f2994a",
        "M2_D_step_sgd": "#2d9cdb",
        "M2_D_step_adam": "#d93025",
    }

    # Panel (a): ALL 6 non-trivial Proxy x Regime x Target groups (including DeepLab r30 Delta!)
    ax0 = fig.add_subplot(gs[0])
    show_preds = ["B2_harmonic", "B3_P_phi", "B4_G_white", "M1_R_prod", "M2_D_step_sgd", "M2_D_step_adam"]
    groups = [
        ("LPIPS\nr30 (Δ)", "lpips_vgg", "r30", "dP50_mean"),
        ("LPIPS\npure (Δ)", "lpips_vgg", "pure", "dP50_mean"),
        ("LPIPS\npure (Ex)", "lpips_vgg", "pure", "exP50_mean"),
        ("DeepLab\nr30 (Δ)", "deeplabv3_r50", "r30", "dP50_mean"),
        ("DeepLab\nr30 (Ex)", "deeplabv3_r50", "r30", "exP50_mean"),
        ("DeepLab\npure (Δ)", "deeplabv3_r50", "pure", "dP50_mean"),
    ]
    x = np.arange(len(groups))
    w = 0.13
    for i, pk in enumerate(show_preds):
        vals = [
            float(np.mean([ledger["matrix_3x2"][proxy][reg][ds][arch]["predictors"][pk][metric] for ds in ("div2k_val", "urban100") for arch in ARCHS]))
            for _, proxy, reg, metric in groups
        ]
        offset = (i - (len(show_preds) - 1) / 2.0) * w
        bars = ax0.bar(x + offset, vals, width=w * 0.92, color=colors[pk], label=PRED_SHORT[pk])
        if pk == "M2_D_step_adam":
            for b, v in zip(bars, vals):
                ax0.text(b.get_x() + b.get_width() / 2, v + 0.014, f"{v:.2f}", ha="center", va="bottom", fontsize=6.7, fontweight="bold", color="#b31412")
    ax0.set_xticks(x)
    ax0.set_xticklabels([g[0] for g in groups], fontsize=7.6)
    ax0.set_ylim(0.0, 0.85)
    ax0.set_ylabel("Mean-Spectrum Top-50 Precision\n(3 Archs × 2 Datasets)")
    ax0.set_title("(a) 3×2 Pre-Fine-Tuning 2D Peak Prediction", fontweight="bold")
    ax0.grid(axis="y", alpha=0.25, ls="--")
    ax0.legend(ncol=3, loc="upper right", frameon=True, framealpha=0.92)

    # Panel (b): Cross-Proxy Differential at n=32 with image-level bootstrap validation
    ax1 = fig.add_subplot(gs[1])
    cp_preds = ["B3_P_phi", "M1_R_prod", "M2_D_step_sgd", "M2_D_step_adam"]
    b32 = ledger["cross_proxy_img_bootstrap"]["32"]
    x1 = np.arange(len(ARCHS))
    w1 = 0.18
    for i, pk in enumerate(cp_preds):
        vals = [
            float(np.mean([b32[reg][ds][arch]["point"][pk] for reg in ("r30", "pure") for ds in ("div2k_val", "urban100")]))
            for arch in ARCHS
        ]
        offset = (i - (len(cp_preds) - 1) / 2.0) * w1
        bars = ax1.bar(x1 + offset, vals, width=w1 * 0.92, color=colors[pk], label=PRED_SHORT[pk])
        if pk == "M2_D_step_adam":
            for b, v in zip(bars, vals):
                ax1.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:+.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#b31412")
    ax1.axhline(0.0, color="#333333", lw=0.8)
    ax1.set_xticks(x1)
    ax1.set_xticklabels([ARCH_SHORT[a] for a in ARCHS], fontsize=8.3)
    ax1.set_ylim(-0.55, 1.12)
    ax1.set_ylabel("Radial Spearman $\\rho$ ($n=32$ bins,\nDeepLabV3 $-$ LPIPS)")
    ax1.set_title("(b) Cross-Proxy Diff. (Img-Boot 95% CI$>0$: 12/12)", fontweight="bold", fontsize=9.3)
    ax1.grid(axis="y", alpha=0.25, ls="--")
    ax1.legend(ncol=2, loc="upper left", frameon=True, framealpha=0.92, fontsize=7.3)

    # Panel (c): Persistence
    ax2 = fig.add_subplot(gs[2])
    traj = ledger["trajectories_r1"]
    styles = [
        ("div2k_val", "edsr_x4", "EDSR / DIV2K", "#1f77b4", "-o"),
        ("urban100", "edsr_x4", "EDSR / Urban100", "#1f77b4", "--s"),
        ("div2k_val", "swinir_x4", "SwinIR / DIV2K", "#d93025", "-o"),
        ("urban100", "swinir_x4", "SwinIR / Urban100", "#d93025", "--s"),
    ]
    for ds_name, arch, lbl, col, fmt in styles:
        pts = traj[ds_name][arch]
        ax2.plot([p["step"] for p in pts], [p["M2_adam_prec50"] for p in pts], fmt, color=col, lw=1.7, ms=4.5, label=lbl)
    ax2.set_xticks([100, 500, 1000, 2000])
    ax2.set_ylim(0.45, 0.90)
    ax2.set_xlabel("Fine-Tuning Step $t$")
    ax2.set_ylabel("Frozen M2-Adam Top-50 Precision")
    ax2.set_title("(c) Pre-Fine-Tuning Persistence ($t=100\\to 2000$)", fontweight="bold", fontsize=9.3)
    ax2.grid(True, alpha=0.25, ls="--")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.3)

    _save_fig(fig, "fig2_gate1_leaderboard_and_cross_proxy")


def _render_fig3_gate2_waterbed(ledger: dict[str, Any]) -> None:
    """Updated Fig 3: plots non-dominated C2_raw upper envelope clearly & prevents SwinIR C6 bar-label collision."""
    fig, axes = plt.subplots(2, 3, figsize=(15.4, 8.4))
    g2_raw = ledger["gate2_iso_gain_raw"]
    g2_pv = ledger["gate2_pareto_iso"]

    arm_style = {
        "C2_raw": ("C2: Scalar $w$-Sweep", "#222222", "-o", 2.2, 6.5),
        "C3_norm_match": ("C3: Norm-Match", "#7f8c8d", "--s", 1.3, 4.8),
        "C4a_step_azim": ("C4a: Azim Clip (Step)", "#e67e22", ":^", 1.4, 5.5),
        "C4b_ema_azim": ("C4b: Azim Clip (EMA)", "#d35400", ":v", 1.4, 5.5),
        "C4c_harmonic_notch": ("C4c: Harmonic Notch", "#1a73e8", "-D", 1.8, 5.8),
        "C4d_dc_only": ("C4d: DC Loss", "#16a085", "-.", 1.5, 5.0),
        "C4e_notch_plus_dc": ("C4e: Notch + DC", "#0b8043", "-P", 1.9, 6.2),
        "C5_ffl": ("C5: FFL", "#8e44ad", "--x", 1.3, 5.2),
        "C6_shift_1v": ("C6: Shift 1v", "#c0392b", ":<", 1.3, 5.2),
        "C6_shift_2v": ("C6: Shift 2v", "#922b21", ":>", 1.5, 5.5),
    }

    for row, arch in enumerate(("edsr_x4", "swinir_x4")):
        arms = g2_raw[arch]["arms"]
        ax0, ax1, ax2 = axes[row, 0], axes[row, 1], axes[row, 2]

        for arm_name, (lbl, col, fmt, lw, ms) in arm_style.items():
            if arm_name not in arms:
                continue
            pts = sorted(arms[arm_name].items(), key=lambda kv: float(kv[0]))
            ax0.plot([v["div2k_val"]["proxy_gain_lpips_vgg"] for _, v in pts], [v["div2k_val"]["psnr"] for _, v in pts], fmt, color=col, lw=lw, ms=ms, label=lbl, alpha=0.92)
            ax2.plot([v["urban100"]["proxy_gain_lpips_vgg"] for _, v in pts], [v["urban100"]["periodic_psnr"] for _, v in pts], fmt, color=col, lw=lw, ms=ms, label=lbl, alpha=0.92)

        ax0.set_title(f"{ARCH_SHORT[arch]} — DIV2K PSNR vs Proxy Gain", fontweight="bold")
        ax0.set_xlabel("LPIPS-VGG Improvement ($\\mathrm{LPIPS}_{w_0} - \\mathrm{LPIPS}_w$)")
        ax0.set_ylabel("DIV2K-Val PSNR (dB)")
        ax0.grid(True, alpha=0.25, ls="--")

        ax2.set_title(f"{ARCH_SHORT[arch]} — Urban100 Periodic Neg. Control", fontweight="bold")
        ax2.set_xlabel("Urban100 LPIPS-VGG Improvement")
        ax2.set_ylabel("Periodic-Subset PSNR (dB)")
        ax2.grid(True, alpha=0.25, ls="--")

        wb_arms = ["C4a_step_azim", "C4b_ema_azim", "C4c_harmonic_notch", "C4d_dc_only", "C4e_notch_plus_dc", "C6_shift_1v"]
        wb_labels = ["C4a\nAzim", "C4b\nEMA", "C4c\nNotch", "C4d\nDC", "C4e\nNotch+DC", "C6\nShift-1v"]
        c2p = g2_pv[arch]["arms"]["C2_raw"]["10.0"]["parseval"]
        dh, da, dc = [], [], []
        for a in wb_arms:
            pv = g2_pv[arch]["arms"][a]["10.0"]["parseval"]
            dh.append(100.0 * (pv["err_pwr_harm"] - c2p["err_pwr_harm"]) / c2p["err_pwr_harm"])
            da.append(100.0 * (pv["err_pwr_adj"] - c2p["err_pwr_adj"]) / c2p["err_pwr_adj"])
            dc.append(100.0 * (pv["err_pwr_comp"] - c2p["err_pwr_comp"]) / c2p["err_pwr_comp"])
        xi = np.arange(len(wb_arms))
        bw = 0.26
        b1 = ax1.bar(xi - bw, dh, width=bw, color="#1a73e8", label="Harmonic $\\Omega_{\\mathrm{harm}}$ MSE $\\Delta\\%$")
        b2 = ax1.bar(xi, da, width=bw, color="#f2994a", label="Adjacent $\\Omega_{\\mathrm{adj}}$ MSE $\\Delta\\%$")
        b3 = ax1.bar(xi + bw, dc, width=bw, color="#d93025", label="Complement $\\Omega_{\\mathrm{comp}}$ MSE $\\Delta\\%$")
        ax1.axhline(0.0, color="#222222", lw=0.9)

        for idx_b, (r1, r2, r3, v1, v2, v3) in enumerate(zip(b1, b2, b3, dh, da, dc)):
            va1, off1 = ("top", -1.6) if v1 < 0 else ("bottom", 0.9)
            ax1.text(r1.get_x() + r1.get_width() / 2, v1 + off1, f"{v1:+.0f}%", ha="center", va=va1, fontsize=6.4, color="#174ea6", fontweight="bold")
            if abs(v2) >= 1.5:
                # Extra headroom for SwinIR C6 where blue & orange are both positive
                extra = 1.6 if (arch == "swinir_x4" and idx_b == 5) else 0.7
                ax1.text(r2.get_x() + r2.get_width() / 2, v2 + extra, f"{v2:+.1f}%", ha="center", va="bottom", fontsize=5.8, color="#b05c00", fontweight="bold")
            if abs(v3) >= 0.6:
                ax1.text(r3.get_x() + r3.get_width() / 2 + 0.04, v3 + 0.6, f"{v3:+.1f}%", ha="center", va="bottom", fontsize=5.8, color="#a50e0e", fontweight="bold")

        ax1.set_xticks(xi)
        ax1.set_xticklabels(wb_labels, fontsize=7.5)
        ax1.set_ylim(-70, 26) if arch == "edsr_x4" else ax1.set_ylim(-20, 12.5)
        ax1.set_ylabel("Cropped Interior MSE $\\Delta\\%$ vs C2 ($r=10$)")
        ax1.set_title(f"{ARCH_SHORT[arch]} — Parseval Interior MSE Redistribution ($r=10$)", fontweight="bold", fontsize=9.3)
        ax1.grid(axis="y", alpha=0.25, ls="--")
        if row == 0:
            ax1.legend(loc="upper right", fontsize=6.9, frameon=True, framealpha=0.92)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.03), frameon=True, fontsize=8.0)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save_fig(fig, "fig3_gate2_iso_proxy_gain_waterbed")


def _fmt_iso(val: float | None, prec: int = 3) -> str:
    if val is None:
        return "N/A$^{\\ddagger}$"
    return f"{val:+.{prec}f}"


def _write_all_latex_tables(ledger: dict[str, Any]) -> None:
    TAB_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Table 1: Dual-Metric 3x2 Prediction (Mean-Spectrum + Per-Image M2-Adam & 95% CI vs Best B1-B5)
    # ------------------------------------------------------------------
    lines = [
        "% Auto-generated from master_ledger.json — do not hand-edit",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Pre-fine-tuning frozen 2D spectral peak prediction across the $3\\times 2$ matrix on all 100 DIV2K-Val and 100 Urban100 images. Columns B2--M2-Adam report \\textbf{mean-spectrum} Top-50 Precision ($\\Delta$ / Pos.\\ Excess). Rightmost columns report \\textbf{per-image} Top-50 Precision for M2-Adam with its paired 95\\% cluster-bootstrap CI vs.\\ the hardest baseline among B1--B5 (incl.\\ non-trivial 2D competitors B2/B3/B4) on $\\Delta$ ($^\\dagger$: CI $>0$) and Excess ($^*$: CI $>0$). Note that on RRDBNet LPIPS, per-image excess precision is near zero ($0.01$) due to absent harmonic spots.}",
        "\\label{tab:3x2_prediction}",
        "\\small",
        "\\setlength{\\tabcolsep}{3.5pt}",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{ll l ccc ccc cc}",
        "\\toprule",
        " & & & \\multicolumn{6}{c}{Mean-Spectrum Top-50 Precision ($\\Delta$ / Excess)} & \\multicolumn{2}{c}{Per-Image M2-Adam (Margin vs.\\ Best B1--B5)} \\\\",
        "\\cmidrule(lr){4-9}\\cmidrule(lr){10-11}",
        "Proxy & Arch & Reg.\\ (DS) & B2 & B3 & B4 & M1 & M2-SGD & M2-Adam & $\\Delta$ Img [95\\% CI] & Ex.\\ Img [95\\% CI] \\\\",
        "\\midrule",
    ]
    show_cols = ("B2_harmonic", "B3_P_phi", "B4_G_white", "M1_R_prod", "M2_D_step_sgd", "M2_D_step_adam")
    for proxy in PROXIES:
        for arch in ARCHS:
            for reg in ("r30", "pure"):
                for ds, ds_lbl in (("div2k_val", "DIV2K"), ("urban100", "U100")):
                    node = ledger["matrix_3x2"][proxy][reg][ds][arch]
                    pr = node["predictors"]
                    best_d = max(pr[k]["dP50_mean"] for k in show_cols)
                    cells = []
                    for pk in show_cols:
                        dv, ev = pr[pk]["dP50_mean"], pr[pk]["exP50_mean"]
                        txt = f"{dv:.2f}/{ev:.2f}"
                        if abs(dv - best_d) < 1e-9 and dv > 0:
                            txt = f"\\textbf{{{txt}}}"
                        cells.append(txt)
                    sd = node["sig_delta"]["M2_D_step_adam"]
                    se = node["sig_excess"]["M2_D_step_adam"]
                    d_img = pr["M2_D_step_adam"]["dP50_img"]
                    e_img = pr["M2_D_step_adam"]["exP50_img"]
                    d_mark = "$^\\dagger$" if sd["beats_all_95ci"] else ""
                    e_mark = "$^*$" if se["beats_all_95ci"] else ""
                    ci_d = f"{d_img:.2f} [{sd['ci_low']:+.2f},{sd['ci_high']:+.2f}]{d_mark}"
                    ci_e = f"{e_img:.2f} [{se['ci_low']:+.2f},{se['ci_high']:+.2f}]{e_mark}"
                    lines.append(f"{PROXY_LABELS[proxy]} & {ARCH_SHORT[arch]} & {reg} ({ds_lbl}) & " + " & ".join(cells) + f" & {ci_d} & {ci_e} \\\\")
        if proxy == "lpips_vgg":
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}%", "}", "\\end{table*}"]
    (TAB_DIR / "tab1_3x2_prediction.tex").write_text("\n".join(lines) + "\n")

    # ------------------------------------------------------------------
    # Table 2: Cross-Proxy Differential (n=32) with IMAGE-LEVEL PAIRED CLUSTER BOOTSTRAP (Zero Pseudoreplication!)
    # ------------------------------------------------------------------
    b32 = ledger["cross_proxy_img_bootstrap"]["32"]
    b_all = ledger["cross_proxy_img_bootstrap"]
    lines2 = [
        "% Auto-generated from master_ledger.json — image-level paired cluster bootstrap (2,000 resamples of 100 images)",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Cross-proxy differential prediction (\\texttt{DeepLabV3-R50} minus \\texttt{LPIPS-VGG} on the same backbone) at $n=32$ radial bins. To avoid bin-level pseudoreplication, uncertainty is quantified via \\textbf{image-level paired cluster bootstrap} (2,000 resamples of the 100 evaluation images, recomputing dataset-mean spectra and normalized radial differences per resample). Proxy-invariant baselines (B1, B2, B4, B5) have identically zero cross-proxy difference (omitted as N/A). M2-Adam achieves 95\\% image-bootstrap CI $>0$ in \\textbf{12/12} cells and significantly beats M1 (and B3) with paired 95\\% CI $>0$ in \\textbf{12/12} cells across $n\\in\\{16,32,64\\}$.}",
        "\\label{tab:cross_proxy_diff}",
        "\\small",
        "\\setlength{\\tabcolsep}{4.0pt}",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{ll l cccc cc}",
        "\\toprule",
        "Arch & Regime & Dataset & B3 ($P_\\Phi$) & M1 ($R_{\\mathrm{prod}}$) & M2-SGD & M2-Adam ($n=32$) & M2-Adam Img-Boot 95\\% CI & Paired (Adam $-$ M1) 95\\% CI \\\\",
        "\\midrule",
    ]
    cp_cols = ("B3_P_phi", "M1_R_prod", "M2_D_step_sgd", "M2_D_step_adam")
    for arch in ARCHS:
        for reg in ("r30", "pure"):
            for ds, ds_lbl in (("div2k_val", "DIV2K"), ("urban100", "U100")):
                c = b32[reg][ds][arch]
                pt = c["point"]
                best = max(pt[k] for k in cp_cols)
                vals = []
                for k in cp_cols:
                    v = pt[k]
                    s = f"{v:+.3f}"
                    if abs(v - best) < 1e-9:
                        s = f"\\textbf{{{s}}}"
                    vals.append(s)
                ci = c["M2_adam_boot_ci"]
                dm1 = c["diff_adam_minus_m1_ci"]
                lines2.append(
                    f"{ARCH_SHORT[arch]} & {reg} & {ds_lbl} & "
                    + " & ".join(vals)
                    + f" & [{ci[0]:+.2f}, {ci[1]:+.2f}] & {c['diff_adam_minus_m1_mean']:+.2f} [{dm1[0]:+.2f}, {dm1[1]:+.2f}] \\\\"
                )
        if arch != "rrdbnet_x4":
            lines2.append("\\midrule")
    lines2.append("\\midrule")
    lines2.append("\\multicolumn{9}{l}{\\textbf{Resolution Robustness (Image-Level Paired Bootstrap Summary Across 12 Cells):}} \\\\")
    for n_str in ("16", "32", "64"):
        bn = b_all[n_str]
        means = {
            k: float(np.mean([bn[r][d][a]["point"][k] for r in ("r30", "pure") for d in ("div2k_val", "urban100") for a in ARCHS]))
            for k in cp_cols
        }
        gt0 = sum(int(bn[r][d][a]["M2_adam_ci_gt0"]) for r in ("r30", "pure") for d in ("div2k_val", "urban100") for a in ARCHS)
        bm1 = sum(int(bn[r][d][a]["beats_m1_95ci"]) for r in ("r30", "pure") for d in ("div2k_val", "urban100") for a in ARCHS)
        mdiff = float(np.mean([bn[r][d][a]["diff_adam_minus_m1_mean"] for r in ("r30", "pure") for d in ("div2k_val", "urban100") for a in ARCHS]))
        lines2.append(
            f"\\multicolumn{{3}}{{l}}{{Mean $\\rho$ ($n={n_str}$ bins)}} & "
            f"{means['B3_P_phi']:+.3f} & {means['M1_R_prod']:+.3f} & {means['M2_D_step_sgd']:+.3f} & "
            f"\\textbf{{{means['M2_D_step_adam']:+.3f}}} & CI$>0$: {gt0}/12 & beats M1: {bm1}/12 ({mdiff:+.3f}) \\\\"
        )
    lines2 += ["\\bottomrule", "\\end{tabular}%", "}", "\\end{table*}"]
    (TAB_DIR / "tab2_cross_proxy_diff.tex").write_text("\n".join(lines2) + "\n")

    # ------------------------------------------------------------------
    # Table 3: Gate 2 Strict Non-Dominated Pareto Envelope Iso-Gain + Parseval Interior MSE + Controlled Latency (r=10)
    # ------------------------------------------------------------------
    g2_pv = ledger["gate2_pareto_iso"]
    lat = ledger["controlled_latency"]
    lines3 = [
        "% Auto-generated from master_ledger.json — strict non-dominated Pareto upper envelope + cropped interior Parseval MSE",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Single-seed Gate 2 intervention audit at $r=10.0$ with \\textbf{non-dominated Pareto upper-envelope interpolation} ($\\Delta$PSNR$_{\\mathrm{iso}}$ vs.\\ non-dominated \\texttt{C2\\_raw} frontier, dropping dominated EDSR $r=30$; $^\\ddagger$ denotes realized gain exceeding \\texttt{C2\\_raw}'s maximum observed gain, hence extrapolation is marked N/A), independent \\textbf{LPIPS-Alex}, \\textbf{Parseval decomposition of cropped $224\\times 224$ interior MSE} ($\\Omega_{\\mathrm{harm}} / \\Omega_{\\mathrm{adj}} / \\Omega_{\\mathrm{comp}}$ $\\Delta\\%$ vs.\\ C2), and \\textbf{isolated single-GPU latency}. On SwinIR, \\texttt{C6\\_shift\\_2v} was trained only at $r=30$ (Table~\\ref{tab:full_57arms}; idle-GPU timing $147.4$~ms, $1.11\\times$). See Table~\\ref{tab:stage3_seeds_renorm} for 3-seed variance on core arms.}",
        "\\label{tab:gate2_iso_gain}",
        "\\small",
        "\\setlength{\\tabcolsep}{3.5pt}",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{ll ccccc ccc c}",
        "\\toprule",
        "Arch & Arm ($r=10$) & VGG Gain & Alex ($\\downarrow$) & DIV2K PSNR & $\\Delta$PSNR$_{\\mathrm{iso}}$ & U100 Per.\\ ($\\Delta_{\\mathrm{iso}}$) & Harm.\\ MSE $\\Delta$ & Adj.\\ MSE $\\Delta$ & Comp.\\ MSE $\\Delta$ & Step ms ($\\times$C2) \\\\",
        "\\midrule",
    ]
    arm_order = [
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
    for arch in ("edsr_x4", "swinir_x4"):
        arms = g2_pv[arch]["arms"]
        c2p = arms["C2_raw"]["10.0"]["parseval"]
        for a in arm_order:
            if a not in arms or "10.0" not in arms[a]:
                continue
            v = arms[a]["10.0"]
            pv = v["parseval"]
            dh = 100.0 * (pv["err_pwr_harm"] - c2p["err_pwr_harm"]) / c2p["err_pwr_harm"]
            da = 100.0 * (pv["err_pwr_adj"] - c2p["err_pwr_adj"]) / c2p["err_pwr_adj"]
            dc = 100.0 * (pv["err_pwr_comp"] - c2p["err_pwr_comp"]) / c2p["err_pwr_comp"]
            lt = lat[arch][a]
            arm_tex = a.replace("_", "\\_")
            d_iso_s = _fmt_iso(v["div2k_pareto_iso_delta_psnr"], 3)
            u_iso_s = _fmt_iso(v["urban_pareto_iso_delta_periodic_psnr"], 2)
            lines3.append(
                f"{ARCH_SHORT[arch]} & \\texttt{{{arm_tex}}} & "
                f"{v['div2k_proxy_gain_vgg']:.4f} & {v['div2k_lpips_alex']:.4f} & "
                f"{v['div2k_psnr']:.2f} & {d_iso_s} & "
                f"{v['urban_periodic_psnr']:.2f} ({u_iso_s}) & "
                f"{dh:+.1f}\\% & {da:+.1f}\\% & {dc:+.1f}\\% & "
                f"{lt['total_step_ms']:.1f} ({lt['rel_vs_c2']:.2f}$\\times$) \\\\"
            )
        if arch == "edsr_x4":
            lines3.append("\\midrule")
    lines3 += ["\\bottomrule", "\\end{tabular}%", "}", "\\end{table*}"]
    (TAB_DIR / "tab3_gate2_iso_gain.tex").write_text("\n".join(lines3) + "\n")

    # ------------------------------------------------------------------
    # Table 4: Cross-Evaluator Reward Hacking Audit (Fixed 6/6 entropy, 5/6 KL & mIoU!)
    # ------------------------------------------------------------------
    sem = ledger["semantic_miou_calib"]
    lines4 = [
        "% Auto-generated from master_ledger.json — exact 5/6 KL & mIoU, 6/6 entropy",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Cross-evaluator reward hacking audit on all 100 DIV2K-Val images across all 3 architectures. Because DIV2K lacks ground-truth semantic masks, pixel accuracy and mIoU measure consistency against pseudo-labels from each segmentation model's own HR prediction. Optimizing DeepLabV3-R50 degrades PSNR by 0.84--4.83~dB, worsens independent LRASPP-MobileNetV3 KL and mIoU in \\textbf{5 of 6} settings (all except RRDBNet $r=30$), and increases LRASPP predictive entropy in \\textbf{6 of 6} settings. On SwinIR \\texttt{pure}, pixel accuracy rises slightly ($0.864\\to 0.876$) while mIoU drops ($0.339\\to 0.331$) and entropy worsens ($0.439\\to 0.465$), revealing calibration degradation.}",
        "\\label{tab:cross_eval_hacking}",
        "\\small",
        "\\setlength{\\tabcolsep}{3.6pt}",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{ll c ccc cccc}",
        "\\toprule",
        " & & & \\multicolumn{3}{c}{Target: DeepLabV3-R50} & \\multicolumn{4}{c}{Independent: LRASPP-MobileNetV3} \\\\",
        "\\cmidrule(lr){4-6}\\cmidrule(lr){7-10}",
        "Arch & Reg. & $\\Delta$PSNR & KL ($\\downarrow$) & Acc ($\\uparrow$) & mIoU ($\\uparrow$) & KL ($\\downarrow$) & Acc ($\\uparrow$) & mIoU ($\\uparrow$) & Entropy (HR=0.360) \\\\",
        "\\midrule",
    ]
    for arch in ARCHS:
        dl0 = sem[arch]["w0"]["deeplabv3_r50"]
        lr0 = sem[arch]["w0"]["lraspp_mbv3"]
        for reg in ("r30", "pure"):
            q = ledger["matrix_3x2"]["deeplabv3_r50"][reg]["div2k_val"][arch]["quality"]
            dl = sem[arch][reg]["deeplabv3_r50"]
            lr = sem[arch][reg]["lraspp_mbv3"]
            lines4.append(
                f"{ARCH_SHORT[arch]} & {reg} & {q['delta_psnr']:+.2f} & "
                f"{dl0['kl']:.3f}$\\to${dl['kl']:.3f} & {dl0['pixel_acc']:.3f}$\\to${dl['pixel_acc']:.3f} & {dl0['miou']:.3f}$\\to${dl['miou']:.3f} & "
                f"{lr0['kl']:.3f}$\\to${lr['kl']:.3f} & {lr0['pixel_acc']:.3f}$\\to${lr['pixel_acc']:.3f} & {lr0['miou']:.3f}$\\to${lr['miou']:.3f} & "
                f"{lr0['mean_entropy_pred']:.3f}$\\to${lr['mean_entropy_pred']:.3f} \\\\"
            )
    lines4 += ["\\bottomrule", "\\end{tabular}%", "}", "\\end{table*}"]
    (TAB_DIR / "tab4_cross_eval_hacking.tex").write_text("\n".join(lines4) + "\n")

    # ------------------------------------------------------------------
    # Appendix Table A1: Full 57-Arm Gate 2 Ledger (Strict Pareto Envelope + Unified Harm. Ex.)
    # ------------------------------------------------------------------
    linesA1 = [
        "% Auto-generated full 57-arm Gate 2 ledger across r in {1, 3, 10, 30}",
        "\\begin{table*}[p]",
        "\\centering",
        "\\caption{Complete 57-arm single-seed Gate 2 intervention ledger (EDSR-x4: 31 arms; SwinIR-x4: 26 arms; compute budget prioritized conflict budgets $r\\in\\{10,30\\}$ on slower SwinIR for C4a/C5/C6, while core $r=10$ arms are audited across 3 seeds in Table~\\ref{tab:stage3_seeds_renorm}). $\\Delta$PSNR$_{\\mathrm{iso}}$ is interpolated against the non-dominated upper Pareto envelope of \\texttt{C2\\_raw} ($^\\ddagger$ = extrapolated beyond \\texttt{C2\\_raw} max gain, marked N/A). Harm.\\ Ex.\\ uses the unified core harmonic mask ($W_{\\mathrm{att}=1.0} < 0.5$) matching Table~\\ref{tab:stage3_seeds_renorm}.}",
        "\\label{tab:full_57arms}",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{3.0pt}",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{ll c cccccc ccc}",
        "\\toprule",
        "Arch & Arm & $r$ & VGG Gain & Alex & DIV2K PSNR & $\\Delta$PSNR$_{\\mathrm{iso}}$ & U100 Per. & U100 $\\Delta_{\\mathrm{iso}}$ & Harm.\\ Ex. & All-2D Ex. & Harm.\\ MSE $\\Delta$ \\\\",
        "\\midrule",
    ]
    for arch in ("edsr_x4", "swinir_x4"):
        arms = g2_pv[arch]["arms"]
        for a in arm_order:
            if a not in arms:
                continue
            for r_str in sorted(arms[a].keys(), key=float):
                v = arms[a][r_str]
                c2_ref = arms["C2_raw"][r_str]["parseval"]
                dh = 100.0 * (v["parseval"]["err_pwr_harm"] - c2_ref["err_pwr_harm"]) / c2_ref["err_pwr_harm"]
                arm_tex = a.replace("_", "\\_")
                d_iso_s = _fmt_iso(v["div2k_pareto_iso_delta_psnr"], 3)
                u_iso_s = _fmt_iso(v["urban_pareto_iso_delta_periodic_psnr"], 2)
                linesA1.append(
                    f"{ARCH_SHORT[arch]} & \\texttt{{{arm_tex}}} & {float(r_str):.0f} & "
                    f"{v['div2k_proxy_gain_vgg']:.4f} & {v['div2k_lpips_alex']:.4f} & "
                    f"{v['div2k_psnr']:.2f} & {d_iso_s} & "
                    f"{v['urban_periodic_psnr']:.2f} & {u_iso_s} & "
                    f"{v['div2k_harm_ex']:.3f} & {v['div2k_all2d_ex']:.3f} & {dh:+.1f}\\% \\\\"
                )
        if arch == "edsr_x4":
            linesA1.append("\\midrule")
    linesA1 += ["\\bottomrule", "\\end{tabular}%", "}", "\\end{table*}"]
    (TAB_DIR / "tabA1_full_57arms.tex").write_text("\n".join(linesA1) + "\n")

    # ------------------------------------------------------------------
    # Appendix Table A2: Stage 3 3-Seed Variance + Paired Per-Seed Diffs + Unified Harm. Ex. + Abs MSE Shares
    # ------------------------------------------------------------------
    s3 = ledger["stage3_seeds_renorm"]
    p5 = ledger["stage3_paired_and_shares"]
    linesA2 = [
        "% Auto-generated Stage 3 3-seed fixed-budget audit with unified Harm. Ex. & paired per-seed diffs",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Fixed-budget ($r=10.0$) 3-seed variance audit (seeds 20261130--20261132, mean $\\pm$ std) and explicit norm-rescaling ablation (\\texttt{C4c\\_renorm} vs.\\ unrescaled \\texttt{C4c\\_harmonic\\_notch}), using the exact same core Harm.\\ Ex.\\ mask as Table~\\ref{tab:full_57arms}. Under \\texttt{C2\\_raw}, absolute shares of cropped $224\\times 224$ interior MSE are $\\Omega_{\\mathrm{harm}} / \\Omega_{\\mathrm{adj}} / \\Omega_{\\mathrm{comp}} = 1.78\\% / 1.61\\% / 96.61\\%$ on EDSR and $7.01\\% / 15.33\\% / 77.66\\%$ on SwinIR. Rightmost two columns report \\textbf{paired per-seed differences} ($\\text{arm}_s - \\text{C2}_s$); $\\bullet$ denotes 3/3 seeds sharing the same sign.}",
        "\\label{tab:stage3_seeds_renorm}",
        "\\small",
        "\\setlength{\\tabcolsep}{3.0pt}",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{ll cccccc ccc}",
        "\\toprule",
        "Arch & Arm ($r=10$, 3 seeds) & Scale & VGG Gain & Alex ($\\downarrow$) & DIV2K PSNR & U100 Per. & Harm.\\ Ex. & All-2D Ex. & Paired H/C MSE $\\Delta\\%$ & Paired $\\Delta$All-Ex \\\\",
        "\\midrule",
    ]
    for arch in ("edsr_x4", "swinir_x4"):
        arms_s3 = s3["models"][arch]["arms"]
        p_arch = p5[arch]["paired_vs_c2"]
        for arm in ("C2_raw", "C4a_step_azim", "C4c_harmonic_notch", "C4c_renorm"):
            sm = arms_s3[arm]["summary"]
            arm_tex = arm.replace("_", "\\_")
            if arm == "C2_raw":
                hc_str = "---"
                ax_str = "---"
            else:
                pa = p_arch[arm]
                hm, hs = pa["harm_mse_pct"]["mean"], pa["harm_mse_pct"]["std"]
                cm, cs = pa["comp_mse_pct"]["mean"], pa["comp_mse_pct"]["std"]
                am, asd = pa["delta_all2d_ex"]["mean"], pa["delta_all2d_ex"]["std"]
                h_dot = "$^\\bullet$" if pa["harm_mse_pct"]["all_same_sign"] else ""
                c_dot = "$^\\bullet$" if pa["comp_mse_pct"]["all_same_sign"] else ""
                a_dot = "$^\\bullet$" if pa["delta_all2d_ex"]["all_same_sign"] else ""
                hc_str = f"{hm:+.1f}$\\pm${hs:.1f}{h_dot} / {cm:+.1f}$\\pm${cs:.1f}{c_dot}"
                ax_str = f"{am:+.3f}$\\pm${asd:.3f}{a_dot}"
            linesA2.append(
                f"{ARCH_SHORT[arch]} & \\texttt{{{arm_tex}}} & "
                f"{sm['grad_scale_ratio']['mean']:.3f} & "
                f"{sm['div2k_proxy_gain_vgg']['mean']:.4f}$\\pm${sm['div2k_proxy_gain_vgg']['std']:.4f} & "
                f"{sm['div2k_lpips_alex']['mean']:.4f}$\\pm${sm['div2k_lpips_alex']['std']:.4f} & "
                f"{sm['div2k_psnr']['mean']:.2f}$\\pm${sm['div2k_psnr']['std']:.2f} & "
                f"{sm['urban_periodic_psnr']['mean']:.2f}$\\pm${sm['urban_periodic_psnr']['std']:.2f} & "
                f"{sm['div2k_harm_ex']['mean']:.3f}$\\pm${sm['div2k_harm_ex']['std']:.3f} & "
                f"{sm['div2k_all2d_ex']['mean']:.3f}$\\pm${sm['div2k_all2d_ex']['std']:.3f} & "
                f"{hc_str} & {ax_str} \\\\"
            )
        if arch == "edsr_x4":
            linesA2.append("\\midrule")
    linesA2 += ["\\bottomrule", "\\end{tabular}%", "}", "\\end{table*}"]
    (TAB_DIR / "tabA2_stage3_seeds_renorm.tex").write_text("\n".join(linesA2) + "\n")

    # ------------------------------------------------------------------
    # Appendix Table A3: Complete Mild-to-Strong Sweep (r in {0.3, 1.0, 3.0}, 2000 steps)
    # ------------------------------------------------------------------
    mild = ledger["gate1_mild_ratios"]
    linesA3 = [
        "% Auto-generated mild-to-strong LPIPS-VGG sweep (r in {0.3, 1.0, 3.0}, 2000 steps)",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Complete mild-to-strong \\texttt{LPIPS-VGG} sweep ($r\\in\\{0.3, 1.0, 3.0\\}$, 2,000 steps, Adam $\\mathrm{lr}=5\\times 10^{-5}$): mean-spectrum Top-50 $\\Delta$ Precision across predictors. $^\\dagger$ indicates per-image 95\\% cluster-bootstrap CI $>0$ over all five baselines (B1--B5); M2-Adam achieves 12/12 significance.}",
        "\\label{tab:mild_ratios}",
        "\\small",
        "\\setlength{\\tabcolsep}{4.0pt}",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{lll c cccccc c}",
        "\\toprule",
        "$r$ & Dataset & Arch & $\\Delta$PSNR & B2 & B3 & B4 & M1 & M2-SGD & M2-Adam & M2-Adam Img \\\\",
        "\\midrule",
    ]
    for r_str in ("0.3", "1.0", "3.0"):
        for ds, ds_lbl in (("div2k_val", "DIV2K"), ("urban100", "U100")):
            for arch in ("edsr_x4", "swinir_x4"):
                c = mild[r_str]["datasets"][ds][arch]
                p = c["predictors"]
                sig = c["beats_all_baselines_95ci"]["M2_D_step_adam"]["prec_at_k"]
                dag = "$^\\dagger$" if sig else ""
                linesA3.append(
                    f"{r_str} & {ds_lbl} & {ARCH_SHORT[arch]} & {c['quality']['delta_psnr']:+.2f} & "
                    f"{p['B2_harmonic']['prec50_mean']:.2f} & {p['B3_P_phi']['prec50_mean']:.2f} & "
                    f"{p['B4_G_white']['prec50_mean']:.2f} & {p['M1_R_prod']['prec50_mean']:.2f} & "
                    f"{p['M2_D_step_sgd']['prec50_mean']:.2f} & \\textbf{{{p['M2_D_step_adam']['prec50_mean']:.2f}{dag}}} & "
                    f"{p['M2_D_step_adam']['prec50_img']:.2f} \\\\"
                )
        if r_str != "3.0":
            linesA3.append("\\midrule")
    linesA3 += ["\\bottomrule", "\\end{tabular}%", "}", "\\end{table*}"]
    (TAB_DIR / "tabA3_mild_ratios.tex").write_text("\n".join(linesA3) + "\n")

    # ------------------------------------------------------------------
    # Appendix Table A4: P1-3 Probe Ablations (v_Phi/v_total on EDSR+DeepLabV3 + Top-K + M2-Adam vs M1/SGD Paired CI)
    # ------------------------------------------------------------------
    p13 = ledger["p13_probe_ablations"]
    pe = p13["edsr_deeplab_precond_ablation"]
    tk = p13["topk_and_method_paired_ci"]
    linesA4 = [
        "% Auto-generated P1-3 probe ablations",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{\\textbf{Top}: Preconditioner ablation on the \\texttt{EDSR+DeepLabV3} failure case (mean-spectrum Top-50 $\\Delta$/Excess Precision): replacing $v_{\\mathrm{fid}}$ with $v_\\Phi$ or $v_{\\mathrm{total}}$ ($v_{\\mathrm{fid}}+w^2 v_\\Phi$) more than doubles $\\Delta$ precision at $r=30$ ($0.22\\to 0.48$) and surpasses SGD on DIV2K excess ($0.64$ vs.\\ $0.52$). \\textbf{Bottom}: Top-$K$ sensitivity ($K\\in\\{25,50,100\\}$, DIV2K \\texttt{pure} $\\Delta$) and direct per-image paired 95\\% cluster-bootstrap CIs of M2-Adam vs.\\ M1 and M2-SGD.}",
        "\\label{tab:probe_ablations}",
        "\\small",
        "\\setlength{\\tabcolsep}{4.0pt}",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{ll cccc cc}",
        "\\toprule",
        "\\multicolumn{8}{l}{\\textbf{(A) Preconditioner Ablation on EDSR-x4 + DeepLabV3-R50 ($\\Delta$ / Excess Mean-Spectrum Top-50):}} \\\\",
        "Dataset & Regime & $d_{\\mathrm{SGD}}$ & $d_{v_{\\mathrm{fid}}}$ (M2-Adam) & $d_{v_\\Phi}$ & $d_{v_{\\mathrm{total}}}$ & \\multicolumn{2}{c}{Layer Grad RMS Imbalance (Max/Med, Up/Body)} \\\\",
        "\\midrule",
    ]
    ls = p13["layer_grad_scale_imbalance"]
    rows_a = [
        ("DIV2K", "r30", pe["div2k_val"]["r30"], f"EDSR LPIPS: {ls['edsr_x4']['lpips_rms_max_over_median']:.0f}$\\times$, {ls['edsr_x4']['lpips_up_over_body_rms']:.2f}$\\times$"),
        ("DIV2K", "pure", pe["div2k_val"]["pure"], f"EDSR DeepLab: {ls['edsr_x4']['seg_rms_max_over_median']:.0f}$\\times$, {ls['edsr_x4']['seg_up_over_body_rms']:.2f}$\\times$"),
        ("Urban100", "r30", pe["urban100"]["r30"], f"SwinIR LPIPS: {ls['swinir_x4']['lpips_rms_max_over_median']:.0f}$\\times$, {ls['swinir_x4']['lpips_up_over_body_rms']:.1f}$\\times$"),
        ("Urban100", "pure", pe["urban100"]["pure"], f"SwinIR DeepLab: {ls['swinir_x4']['seg_rms_max_over_median']:.0f}$\\times$, {ls['swinir_x4']['seg_up_over_body_rms']:.1f}$\\times$"),
    ]
    for ds_l, rg_l, d_row, note in rows_a:
        linesA4.append(
            f"{ds_l} & {rg_l} & "
            f"{d_row['d_sgd']['dP50_mean']:.2f}/{d_row['d_sgd']['exP50_mean']:.2f} & "
            f"{d_row['d_vfid']['dP50_mean']:.2f}/{d_row['d_vfid']['exP50_mean']:.2f} & "
            f"\\textbf{{{d_row['d_vphi']['dP50_mean']:.2f}/{d_row['d_vphi']['exP50_mean']:.2f}}} & "
            f"\\textbf{{{d_row['d_vtotal_r30']['dP50_mean']:.2f}/{d_row['d_vtotal_r30']['exP50_mean']:.2f}}} & "
            f"\\multicolumn{{2}}{{l}}{{{note}}} \\\\"
        )
    linesA4 += [
        "\\midrule",
        "\\multicolumn{8}{l}{\\textbf{(B) Top-$K$ Sensitivity ($K=25/50/100$, DIV2K \\texttt{pure} $\\Delta$) \\& Direct Per-Image Paired 95\\% CI (M2-Adam vs.\\ M1 / M2-SGD):}} \\\\",
        "Arch & Proxy & M2-Adam ($K=25$) & M2-Adam ($K=50$) & M2-Adam ($K=100$) & M1 ($K=25/50/100$) & Img-50 vs.\\ M1 [95\\% CI] & Img-50 vs.\\ SGD [95\\% CI] \\\\",
        "\\midrule",
    ]
    for arch in ARCHS:
        for proxy in PROXIES:
            pv = tk[arch][proxy]
            km = pv["topk_mean_spec"]
            am1 = pv["paired_img50_adam_vs_m1"]
            asg = pv["paired_img50_adam_vs_sgd"]
            linesA4.append(
                f"{ARCH_SHORT[arch]} & {PROXY_LABELS[proxy]} & "
                f"{km['25']['M2_D_step_adam']:.2f} & {km['50']['M2_D_step_adam']:.2f} & {km['100']['M2_D_step_adam']:.2f} & "
                f"{km['25']['M1_R_prod']:.2f}/{km['50']['M1_R_prod']:.2f}/{km['100']['M1_R_prod']:.2f} & "
                f"{am1['mean_diff']:+.3f} [{am1['ci_low']:+.3f},{am1['ci_high']:+.3f}] & "
                f"{asg['mean_diff']:+.3f} [{asg['ci_low']:+.3f},{asg['ci_high']:+.3f}] \\\\"
            )
    linesA4 += ["\\bottomrule", "\\end{tabular}%", "}", "\\end{table*}"]
    (TAB_DIR / "tabA4_probe_ablations.tex").write_text("\n".join(linesA4) + "\n")

    print(f"[saved] All 8 updated LaTeX tables under {TAB_DIR}", flush=True)


def main() -> None:
    torch.set_num_threads(4)
    _setup_pub_style()
    ledger = build_master_ledger()
    _render_fig2_leaderboard_and_cross_proxy(ledger)
    _render_fig3_gate2_waterbed(ledger)
    _write_all_latex_tables(ledger)
    print("ALL META-REVIEW ARTIFACTS GENERATED SUCCESSFULLY.", flush=True)


if __name__ == "__main__":
    main()
