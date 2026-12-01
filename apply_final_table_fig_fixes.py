#!/usr/bin/env python3
"""Final Minor Revision Artifact Builder:
Regenerates Fig 1 (Pre-Fine-Tuning header), master_ledger.json, and all 8 LaTeX tables
with F1-F4, R6 (Table 4 paired CIs), F2 (n=8 restored + exact point-estimate diff), and
separated Table 7A/7B/7C.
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


def _fmt_iso(val: float | None, prec: int = 3) -> str:
    if val is None:
        return "N/A$^{\\ddagger}$"
    return f"{val:+.{prec}f}"


def _render_fig1_updated(ledger: dict[str, Any], device: torch.device) -> None:
    ds = load_eval_only_datasets(DEFAULT_DATA_ROOT, hr_crop=256)["div2k_val"]
    ckpt_map = {
        ("edsr_x4", "w0"): RUNS / "gate1_blind_test/conflict_finetune/edsr_x4/w0/step_1500.pt",
        ("edsr_x4", "lpips_vgg"): RUNS / "gate1_blind_test/conflict_finetune/edsr_x4/pure_lpips/step_1500.pt",
        ("edsr_x4", "deeplabv3_r50"): RUNS / "proxy2_deeplab/finetune/edsr_x4/pure_seg/step_1500.pt",
        ("swinir_x4", "w0"): RUNS / "gate1_blind_test/conflict_finetune/swinir_x4/w0/step_1500.pt",
        ("swinir_x4", "lpips_vgg"): RUNS / "gate1_blind_test/conflict_finetune/swinir_x4/pure_lpips/step_1500.pt",
        ("swinir_x4", "deeplabv3_r50"): RUNS / "proxy2_deeplab/finetune/swinir_x4/pure_seg/step_1500.pt",
        ("rrdbnet_x4", "w0"): RUNS / "arch3_rrdbnet/finetune/w0/step_1500.pt",
        ("rrdbnet_x4", "lpips_vgg"): RUNS / "arch3_rrdbnet/finetune/lpips_pure/step_1500.pt",
        ("rrdbnet_x4", "deeplabv3_r50"): RUNS / "arch3_rrdbnet/finetune/seg_pure/step_1500.pt",
    }

    s_xhr_mean = None
    x0_cache: dict[str, torch.Tensor] = {}
    for arch in ARCHS:
        m0 = _load_ckpt_model(arch, ckpt_map[(arch, "w0")], device)
        _, hr, x0 = _infer_dataset(m0, ds, device)
        x0_cache[arch] = x0
        if s_xhr_mean is None:
            s_xhr_mean = compute_windowed_power_spectrum(hr, border_trim=16, window="hann").numpy().mean(axis=0)
        del m0; torch.cuda.empty_cache()
    assert s_xhr_mean is not None

    rows_spec = [
        ("edsr_x4", "lpips_vgg"), ("swinir_x4", "lpips_vgg"), ("rrdbnet_x4", "lpips_vgg"),
        ("edsr_x4", "deeplabv3_r50"), ("swinir_x4", "deeplabv3_r50"), ("rrdbnet_x4", "deeplabv3_r50"),
    ]
    fig, axes = plt.subplots(6, 4, figsize=(11.6, 14.8))
    col_titles = [
        "Frozen B3: Proxy-Only\n($P_\\Phi$)",
        "Frozen M2-Adam\n($D_{\\mathrm{step}}^{\\mathrm{Adam}}$, Pre-Fine-Tuning)",
        "Actual Shift $\\Delta$\n$|\\mathcal{F}(x_w - x_0)|^2$",
        "Positive Spectral Excess vs HR\n$\\max(0,\\log(S_{x_w}/S_{\\mathrm{HR}}))$",
    ]
    for r_idx, (arch, proxy) in enumerate(rows_spec):
        npz = np.load(LOCK_PATHS[(arch, proxy)] / "locked_predictions.npz")
        b3 = deradialize_spectrum(torch.from_numpy(npz["B3_P_phi"])).numpy()
        m2 = deradialize_spectrum(torch.from_numpy(npz["M2_D_step_adam"])).numpy()
        mw = _load_ckpt_model(arch, ckpt_map[(arch, proxy)], device)
        xw = _infer_dataset(mw, ds, device)[2]
        del mw; torch.cuda.empty_cache()

        s_delta = compute_windowed_power_spectrum(xw - x0_cache[arch], border_trim=16, window="hann").numpy().mean(axis=0)
        s_xw = compute_windowed_power_spectrum(xw, border_trim=16, window="hann").numpy().mean(axis=0)
        delta_d = deradialize_spectrum(torch.from_numpy(s_delta)).numpy()
        ex_d = deradialize_spectrum(torch.from_numpy(np.maximum(0.0, np.log((s_xw + 1e-12) / (s_xhr_mean + 1e-12))))).numpy()

        cell = ledger["matrix_3x2"][proxy]["pure"]["div2k_val"][arch]
        panels = [
            (np.log10(b3 + 1e-6), f"dP@50={cell['predictors']['B3_P_phi']['dP50_mean']:.2f}"),
            (np.log10(m2 + 1e-6), f"dP@50={cell['predictors']['M2_D_step_adam']['dP50_mean']:.2f} | exP@50={cell['predictors']['M2_D_step_adam']['exP50_mean']:.2f}"),
            (np.log10(delta_d + 1e-6), f"M2-SGD dP@50={cell['predictors']['M2_D_step_sgd']['dP50_mean']:.2f}"),
            (np.log10(ex_d + 1e-6), f"ΔPSNR={cell['quality']['delta_psnr']:.2f} dB"),
        ]
        for c_idx, (arr, badge) in enumerate(panels):
            ax = axes[r_idx, c_idx]
            vmin, vmax = np.quantile(arr, [0.02, 0.985])
            ax.imshow(arr, cmap="inferno", vmin=vmin, vmax=vmax)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True); sp.set_linewidth(0.6); sp.set_edgecolor("#444444")
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontsize=9.0, fontweight="bold", pad=6)
            if c_idx == 0:
                ax.set_ylabel(f"{ARCH_SHORT[arch]}\n+ {PROXY_LABELS[proxy]}", fontsize=8.8, fontweight="bold", labelpad=6)
            ax.text(0.03, 0.04, badge, transform=ax.transAxes, fontsize=7.3, color="white",
                    bbox={"facecolor": "black", "alpha": 0.62, "pad": 1.8, "edgecolor": "none"})

    fig.subplots_adjust(wspace=0.07, hspace=0.08)
    pos_top = axes[2, 0].get_position(); pos_bot = axes[3, 0].get_position()
    y_mid = 0.5 * (pos_top.y0 + pos_bot.y1)
    fig.add_artist(plt.Line2D([0.08, 0.92], [y_mid, y_mid], color="#222222", lw=1.4, ls="--", transform=fig.transFigure))
    fig.savefig(FIG_DIR / "fig1_3x2_spectral_fingerprints.png", dpi=300)
    fig.savefig(FIG_DIR / "fig1_3x2_spectral_fingerprints.pdf")
    plt.close(fig)
    print("[saved] updated fig1_3x2_spectral_fingerprints.png/.pdf (Pre-Fine-Tuning)", flush=True)


def _update_tables(ledger: dict[str, Any], fmin: dict[str, Any]) -> None:
    # ------------------------------------------------------------------
    # Table 2: Exact sample point-estimate diff + image-level bootstrap 95% CI + restored n=8 row!
    # ------------------------------------------------------------------
    b_all = dict(ledger["cross_proxy_img_bootstrap"])
    b_all["8"] = fmin["n8_img_bootstrap"]
    b32 = b_all["32"]

    lines2 = [
        "% Auto-generated — sample point-estimate diff + image-level paired cluster bootstrap 95% CI + n=8..64",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Cross-proxy differential prediction (\\texttt{DeepLabV3-R50} minus \\texttt{LPIPS-VGG} on the same backbone) at $n=32$ radial bins. Uncertainty is quantified via \\textbf{image-level paired cluster bootstrap} (2,000 resamples of the 100 evaluation images, conditioned on the fixed calibration split and trained checkpoints). Rightmost column reports the \\textbf{observed sample point-estimate difference} ($\\hat{\\rho}_{\\mathrm{Adam}} - \\hat{\\rho}_{\\mathrm{M1}}$) paired with its image-bootstrap 95\\% CI. Proxy-invariant baselines (B1, B2, B4, B5) have identically zero cross-proxy difference (N/A). Bottom panel verifies resolution robustness across $n\\in\\{8,16,32,64\\}$ (at coarse $n=8$, Spearman $\\rho$ quantizes to multiples of $1/42$, widening paired intervals).}",
        "\\label{tab:cross_proxy_diff}",
        "\\small",
        "\\setlength{\\tabcolsep}{4.0pt}",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{ll l cccc cc}",
        "\\toprule",
        "Arch & Regime & Dataset & B3 ($P_\\Phi$) & M1 ($R_{\\mathrm{prod}}$) & M2-SGD & M2-Adam ($n=32$) & M2-Adam Img-Boot 95\\% CI & Sample $\\Delta$(Adam $-$ M1) [95\\% CI] \\\\",
        "\\midrule",
    ]
    cp_cols = ("B3_P_phi", "M1_R_prod", "M2_D_step_sgd", "M2_D_step_adam")
    for arch in ARCHS:
        for reg in ("r30", "pure"):
            for ds, ds_lbl in (("div2k_val", "DIV2K"), ("urban100", "U100")):
                c = b32[reg][ds][arch]
                pt = c["point"]
                best = max(pt[k] for k in cp_cols)
                vals = [f"\\textbf{{{pt[k]:+.3f}}}" if abs(pt[k] - best) < 1e-9 else f"{pt[k]:+.3f}" for k in cp_cols]
                ci = c["M2_adam_boot_ci"]
                dm1 = c["diff_adam_minus_m1_ci"]
                pt_diff = pt["M2_D_step_adam"] - pt["M1_R_prod"]
                lines2.append(
                    f"{ARCH_SHORT[arch]} & {reg} & {ds_lbl} & "
                    + " & ".join(vals)
                    + f" & [{ci[0]:+.2f}, {ci[1]:+.2f}] & {pt_diff:+.3f} [{dm1[0]:+.2f}, {dm1[1]:+.2f}] \\\\"
                )
        if arch != "rrdbnet_x4":
            lines2.append("\\midrule")
    lines2.append("\\midrule")
    lines2.append("\\multicolumn{9}{l}{\\textbf{Resolution Robustness (Sample Mean $\\rho$ \\& Image-Level Paired Bootstrap Across 12 Cells):}} \\\\")
    for n_str in ("8", "16", "32", "64"):
        bn = b_all[n_str]
        means = {
            k: float(np.mean([bn[r][d][a]["point"][k] for r in ("r30", "pure") for d in ("div2k_val", "urban100") for a in ARCHS]))
            for k in cp_cols
        }
        gt0 = sum(int(bn[r][d][a]["M2_adam_ci_gt0"]) for r in ("r30", "pure") for d in ("div2k_val", "urban100") for a in ARCHS)
        bm1 = sum(int(bn[r][d][a]["beats_m1_95ci"]) for r in ("r30", "pure") for d in ("div2k_val", "urban100") for a in ARCHS)
        pt_mdiff = means["M2_D_step_adam"] - means["M1_R_prod"]
        lines2.append(
            f"\\multicolumn{{3}}{{l}}{{Mean $\\rho$ ($n={n_str}$ bins)}} & "
            f"{means['B3_P_phi']:+.3f} & {means['M1_R_prod']:+.3f} & {means['M2_D_step_sgd']:+.3f} & "
            f"\\textbf{{{means['M2_D_step_adam']:+.3f}}} & CI$>0$: {gt0}/12 & beats M1: {bm1}/12 ({pt_mdiff:+.3f}) \\\\"
        )
    lines2 += ["\\bottomrule", "\\end{tabular}%", "}", "\\end{table*}"]
    (TAB_DIR / "tab2_cross_proxy_diff.tex").write_text("\n".join(lines2) + "\n")

    # ------------------------------------------------------------------
    # Table 3: Update caption with full-precision EDSR C4c vs C2_raw note (0.079797 vs 0.079781)
    # ------------------------------------------------------------------
    t3_p = TAB_DIR / "tab3_gate2_iso_gain.tex"
    t3 = t3_p.read_text()
    t3 = t3.replace(
        "hence extrapolation is marked N/A)",
        "hence extrapolation is marked N/A; at full precision EDSR \\texttt{C4c} $r=10$ achieves $0.079797$ vs.\\ \\texttt{C2\\_raw} max $0.079781$, $+1.6\\times 10^{-5}$ above support)",
    )
    t3_p.write_text(t3)

    # Table 8 (tabA1_full_57arms.tex): same full-precision footnote
    t8_p = TAB_DIR / "tabA1_full_57arms.tex"
    t8 = t8_p.read_text()
    t8 = t8.replace(
        "marked N/A).",
        "marked N/A; e.g., EDSR \\texttt{C4c} $r=10$ is $0.079797$ vs.\\ \\texttt{C2\\_raw} $0.079781$).",
    )
    t8_p.write_text(t8)

    # ------------------------------------------------------------------
    # Table 4: Add per-image paired 95% cluster-bootstrap CIs for LRASPP KL % & Entropy!
    # ------------------------------------------------------------------
    sem = ledger["semantic_miou_calib"]
    t4b = fmin["table4_lraspp_bootstrap"]
    lines4 = [
        "% Auto-generated — includes per-image paired 95% cluster-bootstrap CIs for independent LRASPP KL & Entropy",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Cross-evaluator reward hacking audit on all 100 DIV2K-Val images. Because DIV2K lacks ground-truth semantic masks, pixel accuracy and mIoU measure consistency against pseudo-labels from each model's own HR prediction. Independent \\texttt{LRASPP-MobileNetV3} columns include per-image paired 95\\% cluster-bootstrap CIs (2,000 image resamples): mean KL worsens in 5/6 settings with wide heavy-tailed per-image intervals spanning zero, mIoU drops in 5/6 settings, and predictive entropy rises in 6/6 settings (95\\% CI $>0$ on \\texttt{EDSR r30} and \\texttt{RRDBNet pure}).}",
        "\\label{tab:cross_eval_hacking}",
        "\\small",
        "\\setlength{\\tabcolsep}{3.0pt}",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{ll c ccc ccccc}",
        "\\toprule",
        " & & & \\multicolumn{3}{c}{Target: DeepLabV3-R50} & \\multicolumn{5}{c}{Independent: LRASPP-MobileNetV3} \\\\",
        "\\cmidrule(lr){4-6}\\cmidrule(lr){7-11}",
        "Arch & Reg. & $\\Delta$PSNR & KL ($\\downarrow$) & Acc & mIoU & KL ($\\downarrow$) & $\\Delta$KL\\% [95\\% CI] & Acc & mIoU & $\\Delta$Ent [95\\% CI] (HR=0.360) \\\\",
        "\\midrule",
    ]
    for arch in ARCHS:
        dl0 = sem[arch]["w0"]["deeplabv3_r50"]
        lr0 = sem[arch]["w0"]["lraspp_mbv3"]
        for reg in ("r30", "pure"):
            q = ledger["matrix_3x2"]["deeplabv3_r50"][reg]["div2k_val"][arch]["quality"]
            dl = sem[arch][reg]["deeplabv3_r50"]
            lr = sem[arch][reg]["lraspp_mbv3"]
            kb = t4b[arch][reg]["kl_diff_pct"]
            eb = t4b[arch][reg]["ent_diff_abs"]
            esig = "$^*$" if t4b[arch][reg]["ent_sig_gt0"] else ""
            lines4.append(
                f"{ARCH_SHORT[arch]} & {reg} & {q['delta_psnr']:+.2f} & "
                f"{dl0['kl']:.3f}$\\to${dl['kl']:.3f} & {dl0['pixel_acc']:.3f}$\\to${dl['pixel_acc']:.3f} & {dl0['miou']:.3f}$\\to${dl['miou']:.3f} & "
                f"{lr0['kl']:.3f}$\\to${lr['kl']:.3f} & {kb['mean']:+.1f}\\% [{kb['ci_low']:+.1f},{kb['ci_high']:+.1f}] & "
                f"{lr0['pixel_acc']:.3f}$\\to${lr['pixel_acc']:.3f} & {lr0['miou']:.3f}$\\to${lr['miou']:.3f} & "
                f"{eb['mean_diff']:+.3f} [{eb['ci_low']:+.3f},{eb['ci_high']:+.3f}]{esig} \\\\"
            )
    lines4 += ["\\bottomrule", "\\end{tabular}%", "}", "\\end{table*}"]
    (TAB_DIR / "tab4_cross_eval_hacking.tex").write_text("\n".join(lines4) + "\n")

    # ------------------------------------------------------------------
    # Table 7 (tabA4_probe_ablations.tex): Cleanly separated 7A / 7B / 7C + Post-Hoc & w^2 v_Phi note + step-100 note
    # ------------------------------------------------------------------
    p13 = ledger["p13_probe_ablations"]
    pe = p13["edsr_deeplab_precond_ablation"]
    ls = p13["layer_grad_scale_imbalance"]
    tk = p13["topk_and_method_paired_ci"]
    s100 = fmin["edsr_step100_ref"]["edsr_r1_div2k_step2000_target"]

    linesA4 = [
        "% Auto-generated — cleanly separated Table 7A (Post-Hoc Preconditioner), 7B (Layer Imbalance), 7C (Top-K & Paired CIs)",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Diagnostic probe ablations. \\textbf{(A)} \\emph{Post-hoc} preconditioner follow-up on the \\texttt{EDSR+DeepLabV3} failure case (not part of the pre-fine-tuning frozen SHA-256 locks): replacing $v_{\\mathrm{fid}}$ with $v_\\Phi$ or $v_{\\mathrm{total}}=v_{\\mathrm{fid}}+w^2 v_\\Phi$ doubles $\\Delta$ precision at $r=30$ ($0.22\\to 0.48$; $0.26\\to 0.34$ under \\texttt{pure}, still below SGD on $\\Delta$) and exceeds SGD on DIV2K excess ($0.64$ vs.\\ $0.52$). Note that $d_{v_\\Phi}$ and $d_{v_{\\mathrm{total}}}$ yield identical metrics because $w^2 v_\\Phi \\gg v_{\\mathrm{fid}}$ at $r=30$ and \\texttt{pure}, so their unit-normalized directions coincide. \\textbf{(B)} Layer-wise RMS gradient scale imbalance explaining \\texttt{M2-SGD}'s negative collapse on \\texttt{SwinIR}. \\textbf{(C)} Top-$K$ sensitivity ($K\\in\\{25,50,100\\}$, DIV2K \\texttt{pure} $\\Delta$) and direct per-image paired 95\\% cluster-bootstrap CIs of \\texttt{M2-Adam} vs.\\ \\texttt{M1} and \\texttt{M2-SGD}. (For short-trial context on \\texttt{EDSR} $r=1.0$ DIV2K, an empirical step-100 actual shift $S(x_w^{(100)}-x_0^{(100)})$---requiring two 100-step trajectories plus 100-image inference per candidate $w$---achieves $0.88$ mean / $0.77$ per-image Top-50 precision on step-2000 $\\Delta$, vs.\\ $0.56$ / $0.52$ for our $w$-free, 0-step frozen \\texttt{M2-Adam}.)}",
        "\\label{tab:probe_ablations}",
        "\\small",
        "\\setlength{\\tabcolsep}{4.0pt}",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{ll cccc cc}",
        "\\toprule",
        "\\multicolumn{8}{l}{\\textbf{(A) Post-Hoc Preconditioner Ablation on EDSR-x4 + DeepLabV3-R50 (Mean-Spectrum Top-50 $\\Delta$ / Excess):}} \\\\",
        "Dataset & Regime & $d_{\\mathrm{SGD}}$ & $d_{v_{\\mathrm{fid}}}$ (Frozen M2-Adam) & $d_{v_\\Phi}$ (Post-Hoc) & $d_{v_{\\mathrm{total}}}$ (Post-Hoc) & \\multicolumn{2}{c}{---} \\\\",
        "\\midrule",
    ]
    for ds_l, ds_k in (("DIV2K", "div2k_val"), ("Urban100", "urban100")):
        for rg_l in ("r30", "pure"):
            d_row = pe[ds_k][rg_l]
            linesA4.append(
                f"{ds_l} & {rg_l} & "
                f"{d_row['d_sgd']['dP50_mean']:.2f}/{d_row['d_sgd']['exP50_mean']:.2f} & "
                f"{d_row['d_vfid']['dP50_mean']:.2f}/{d_row['d_vfid']['exP50_mean']:.2f} & "
                f"\\textbf{{{d_row['d_vphi']['dP50_mean']:.2f}/{d_row['d_vphi']['exP50_mean']:.2f}}} & "
                f"\\textbf{{{d_row['d_vtotal_r30']['dP50_mean']:.2f}/{d_row['d_vtotal_r30']['exP50_mean']:.2f}}} & "
                f"\\multicolumn{{2}}{{c}}{{---}} \\\\"
            )
    linesA4 += [
        "\\midrule",
        "\\multicolumn{8}{l}{\\textbf{(B) Layer-Wise Gradient RMS Scale Imbalance (Max/Med Layer Ratio; Upsampler/Body Ratio):}} \\\\",
        "Arch & Proxy & Max/Med Layer Ratio & Upsampler/Body Ratio & \\multicolumn{4}{l}{Mechanistic Implication for Unpreconditioned SGD} \\\\",
        "\\midrule",
        f"EDSR-x4 & LPIPS-VGG & {ls['edsr_x4']['lpips_rms_max_over_median']:.1f}$\\times$ & {ls['edsr_x4']['lpips_up_over_body_rms']:.2f}$\\times$ & \\multicolumn{{4}}{{l}}{{Balanced body/tail scales}} \\\\",
        f"EDSR-x4 & DeepLabV3-R50 & {ls['edsr_x4']['seg_rms_max_over_median']:.1f}$\\times$ & {ls['edsr_x4']['seg_up_over_body_rms']:.2f}$\\times$ & \\multicolumn{{4}}{{l}}{{Balanced body/tail scales}} \\\\",
        f"SwinIR-x4 & LPIPS-VGG & \\textbf{{{ls['swinir_x4']['lpips_rms_max_over_median']:.1f}$\\times$}} & \\textbf{{{ls['swinir_x4']['lpips_up_over_body_rms']:.1f}$\\times$}} & \\multicolumn{{4}}{{l}}{{Severe tail dominance without Adam normalization}} \\\\",
        f"SwinIR-x4 & DeepLabV3-R50 & \\textbf{{{ls['swinir_x4']['seg_rms_max_over_median']:.1f}$\\times$}} & \\textbf{{{ls['swinir_x4']['seg_up_over_body_rms']:.1f}$\\times$}} & \\multicolumn{{4}}{{l}}{{Tail gradients overwhelm body semantic shifts in SGD}} \\\\",
        "\\midrule",
        "\\multicolumn{8}{l}{\\textbf{(C) Top-$K$ Sensitivity ($K=25/50/100$, DIV2K \\texttt{pure} $\\Delta$) \\& Direct Per-Image Paired 95\\% CI (M2-Adam vs.\\ M1 / M2-SGD):}} \\\\",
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

    # Sync n8 & table4 CI into master_ledger.json
    ledger["cross_proxy_img_bootstrap"]["8"] = fmin["n8_img_bootstrap"]
    ledger["table4_lraspp_bootstrap"] = fmin["table4_lraspp_bootstrap"]
    ledger["edsr_step100_ref"] = fmin["edsr_step100_ref"]
    (PAPER / "master_ledger.json").write_text(json.dumps(ledger, indent=2))
    print("[saved] updated Table 2, 3, 4, 7A/B/C, 8 and master_ledger.json", flush=True)


def main() -> None:
    torch.set_num_threads(4)
    _setup_pub_style()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ledger = json.loads((PAPER / "master_ledger.json").read_text())
    fmin = json.loads((PAPER / "final_minor_audit.json").read_text())
    _render_fig1_updated(ledger, device)
    _update_tables(ledger, fmin)


if __name__ == "__main__":
    main()
