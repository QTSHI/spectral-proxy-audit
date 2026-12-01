#!/usr/bin/env python3
"""Final Minor Revision Zero-Retraining Computations:
- F1: Exact non-dominated Pareto iso-gain values (incl. 6-decimal EDSR C2 vs C4c r=10).
- F2: Add n=8 image-level cluster bootstrap + verify sample point-estimate diff vs boot CI.
- F4: Audit exact 3-seed per-seed values for EDSR C4c_renorm & Table 7B SwinIR DeepLab columns.
- R6: Per-image paired 95% cluster-bootstrap CIs (2,000 resamples) for Table 4 LRASPP KL & Entropy.
- R1 (bonus): Check existing step_100 -> step_2000 EDSR checkpoints for 1-row appendix reference.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import spearmanr
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from blind_spectral_probe import (  # noqa: E402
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
from sr_data import DEFAULT_DATA_ROOT, load_eval_only_datasets  # noqa: E402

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


def compute_n8_img_bootstrap(device: torch.device, n_boot: int = 2000) -> dict[str, Any]:
    ds_all = load_eval_only_datasets(DEFAULT_DATA_ROOT, hr_crop=256)
    bmasks = make_radial_band_masks(224, 224, n_bands=8).numpy()
    counts = bmasks.sum(axis=(1, 2)).clip(min=1)
    rng = np.random.default_rng(20261201)
    boot_idx = rng.integers(0, 100, size=(n_boot, 100))

    out: dict[str, Any] = {"r30": {"div2k_val": {}, "urban100": {}}, "pure": {"div2k_val": {}, "urban100": {}}}
    for arch in ARCHS:
        locks = {
            p: {k: np.load(LOCK_PATHS[(arch, p)] / "locked_predictions.npz")[k] for k in ("B3_P_phi", "M1_R_prod", "M2_D_step_sgd", "M2_D_step_adam")}
            for p in ("lpips_vgg", "deeplabv3_r50")
        }
        p_diffs = {}
        for pk in ("B3_P_phi", "M1_R_prod", "M2_D_step_sgd", "M2_D_step_adam"):
            ps = radial_band_means(locks["deeplabv3_r50"][pk], bmasks); ps /= max(float(ps.sum()), 1e-12)
            pl = radial_band_means(locks["lpips_vgg"][pk], bmasks); pl /= max(float(pl.sum()), 1e-12)
            p_diffs[pk] = ps - pl

        m0 = _load_ckpt_model(arch, CKPT_MAP[(arch, "w0")], device)
        x0_ds = {ds_n: _infer_dataset(m0, ds_all[ds_n], device)[2] for ds_n in ("div2k_val", "urban100")}
        del m0; torch.cuda.empty_cache()

        rad_map = {}
        for arm in ("lpips_r30", "lpips_pure", "seg_r30", "seg_pure"):
            mw = _load_ckpt_model(arch, CKPT_MAP[(arch, arm)], device)
            for ds_n in ("div2k_val", "urban100"):
                xw = _infer_dataset(mw, ds_all[ds_n], device)[2]
                s_d = compute_windowed_power_spectrum(xw - x0_ds[ds_n], border_trim=16, window="hann").numpy()
                rad_map[(ds_n, arm)] = np.einsum("ihw,nhw->in", s_d, bmasks.astype(np.float64)) / counts[None, :]
            del mw; torch.cuda.empty_cache()

        def _bs_sp(pv: np.ndarray, am: np.ndarray) -> np.ndarray:
            pr = np.argsort(np.argsort(pv)).astype(np.float64); pr -= pr.mean()
            pn = np.linalg.norm(pr)
            ar = np.argsort(np.argsort(am, axis=1), axis=1).astype(np.float64); ar -= ar.mean(axis=1, keepdims=True)
            an = np.linalg.norm(ar, axis=1)
            return (ar @ pr) / np.maximum(an * pn, 1e-12)

        for reg, sa, la in (("r30", "seg_r30", "lpips_r30"), ("pure", "seg_pure", "lpips_pure")):
            for ds_n in ("div2k_val", "urban100"):
                rs, rl = rad_map[(ds_n, sa)], rad_map[(ds_n, la)]
                ms = rs.mean(0); ms /= max(float(ms.sum()), 1e-12)
                ml = rl.mean(0); ml /= max(float(ml.sum()), 1e-12)
                ad = ms - ml
                point = {pk: float(spearmanr(p_diffs[pk], ad).statistic) for pk in p_diffs}

                bs_s = rs[boot_idx].mean(1); bs_s /= np.maximum(bs_s.sum(1, keepdims=True), 1e-12)
                bs_l = rl[boot_idx].mean(1); bs_l /= np.maximum(bs_l.sum(1, keepdims=True), 1e-12)
                bd = bs_s - bs_l
                ra = _bs_sp(p_diffs["M2_D_step_adam"], bd)
                rm = _bs_sp(p_diffs["M1_R_prod"], bd)
                dm = ra - rm
                out[reg][ds_n][arch] = {
                    "point": point,
                    "point_diff_adam_minus_m1": point["M2_D_step_adam"] - point["M1_R_prod"],
                    "M2_adam_boot_ci": [float(np.quantile(ra, 0.025)), float(np.quantile(ra, 0.975))],
                    "M2_adam_ci_gt0": bool(np.quantile(ra, 0.025) > 0.0),
                    "diff_adam_minus_m1_mean": float(dm.mean()),
                    "diff_adam_minus_m1_ci": [float(np.quantile(dm, 0.025)), float(np.quantile(dm, 0.975))],
                    "beats_m1_95ci": bool(np.quantile(dm, 0.025) > 0.0),
                }
    return out


def compute_table4_lraspp_bootstrap(device: torch.device, n_boot: int = 2000) -> dict[str, Any]:
    """Per-image paired 95% cluster-bootstrap CI for independent LRASPP KL & Entropy changes."""
    div2k = load_eval_only_datasets(DEFAULT_DATA_ROOT, hr_crop=256)["div2k_val"]
    seg_in = FrozenSegProxy("lraspp_mbv3", device)
    out: dict[str, Any] = {}

    def _per_img_kl_ent(pred_all: torch.Tensor, hr_all: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        kls, ents = [], []
        with torch.no_grad():
            for i in range(0, len(hr_all), 10):
                pb = pred_all[i : i + 10].to(device)
                hb = hr_all[i : i + 10].to(device)
                lp = seg_in.logits(pb)
                lh = seg_in.logits(hb)
                log_pp = F.log_softmax(lp, dim=1)
                pp = log_pp.exp()
                ph = F.softmax(lh, dim=1)
                log_ph = F.log_softmax(lh, dim=1)
                kls.append((ph * (log_ph - log_pp)).sum(dim=1).mean(dim=(1, 2)).cpu().numpy())
                ents.append((-(pp * log_pp).sum(dim=1)).mean(dim=(1, 2)).cpu().numpy())
        return np.concatenate(kls), np.concatenate(ents)

    for arch in ARCHS:
        m0 = _load_ckpt_model(arch, CKPT_MAP[(arch, "w0")], device)
        _, hr, x0 = _infer_dataset(m0, div2k, device)
        kl0, ent0 = _per_img_kl_ent(x0, hr)
        del m0; torch.cuda.empty_cache()

        out[arch] = {}
        for reg, arm in (("r30", "seg_r30"), ("pure", "seg_pure")):
            mw = _load_ckpt_model(arch, CKPT_MAP[(arch, arm)], device)
            _, _, xw = _infer_dataset(mw, div2k, device)
            klw, entw = _per_img_kl_ent(xw, hr)
            del mw; torch.cuda.empty_cache()

            b_kl = cluster_bootstrap_diff(klw, kl0, n_boot=n_boot, seed=20261201)
            b_ent = cluster_bootstrap_diff(entw, ent0, n_boot=n_boot, seed=20261201)
            out[arch][reg] = {
                "kl_diff_abs": b_kl,
                "kl_diff_pct": {
                    "mean": 100.0 * b_kl["mean_diff"] / float(kl0.mean()),
                    "ci_low": 100.0 * b_kl["ci_low"] / float(kl0.mean()),
                    "ci_high": 100.0 * b_kl["ci_high"] / float(kl0.mean()),
                    "sig_gt0": bool(b_kl["ci_low"] > 0.0),
                    "sig_lt0": bool(b_kl["ci_high"] < 0.0),
                },
                "ent_diff_abs": b_ent,
                "ent_sig_gt0": bool(b_ent["ci_low"] > 0.0),
            }
    return out


def compute_edsr_step100_reference(device: torch.device) -> dict[str, Any]:
    """Optional R1 bonus: check how step-100 actual Delta predicts step-2000 Delta on EDSR r=1.0."""
    p_w0_100 = RUNS / "gate1_blind_test/finetune/edsr_x4/ratio_0.0/step_100.pt"
    p_w1_100 = RUNS / "gate1_blind_test/finetune/edsr_x4/ratio_1.0/step_100.pt"
    p_w0_2k = RUNS / "gate1_blind_test/finetune/edsr_x4/ratio_0.0/step_2000.pt"
    p_w1_2k = RUNS / "gate1_blind_test/finetune/edsr_x4/ratio_1.0/step_2000.pt"
    if not all(p.is_file() for p in (p_w0_100, p_w1_100, p_w0_2k, p_w1_2k)):
        return {"available": False}
    div2k = load_eval_only_datasets(DEFAULT_DATA_ROOT, hr_crop=256)["div2k_val"]
    out = {}
    for tag, p0, p1 in (("step100", p_w0_100, p_w1_100), ("step2000", p_w0_2k, p_w1_2k)):
        m0 = _load_ckpt_model("edsr_x4", p0, device)
        m1 = _load_ckpt_model("edsr_x4", p1, device)
        x0 = _infer_dataset(m0, div2k, device)[2]
        x1 = _infer_dataset(m1, div2k, device)[2]
        sd = compute_windowed_power_spectrum(x1 - x0, border_trim=16, window="hann").numpy()
        out[tag] = {
            "mean_derad": deradialize_spectrum(torch.from_numpy(sd.mean(0))).numpy(),
            "img_derad": [deradialize_spectrum(torch.from_numpy(sd[i])).numpy() for i in range(len(sd))],
        }
        del m0, m1; torch.cuda.empty_cache()

    npz = np.load(LOCK_PATHS[("edsr_x4", "lpips_vgg")] / "locked_predictions.npz")
    m2_derad = deradialize_spectrum(torch.from_numpy(npz["M2_D_step_adam"])).numpy()
    t_mean = out["step2000"]["mean_derad"]
    t_imgs = out["step2000"]["img_derad"]
    s100_mean = out["step100"]["mean_derad"]
    return {
        "available": True,
        "edsr_r1_div2k_step2000_target": {
            "step100_predicts_step2000_dP50_mean": float(topk_peak_metrics(s100_mean, t_mean, k=50)["precision_at_k"]),
            "step100_predicts_step2000_dP50_img": float(np.mean([topk_peak_metrics(s100_mean, d, k=50)["precision_at_k"] for d in t_imgs])),
            "frozen_M2_adam_dP50_mean": float(topk_peak_metrics(m2_derad, t_mean, k=50)["precision_at_k"]),
            "frozen_M2_adam_dP50_img": float(np.mean([topk_peak_metrics(m2_derad, d, k=50)["precision_at_k"] for d in t_imgs])),
        },
    }


def main() -> None:
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Audit F1 & F4 from existing JSONs
    m = json.loads((PAPER / "meta_review_audit.json").read_text())
    s3 = json.loads((PAPER / "stage3_seeds_renorm.json").read_text())

    print("=== F1: EXACT NON-DOMINATED PARETO VALUES (r=10 & r=30) ===")
    for arch in ("edsr_x4", "swinir_x4"):
        arms = m["p01_pareto_envelope"]["models"][arch]["arms"]
        for a in ("C2_raw", "C3_norm_match", "C4a_step_azim", "C4b_ema_azim", "C4c_harmonic_notch"):
            for r in ("10.0", "30.0"):
                if r in arms.get(a, {}):
                    v = arms[a][r]
                    print(f"  {arch:9s} {a:19s} r={r:4s} | gain={v['div2k_proxy_gain_vgg']:.6f} psnr={v['div2k_psnr']:.2f} isoD={v['div2k_pareto_iso_delta_psnr']} | uPer={v['urban_periodic_psnr']:.2f} uIsoD={v['urban_pareto_iso_delta_periodic_psnr']}")

    print("\n=== F4: RAW PER-SEED CHECK FOR EDSR C4c_renorm COMP MSE & TABLE 7B SWINIR DEEPLAB ===")
    print("  EDSR C4c_renorm paired comp_mse_pct:", m["p05_stage3_paired_and_shares"]["edsr_x4"]["paired_vs_c2"]["C4c_renorm"]["comp_mse_pct"])
    print("  EDSR C4c_harmonic_notch paired comp_mse_pct:", m["p05_stage3_paired_and_shares"]["edsr_x4"]["paired_vs_c2"]["C4c_harmonic_notch"]["comp_mse_pct"])
    print("  SwinIR DeepLab Table 7B:", m["p13_probe_ablations"]["topk_and_method_paired_ci"]["swinir_x4"]["deeplabv3_r50"])

    n8_boot = compute_n8_img_bootstrap(device)
    tab4_boot = compute_table4_lraspp_bootstrap(device)
    step100_ref = compute_edsr_step100_reference(device)

    print("\n=== F2: n=8 IMAGE BOOTSTRAP SUMMARY ===")
    pts = [n8_boot[r][d][a]["point"]["M2_D_step_adam"] for r in ("r30", "pure") for d in ("div2k_val", "urban100") for a in ARCHS]
    pms = [n8_boot[r][d][a]["point"]["M1_R_prod"] for r in ("r30", "pure") for d in ("div2k_val", "urban100") for a in ARCHS]
    gt0 = sum(int(n8_boot[r][d][a]["M2_adam_ci_gt0"]) for r in ("r30", "pure") for d in ("div2k_val", "urban100") for a in ARCHS)
    bm1 = sum(int(n8_boot[r][d][a]["beats_m1_95ci"]) for r in ("r30", "pure") for d in ("div2k_val", "urban100") for a in ARCHS)
    print(f"  n=8: M2-Adam mean={np.mean(pts):+.3f}, M1 mean={np.mean(pms):+.3f}, point_diff={np.mean(pts)-np.mean(pms):+.3f}, CI>0={gt0}/12, beats_M1_95CI={bm1}/12")

    print("\n=== R6: TABLE 4 LRASPP PER-IMAGE PAIRED 95% BOOTSTRAP CI ===")
    for arch in ARCHS:
        for reg in ("r30", "pure"):
            c = tab4_boot[arch][reg]
            kp = c["kl_diff_pct"]
            ea = c["ent_diff_abs"]
            print(f"  {arch:10s} {reg:4s} | KL Δ%={kp['mean']:+.1f}% [{kp['ci_low']:+.1f}%, {kp['ci_high']:+.1f}%] sig>0={kp['sig_gt0']} | Ent Δ={ea['mean_diff']:+.3f} [{ea['ci_low']:+.3f}, {ea['ci_high']:+.3f}] sig>0={c['ent_sig_gt0']}")

    print("\n=== R1 BONUS: EDSR step-100 -> step-2000 REFERENCE ===")
    print(" ", step100_ref)

    out_p = PAPER / "final_minor_audit.json"
    out_p.write_text(json.dumps({"n8_img_bootstrap": n8_boot, "table4_lraspp_bootstrap": tab4_boot, "edsr_step100_ref": step100_ref}, indent=2))
    print(f"SAVED {out_p}", flush=True)


if __name__ == "__main__":
    main()
