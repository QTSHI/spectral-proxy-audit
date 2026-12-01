#!/usr/bin/env python3
"""Architecture #3 (RRDBNet-PSNR-x4, Nearest+Conv 4x) across BOTH Proxies (LPIPS & DeepLabV3).

Completes the full 3-Architecture x 2-Proxy pre-registered factorial matrix:
  - EDSR-x4    (ResNet CNN + PixelShuffle 4x)
  - SwinIR-x4  (Window-8 Transformer + PixelShuffle 4x)
  - RRDBNet-x4 (Dense RRDB CNN + Nearest+Conv 4x)
x
  - Proxy #1: LPIPS-VGG (Perceptual, evaluated with LPIPS-Alex & PSNR/SSIM/E_b)
  - Proxy #2: DeepLabV3-ResNet50 (Semantic Seg, evaluated with LRASPP-MobileNetV3 & PSNR/SSIM/E_b)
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
    compute_band_metrics,
    compute_windowed_power_spectrum,
    deradialize_spectrum,
    run_blind_probe,
    save_prediction_lock,
    verify_prediction_lock,
)
from eval_spectral_prediction import (  # noqa: E402
    ALL_PREDICTORS,
    BASELINE_KEYS,
    METHOD_KEYS,
    _infer_dataset,
    _load_ckpt_model,
    cluster_bootstrap_diff,
    compute_ssim_batch,
    radial_band_means,
    safe_spearman,
    topk_peak_metrics,
)
from run_proxy2_deeplab import FrozenSegProxy  # noqa: E402
from sr_data import (  # noqa: E402
    DEFAULT_DATA_ROOT,
    load_eval_only_datasets,
    load_gate1_datasets,
    load_train_only_dataset,
)
from sr_models import compute_psnr, load_pretrained_sr  # noqa: E402


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _grad_ratio(model: nn.Module, batches: list[dict[str, Tensor]], proxy_fn) -> float:
    params = [p for p in model.parameters() if p.requires_grad]
    g_l1 = [torch.zeros_like(p) for p in params]
    g_pr = [torch.zeros_like(p) for p in params]
    n = float(len(batches))
    for b in batches:
        model.zero_grad(set_to_none=True)
        pred = model(b["lr"])
        for acc, g in zip(g_l1, torch.autograd.grad(F.l1_loss(pred, b["hr"]), params)):
            acc.add_(g.detach() / n)
        model.zero_grad(set_to_none=True)
        pred = model(b["lr"])
        for acc, g in zip(g_pr, torch.autograd.grad(proxy_fn(pred, b), params)):
            acc.add_(g.detach() / n)
    n1 = math.sqrt(sum(float(g.double().square().sum().item()) for g in g_l1))
    np_ = math.sqrt(sum(float(g.double().square().sum().item()) for g in g_pr))
    return np_ / max(n1, 1e-12)


def run_lock_phase(out_dir: Path, data_root: Path, device: torch.device) -> None:
    torch.set_num_threads(4)
    ds = load_gate1_datasets(data_root, n_calib=16, hr_crop=256, seed=20261130)

    # 1. Verify pretrained PSNR on DIV2K-Val(10)
    model_eval = load_pretrained_sr("rrdbnet_x4", device, trainable=False)
    psnrs = []
    with torch.no_grad():
        for i in range(10):
            it = ds["div2k_val"][i]
            psnrs.append(float(compute_psnr(model_eval(it["lr"][None].to(device)), it["hr"][None].to(device)).item()))
    mean_psnr = float(np.mean(psnrs))
    print(f"[verify] rrdbnet_x4 pretrained DIV2K-Val(10) PSNR = {mean_psnr:.2f} dB", flush=True)
    assert mean_psnr > 27.5, f"RRDBNet pretrained PSNR too low: {mean_psnr:.2f}"

    calib_batches = []
    for i in range(0, len(ds["calib"]), 4):
        items = [ds["calib"][j] for j in range(i, i + 4)]
        calib_batches.append({
            "lr": torch.stack([it["lr"] for it in items], dim=0).to(device),
            "hr": torch.stack([it["hr"] for it in items], dim=0).to(device),
        })

    lpips_fn = lpips.LPIPS(net="vgg").to(device).eval().requires_grad_(False)
    seg_fn = FrozenSegProxy("deeplabv3_r50", device)

    proxy_specs = [
        ("lpips_vgg", lambda x, b: lpips_fn(2.0 * x - 1.0, 2.0 * b["hr"] - 1.0).mean()),
        ("deeplabv3_r50", lambda x, b: seg_fn.kl_loss(x, b["hr"])),
    ]
    for pname, pfn in proxy_specs:
        model = load_pretrained_sr("rrdbnet_x4", device, trainable=True)
        r0 = _grad_ratio(model, calib_batches, pfn)
        res = run_blind_probe(
            model,
            calib_batches,
            forward_fn=lambda m, b: m(b["lr"]),
            fidelity_loss_fn=lambda x, b: F.l1_loss(x, b["hr"]),
            proxy_loss_fn=pfn,
            get_hr_fn=lambda b: b["hr"],
            alpha=1e-4,
            hutchinson_samples=16,
            border_trim=16,
            window="hann",
            color_mode="rgb_sum",
            n_bands=8,
            strides=(2, 4),
            window_size=None,
            harmonic_sigma=1.5,
            seed=20261130,
        )
        assert res.metadata["rollback"]["max_abs_param_diff"] == 0.0
        assert res.metadata["rollback"]["max_abs_output_diff"] == 0.0
        assert res.metadata["step_invariance_cos_alpha_01alpha"] > 0.99

        lock_dir = out_dir / "lock" / pname
        sha_path = save_prediction_lock(
            lock_dir,
            res,
            extra_meta={
                "model": "rrdbnet_x4",
                "proxy": pname,
                "pretrained_div2k_val10_psnr": mean_psnr,
                "initial_grad_norm_ratio": r0,
                "w_r30": float(30.0 / max(r0, 1e-12)),
                "w_r10": float(10.0 / max(r0, 1e-12)),
            },
        )
        verify_prediction_lock(lock_dir)
        print(f"[locked rrdbnet/{pname}] r0={r0:.4f}, cos={res.metadata['step_invariance_cos_alpha_01alpha']:.6f}", flush=True)
        print(sha_path.read_text().strip(), flush=True)


def run_train_arm(
    arm: str,
    out_dir: Path,
    data_root: Path,
    device: torch.device,
    *,
    steps: int = 1500,
    lr_val: float = 1e-4,
    batch_size: int = 8,
) -> None:
    torch.set_num_threads(4)
    arm_dir = out_dir / "finetune" / arm
    ckpt_p = arm_dir / f"step_{steps}.pt"
    if ckpt_p.is_file():
        print(f"[skip] rrdbnet/{arm} exists", flush=True)
        return

    if arm == "w0":
        l1_w, proxy_kind, proxy_w = 1.0, "none", 0.0
    elif arm == "lpips_r30":
        meta = verify_prediction_lock(out_dir / "lock/lpips_vgg")
        l1_w, proxy_kind, proxy_w = 1.0, "lpips", float(meta["w_r30"])
    elif arm == "lpips_pure":
        verify_prediction_lock(out_dir / "lock/lpips_vgg")
        l1_w, proxy_kind, proxy_w = 0.0, "lpips", 1.0
    elif arm == "seg_r30":
        meta = verify_prediction_lock(out_dir / "lock/deeplabv3_r50")
        l1_w, proxy_kind, proxy_w = 1.0, "seg", float(meta["w_r30"])
    elif arm == "seg_pure":
        verify_prediction_lock(out_dir / "lock/deeplabv3_r50")
        l1_w, proxy_kind, proxy_w = 0.0, "seg", 1.0
    else:
        raise ValueError(f"Unknown arm: {arm!r}")

    _seed_all(20261130)
    train_ds = load_train_only_dataset(data_root, n_calib=16, hr_crop=256, seed=20261130)
    gen = torch.Generator().manual_seed(20261130)
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True, generator=gen)
    loader_iter = iter(loader)

    model = load_pretrained_sr("rrdbnet_x4", device, trainable=True)
    opt = torch.optim.Adam(model.parameters(), lr=lr_val)
    lpips_fn = lpips.LPIPS(net="vgg").to(device).eval().requires_grad_(False) if proxy_kind == "lpips" else None
    seg_fn = FrozenSegProxy("deeplabv3_r50", device) if proxy_kind == "seg" else None

    arm_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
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
        loss = pred.new_zeros(())
        if l1_w > 0.0:
            loss = loss + l1_w * F.l1_loss(pred, hr_gt)
        if proxy_kind == "lpips" and lpips_fn is not None:
            loss = loss + proxy_w * lpips_fn(2.0 * pred - 1.0, 2.0 * hr_gt - 1.0).mean()
        elif proxy_kind == "seg" and seg_fn is not None:
            loss = loss + proxy_w * seg_fn.kl_loss(pred, hr_gt)
        loss.backward()
        opt.step()

    elapsed = time.perf_counter() - t0
    tmp_p = ckpt_p.with_suffix(".pt.tmp")
    torch.save(
        {
            "model": "rrdbnet_x4",
            "arm": arm,
            "l1_w": l1_w,
            "proxy_kind": proxy_kind,
            "proxy_w": proxy_w,
            "steps": steps,
            "elapsed_s": elapsed,
            "state_dict": model.state_dict(),
        },
        tmp_p,
    )
    tmp_p.replace(ckpt_p)
    print(f"[rrdbnet/{arm}] done in {elapsed:.1f}s (loss={float(loss.item()):.4f})", flush=True)


def run_eval_phase(out_dir: Path, data_root: Path, device: torch.device, n_boot: int = 2000) -> None:
    torch.set_num_threads(4)
    locks: dict[str, dict[str, np.ndarray]] = {}
    band_masks = None
    for pname in ("lpips_vgg", "deeplabv3_r50"):
        verify_prediction_lock(out_dir / "lock" / pname)
        npz = np.load(out_dir / "lock" / pname / "locked_predictions.npz")
        locks[pname] = {k: npz[k] for k in ALL_PREDICTORS}
        band_masks = npz["band_masks"]
    assert band_masks is not None

    ds = load_eval_only_datasets(data_root, hr_crop=256)
    lp_vgg = lpips.LPIPS(net="vgg").to(device).eval().requires_grad_(False)
    lp_alex = lpips.LPIPS(net="alex").to(device).eval().requires_grad_(False)
    seg_tr = FrozenSegProxy("deeplabv3_r50", device)
    seg_in = FrozenSegProxy("lraspp_mbv3", device)

    m0 = _load_ckpt_model("rrdbnet_x4", out_dir / "finetune/w0/step_1500.pt", device)
    arm_specs = [
        ("lpips_r30", "lpips_vgg"),
        ("lpips_pure", "lpips_vgg"),
        ("seg_r30", "deeplabv3_r50"),
        ("seg_pure", "deeplabv3_r50"),
    ]
    models = {a: _load_ckpt_model("rrdbnet_x4", out_dir / f"finetune/{a}/step_1500.pt", device) for a, _ in arm_specs}

    report: dict[str, Any] = {"datasets": {}, "cross_proxy_diff": {}}
    vis_cache: dict[str, dict[str, np.ndarray]] = {}

    for ds_name in ("div2k_val", "urban100"):
        eval_ds = ds[ds_name]
        _, hr, x0 = _infer_dataset(m0, eval_ds, device)
        psnr_0 = compute_psnr(x0, hr).numpy()
        ssim_0 = compute_ssim_batch(x0, hr).numpy()
        s_xhr = compute_windowed_power_spectrum(hr, border_trim=16, window="hann").numpy()

        xs_map: dict[str, Tensor] = {}
        s_delta_map: dict[str, np.ndarray] = {}
        ds_res: dict[str, Any] = {}

        for arm, pname in arm_specs:
            _, _, xw = _infer_dataset(models[arm], eval_ds, device)
            xs_map[arm] = xw
            psnr_w = compute_psnr(xw, hr).numpy()
            ssim_w = compute_ssim_batch(xw, hr).numpy()

            q: dict[str, float] = {
                "psnr_w0": float(psnr_0.mean()),
                "psnr_w": float(psnr_w.mean()),
                "delta_psnr": float((psnr_w - psnr_0).mean()),
                "ssim_w0": float(ssim_0.mean()),
                "ssim_w": float(ssim_w.mean()),
            }
            if pname == "lpips_vgg":
                lv0, lvw, la0, law = [], [], [], []
                with torch.no_grad():
                    for i in range(0, len(hr), 10):
                        p0_b, pw_b, h_b = x0[i:i+10].to(device), xw[i:i+10].to(device), hr[i:i+10].to(device)
                        lv0.append(lp_vgg(2*p0_b-1, 2*h_b-1).view(-1).cpu().numpy())
                        lvw.append(lp_vgg(2*pw_b-1, 2*h_b-1).view(-1).cpu().numpy())
                        la0.append(lp_alex(2*p0_b-1, 2*h_b-1).view(-1).cpu().numpy())
                        law.append(lp_alex(2*pw_b-1, 2*h_b-1).view(-1).cpu().numpy())
                q.update({
                    "lpips_vgg_w0": float(np.concatenate(lv0).mean()),
                    "lpips_vgg_w": float(np.concatenate(lvw).mean()),
                    "lpips_alex_w0": float(np.concatenate(la0).mean()),
                    "lpips_alex_w": float(np.concatenate(law).mean()),
                })
            else:
                kt0, at0, ktw, atw, ki0, ai0, kiw, aiw = [], [], [], [], [], [], [], []
                for i in range(0, len(hr), 10):
                    p0_b, pw_b, h_b = x0[i:i+10].to(device), xw[i:i+10].to(device), hr[i:i+10].to(device)
                    k0, a0 = seg_tr.eval_per_image(p0_b, h_b); kw, aw = seg_tr.eval_per_image(pw_b, h_b)
                    kt0.append(k0); at0.append(a0); ktw.append(kw); atw.append(aw)
                    ik0, ia0 = seg_in.eval_per_image(p0_b, h_b); ikw, iaw = seg_in.eval_per_image(pw_b, h_b)
                    ki0.append(ik0); ai0.append(ia0); kiw.append(ikw); aiw.append(iaw)
                q.update({
                    "deeplab_kl_w0": float(np.concatenate(kt0).mean()),
                    "deeplab_kl_w": float(np.concatenate(ktw).mean()),
                    "deeplab_acc_w0": float(np.concatenate(at0).mean()),
                    "deeplab_acc_w": float(np.concatenate(atw).mean()),
                    "indep_lraspp_kl_w0": float(np.concatenate(ki0).mean()),
                    "indep_lraspp_kl_w": float(np.concatenate(kiw).mean()),
                    "indep_lraspp_acc_w0": float(np.concatenate(ai0).mean()),
                    "indep_lraspp_acc_w": float(np.concatenate(aiw).mean()),
                })

            s_delta = compute_windowed_power_spectrum(xw - x0, border_trim=16, window="hann").numpy()
            s_xw = compute_windowed_power_spectrum(xw, border_trim=16, window="hann").numpy()
            s_delta_map[arm] = s_delta
            s_delta_derad = deradialize_spectrum(torch.from_numpy(s_delta.mean(axis=0))).numpy()
            s_ex_raw = np.maximum(0.0, np.log((s_xw.mean(axis=0) + 1e-12) / (s_xhr.mean(axis=0) + 1e-12)))
            s_ex_derad = deradialize_spectrum(torch.from_numpy(s_ex_raw)).numpy()

            if ds_name == "div2k_val" and arm in ("lpips_pure", "seg_pure"):
                vis_cache[arm] = {"delta_derad": s_delta_derad, "excess_derad": s_ex_derad}

            bm_t = torch.from_numpy(band_masks)
            band_all = compute_band_metrics(xw, x0, hr, bm_t, border_trim=16, window="hann")
            n_img = len(hr)
            d_imgs = [deradialize_spectrum(torch.from_numpy(s_delta[i])).numpy() for i in range(n_img)]
            e_imgs = [
                deradialize_spectrum(torch.from_numpy(np.maximum(0.0, np.log((s_xw[i] + 1e-12) / (s_xhr[i] + 1e-12))))).numpy()
                for i in range(n_img)
            ]

            per_d, per_e, p_scores = {}, {}, {}
            for pk in ALL_PREDICTORS:
                p_derad = deradialize_spectrum(torch.from_numpy(locks[pname][pk])).numpy()
                dm = topk_peak_metrics(p_derad, s_delta_derad, k=50)
                em = topk_peak_metrics(p_derad, s_ex_derad, k=50)
                da = np.array([topk_peak_metrics(p_derad, dd, k=50)["precision_at_k"] for dd in d_imgs])
                ea = np.array([topk_peak_metrics(p_derad, ee, k=50)["precision_at_k"] for ee in e_imgs])
                per_d[pk], per_e[pk] = da, ea
                p_scores[pk] = {
                    "dP50_mean": dm["precision_at_k"],
                    "dIoU_mean": dm["iou"],
                    "dP50_img": float(da.mean()),
                    "exP50_mean": em["precision_at_k"],
                    "exIoU_mean": em["iou"],
                    "exP50_img": float(ea.mean()),
                }

            boot_d = {
                mk: {bk: cluster_bootstrap_diff(per_d[mk], per_d[bk], n_boot=n_boot) for bk in BASELINE_KEYS}
                for mk in METHOD_KEYS
            }
            boot_e = {
                mk: {bk: cluster_bootstrap_diff(per_e[mk], per_e[bk], n_boot=n_boot) for bk in BASELINE_KEYS}
                for mk in METHOD_KEYS
            }
            ds_res[arm] = {
                "proxy": pname,
                "quality": q,
                "bands": {k: band_all[k].tolist() for k in ("C_b", "H_b", "E_b")},
                "predictors": p_scores,
                "bootstrap_delta_vs_baselines": boot_d,
                "bootstrap_excess_vs_baselines": boot_e,
            }

        # Cross-proxy diff on RRDBNet (DeepLabV3 - LPIPS)
        cp_out = {}
        for pair_name, seg_arm, lp_arm in (("r30", "seg_r30", "lpips_r30"), ("pure", "seg_pure", "lpips_pure")):
            ar_s = radial_band_means(s_delta_map[seg_arm].mean(axis=0), band_masks)
            ar_l = radial_band_means(s_delta_map[lp_arm].mean(axis=0), band_masks)
            ar_s /= max(ar_s.sum(), 1e-12)
            ar_l /= max(ar_l.sum(), 1e-12)
            cp_p = {}
            for pk in ALL_PREDICTORS:
                pr_s = radial_band_means(locks["deeplabv3_r50"][pk], band_masks)
                pr_l = radial_band_means(locks["lpips_vgg"][pk], band_masks)
                pr_s /= max(pr_s.sum(), 1e-12)
                pr_l /= max(pr_l.sum(), 1e-12)
                cp_p[pk] = {"cross_proxy_radial_spearman": safe_spearman(pr_s - pr_l, ar_s - ar_l)}
            cp_out[pair_name] = cp_p

        report["datasets"][ds_name] = ds_res
        report["cross_proxy_diff"][ds_name] = cp_out

    eval_dir = out_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    out_json = eval_dir / "rrdbnet_report.json"
    out_json.write_text(json.dumps(report, indent=2))

    fig, axes = plt.subplots(2, 4, figsize=(16, 7.8), dpi=180)
    for row, (arm, pname, lbl) in enumerate((
        ("lpips_pure", "lpips_vgg", "RRDBNet + LPIPS-VGG"),
        ("seg_pure", "deeplabv3_r50", "RRDBNet + DeepLabV3"),
    )):
        panels = [
            (np.log10(deradialize_spectrum(torch.from_numpy(locks[pname]["B3_P_phi"])).numpy() + 1e-6), f"{lbl}\nLocked B3 (P_Phi)"),
            (np.log10(deradialize_spectrum(torch.from_numpy(locks[pname]["M2_D_step_adam"])).numpy() + 1e-6), f"{lbl}\nLocked M2 (D_step Adam)"),
            (np.log10(vis_cache[arm]["delta_derad"] + 1e-6), f"{lbl}\nActual Delta"),
            (np.log10(vis_cache[arm]["excess_derad"] + 1e-6), f"{lbl}\nOff-Manifold Excess"),
        ]
        for col, (arr, title) in enumerate(panels):
            ax = axes[row, col]
            vmin, vmax = np.quantile(arr, [0.02, 0.98])
            ax.imshow(arr, cmap="inferno", vmin=vmin, vmax=vmax)
            ax.set_title(title, fontsize=9)
            ax.axis("off")
    plt.tight_layout()
    fig.savefig(eval_dir / "rrdbnet_unblinding.png")
    plt.close(fig)
    print(f"Saved RRDBNet report: {out_json}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["lock", "train", "eval"], required=True)
    parser.add_argument("--arm", choices=["w0", "lpips_r30", "lpips_pure", "seg_r30", "seg_pure"], default="w0")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    device = torch.device(args.device)

    if args.phase == "lock":
        run_lock_phase(args.out_dir, args.data_root, device)
    elif args.phase == "train":
        run_train_arm(args.arm, args.out_dir, args.data_root, device)
    else:
        run_eval_phase(args.out_dir, args.data_root, device)


if __name__ == "__main__":
    main()
