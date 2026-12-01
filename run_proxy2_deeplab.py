#!/usr/bin/env python3
"""Track A (Route 1): Cross-Proxy Generalization with Frozen Semantic Segmentation Proxy.

Proxy #2: Frozen DeepLabV3-ResNet50 (COCO-pretrained) KL logit-consistency loss vs HR.
Independent Non-Circular Evaluator: Frozen LRASPP-MobileNetV3-Large (heterogeneous backbone).
Tests:
  1. Pre-registered SHA-256 locked M2_D_step_adam prediction on EDSR-x4 & SwinIR-x4 under Proxy #2.
  2. Cross-Proxy Differential Prediction: Pred(DeepLabV3) - Pred(LPIPS) vs Actual(DeepLabV3) - Actual(LPIPS).
  3. Cross-Evaluator Reward Hacking: DeepLabV3 KL improvement vs LRASPP-MobileNetV3 & PSNR degradation.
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

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision.models.segmentation import (
    DeepLabV3_ResNet50_Weights,
    LRASPP_MobileNet_V3_Large_Weights,
    deeplabv3_resnet50,
    lraspp_mobilenet_v3_large,
)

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
from sr_data import (  # noqa: E402
    DEFAULT_DATA_ROOT,
    load_eval_only_datasets,
    load_gate1_datasets,
    load_train_only_dataset,
)
from sr_models import compute_psnr, load_pretrained_sr  # noqa: E402

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class FrozenSegProxy(nn.Module):
    """Differentiable frozen semantic segmentation KL proxy (DeepLabV3-ResNet50 or LRASPP-MobileNetV3)."""

    def __init__(self, arch: str, device: torch.device) -> None:
        super().__init__()
        if arch == "deeplabv3_r50":
            self.net = deeplabv3_resnet50(weights=DeepLabV3_ResNet50_Weights.DEFAULT).to(device)
        elif arch == "lraspp_mbv3":
            self.net = lraspp_mobilenet_v3_large(weights=LRASPP_MobileNet_V3_Large_Weights.DEFAULT).to(device)
        else:
            raise ValueError(f"Unknown seg arch: {arch!r}")
        self.net.eval().requires_grad_(False)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1))

    def logits(self, x: Tensor) -> Tensor:
        x_norm = (x.float() - self.mean) / self.std
        return self.net(x_norm)["out"]

    def kl_loss(self, pred: Tensor, target: Tensor) -> Tensor:
        with torch.no_grad():
            t_probs = F.softmax(self.logits(target), dim=1)
        p_log_probs = F.log_softmax(self.logits(pred), dim=1)
        return F.kl_div(p_log_probs, t_probs, reduction="batchmean") / float(pred.shape[-2] * pred.shape[-1])

    @torch.no_grad()
    def eval_per_image(self, pred: Tensor, target: Tensor) -> tuple[np.ndarray, np.ndarray]:
        """Return per-image (kl_div, pixel_label_agreement) vs HR target."""
        lp = self.logits(pred)
        lt = self.logits(target)
        t_probs = F.softmax(lt, dim=1)
        p_log_probs = F.log_softmax(lp, dim=1)
        kl = (t_probs * (torch.log(t_probs.clamp_min(1e-12)) - p_log_probs)).sum(dim=1).mean(dim=(1, 2))
        acc = (lp.argmax(dim=1) == lt.argmax(dim=1)).float().mean(dim=(1, 2))
        return kl.cpu().numpy(), acc.cpu().numpy()


def _compute_initial_grad_ratio(
    model: nn.Module,
    calib_batches: list[dict[str, Tensor]],
    seg_proxy: FrozenSegProxy,
) -> float:
    params = [p for p in model.parameters() if p.requires_grad]
    g_l1 = [torch.zeros_like(p) for p in params]
    g_seg = [torch.zeros_like(p) for p in params]
    n = float(len(calib_batches))
    for b in calib_batches:
        model.zero_grad(set_to_none=True)
        pred = model(b["lr"])
        l1 = F.l1_loss(pred, b["hr"])
        for acc, g in zip(g_l1, torch.autograd.grad(l1, params)):
            acc.add_(g.detach() / n)

        model.zero_grad(set_to_none=True)
        pred = model(b["lr"])
        ls = seg_proxy.kl_loss(pred, b["hr"])
        for acc, g in zip(g_seg, torch.autograd.grad(ls, params)):
            acc.add_(g.detach() / n)

    norm_l1 = math.sqrt(sum(float(g.double().square().sum().item()) for g in g_l1))
    norm_seg = math.sqrt(sum(float(g.double().square().sum().item()) for g in g_seg))
    return norm_seg / max(norm_l1, 1e-12)


def run_lock_phase(out_dir: Path, data_root: Path, device: torch.device) -> None:
    torch.set_num_threads(4)
    ds = load_gate1_datasets(data_root, n_calib=16, hr_crop=256, seed=20261130)
    seg_proxy = FrozenSegProxy("deeplabv3_r50", device)

    calib_batches = []
    for i in range(0, len(ds["calib"]), 4):
        items = [ds["calib"][j] for j in range(i, i + 4)]
        calib_batches.append({
            "lr": torch.stack([it["lr"] for it in items], dim=0).to(device),
            "hr": torch.stack([it["hr"] for it in items], dim=0).to(device),
        })

    for mname, win_sz in (("edsr_x4", None), ("swinir_x4", 8)):
        model = load_pretrained_sr(mname, device, trainable=True)
        r0 = _compute_initial_grad_ratio(model, calib_batches, seg_proxy)
        res = run_blind_probe(
            model,
            calib_batches,
            forward_fn=lambda m, b: m(b["lr"]),
            fidelity_loss_fn=lambda x, b: F.l1_loss(x, b["hr"]),
            proxy_loss_fn=lambda x, b: seg_proxy.kl_loss(x, b["hr"]),
            get_hr_fn=lambda b: b["hr"],
            alpha=1e-4,
            hutchinson_samples=16,
            border_trim=16,
            window="hann",
            color_mode="rgb_sum",
            n_bands=8,
            strides=(2, 4),
            window_size=win_sz,
            harmonic_sigma=1.5,
            seed=20261130,
        )
        assert res.metadata["rollback"]["max_abs_param_diff"] == 0.0
        assert res.metadata["rollback"]["max_abs_output_diff"] == 0.0
        assert res.metadata["step_invariance_cos_alpha_01alpha"] > 0.99

        lock_dir = out_dir / "lock" / mname
        sha_path = save_prediction_lock(
            lock_dir,
            res,
            extra_meta={
                "model": mname,
                "proxy": "deeplabv3_r50_kl",
                "initial_grad_norm_ratio_seg_over_l1": r0,
                "w_schedule": {
                    "r10": float(10.0 / max(r0, 1e-12)),
                    "r30": float(30.0 / max(r0, 1e-12)),
                    "pure_seg": 1.0,
                },
            },
        )
        verify_prediction_lock(lock_dir)
        print(f"[locked proxy2] {mname}: r0={r0:.4f}, cos={res.metadata['step_invariance_cos_alpha_01alpha']:.6f}", flush=True)
        print(sha_path.read_text().strip(), flush=True)


def run_train_arm(
    model_name: str,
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
    meta = verify_prediction_lock(out_dir / "lock" / model_name)
    w_sched = meta["w_schedule"]
    l1_w = 0.0 if arm == "pure_seg" else 1.0
    seg_w = float(w_sched[arm])

    arm_dir = out_dir / "finetune" / model_name / arm
    ckpt_p = arm_dir / f"step_{steps}.pt"
    if ckpt_p.is_file():
        print(f"[skip] proxy2 {model_name}/{arm} exists", flush=True)
        return

    _seed_all(20261130)
    train_ds = load_train_only_dataset(data_root, n_calib=16, hr_crop=256, seed=20261130)
    gen = torch.Generator().manual_seed(20261130)
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True, generator=gen)
    loader_iter = iter(loader)

    model = load_pretrained_sr(model_name, device, trainable=True)
    opt = torch.optim.Adam(model.parameters(), lr=lr_val)
    seg_proxy = FrozenSegProxy("deeplabv3_r50", device)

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
        loss = seg_w * seg_proxy.kl_loss(pred, hr_gt)
        if l1_w > 0.0:
            loss = loss + l1_w * F.l1_loss(pred, hr_gt)
        loss.backward()
        opt.step()

    elapsed = time.perf_counter() - t0
    tmp_p = ckpt_p.with_suffix(".pt.tmp")
    torch.save(
        {
            "model": model_name,
            "arm": arm,
            "l1_w": l1_w,
            "seg_w": seg_w,
            "steps": steps,
            "elapsed_s": elapsed,
            "state_dict": model.state_dict(),
        },
        tmp_p,
    )
    tmp_p.replace(ckpt_p)
    print(f"[proxy2 {model_name}/{arm}] done in {elapsed:.1f}s (loss={float(loss.item()):.4f})", flush=True)


def run_eval_phase(
    out_dir: Path,
    lpips_run_dir: Path,
    data_root: Path,
    device: torch.device,
    *,
    arm: str = "pure_seg",
    n_boot: int = 2000,
) -> None:
    torch.set_num_threads(4)
    ds = load_eval_only_datasets(data_root, hr_crop=256)
    seg_train = FrozenSegProxy("deeplabv3_r50", device)
    seg_indep = FrozenSegProxy("lraspp_mbv3", device)

    locks_seg: dict[str, dict[str, np.ndarray]] = {}
    locks_lp: dict[str, dict[str, np.ndarray]] = {}
    band_masks_map: dict[str, np.ndarray] = {}

    for mname in ("edsr_x4", "swinir_x4"):
        verify_prediction_lock(out_dir / "lock" / mname)
        verify_prediction_lock(lpips_run_dir / "lock" / mname)
        npz_s = np.load(out_dir / "lock" / mname / "locked_predictions.npz")
        npz_l = np.load(lpips_run_dir / "lock" / mname / "locked_predictions.npz")
        locks_seg[mname] = {k: npz_s[k] for k in ALL_PREDICTORS}
        locks_lp[mname] = {k: npz_l[k] for k in ALL_PREDICTORS}
        band_masks_map[mname] = npz_s["band_masks"]

    report: dict[str, Any] = {"arm": arm, "datasets": {}, "cross_proxy_diff": {}}

    for ds_name in ("div2k_val", "urban100"):
        eval_ds = ds[ds_name]
        ds_res: dict[str, Any] = {}
        cross_proxy_res: dict[str, Any] = {}
        vis_cache: dict[str, dict[str, np.ndarray]] = {}

        for mname in ("edsr_x4", "swinir_x4"):
            m0 = _load_ckpt_model(mname, lpips_run_dir / f"conflict_finetune/{mname}/w0/step_1500.pt", device)
            ms = _load_ckpt_model(mname, out_dir / f"finetune/{mname}/{arm}/step_1500.pt", device)
            ml = _load_ckpt_model(mname, lpips_run_dir / f"conflict_finetune/{mname}/pure_lpips/step_1500.pt", device)

            _, hr, x0 = _infer_dataset(m0, eval_ds, device)
            _, _, xs = _infer_dataset(ms, eval_ds, device)
            _, _, xl = _infer_dataset(ml, eval_ds, device)

            psnr_0 = compute_psnr(x0, hr).numpy()
            psnr_s = compute_psnr(xs, hr).numpy()
            ssim_0 = compute_ssim_batch(x0, hr).numpy()
            ssim_s = compute_ssim_batch(xs, hr).numpy()

            # Train proxy (DeepLabV3) vs Independent heterogeneous evaluator (LRASPP-MobileNetV3)
            kl_tr_0, acc_tr_0, kl_tr_s, acc_tr_s = [], [], [], []
            kl_in_0, acc_in_0, kl_in_s, acc_in_s = [], [], [], []
            for i in range(0, len(hr), 10):
                p0 = x0[i : i + 10].to(device)
                ps = xs[i : i + 10].to(device)
                h_b = hr[i : i + 10].to(device)
                k0, a0 = seg_train.eval_per_image(p0, h_b)
                ks, as_ = seg_train.eval_per_image(ps, h_b)
                kl_tr_0.append(k0); acc_tr_0.append(a0)
                kl_tr_s.append(ks); acc_tr_s.append(as_)

                ik0, ia0 = seg_indep.eval_per_image(p0, h_b)
                iks, ias = seg_indep.eval_per_image(ps, h_b)
                kl_in_0.append(ik0); acc_in_0.append(ia0)
                kl_in_s.append(iks); acc_in_s.append(ias)

            s_delta_s = compute_windowed_power_spectrum(xs - x0, border_trim=16, window="hann").numpy()
            s_delta_l = compute_windowed_power_spectrum(xl - x0, border_trim=16, window="hann").numpy()
            s_xs = compute_windowed_power_spectrum(xs, border_trim=16, window="hann").numpy()
            s_xhr = compute_windowed_power_spectrum(hr, border_trim=16, window="hann").numpy()

            s_delta_derad = deradialize_spectrum(torch.from_numpy(s_delta_s.mean(axis=0))).numpy()
            s_excess_raw = np.maximum(0.0, np.log((s_xs.mean(axis=0) + 1e-12) / (s_xhr.mean(axis=0) + 1e-12)))
            s_excess_derad = deradialize_spectrum(torch.from_numpy(s_excess_raw)).numpy()
            vis_cache[mname] = {"delta_derad": s_delta_derad, "excess_derad": s_excess_derad}

            bm = band_masks_map[mname]
            bm_t = torch.from_numpy(bm)
            band_all = compute_band_metrics(xs, x0, hr, bm_t, border_trim=16, window="hann")

            n_img = len(hr)
            d_imgs_derad = [deradialize_spectrum(torch.from_numpy(s_delta_s[i])).numpy() for i in range(n_img)]
            e_imgs_derad = [
                deradialize_spectrum(
                    torch.from_numpy(np.maximum(0.0, np.log((s_xs[i] + 1e-12) / (s_xhr[i] + 1e-12))))
                ).numpy()
                for i in range(n_img)
            ]

            per_img_d, per_img_e = {}, {}
            pred_scores = {}
            for pk in ALL_PREDICTORS:
                p_derad = deradialize_spectrum(torch.from_numpy(locks_seg[mname][pk])).numpy()
                dm = topk_peak_metrics(p_derad, s_delta_derad, k=50)
                em = topk_peak_metrics(p_derad, s_excess_derad, k=50)
                d_arr = np.array([topk_peak_metrics(p_derad, dd, k=50)["precision_at_k"] for dd in d_imgs_derad])
                e_arr = np.array([topk_peak_metrics(p_derad, ee, k=50)["precision_at_k"] for ee in e_imgs_derad])
                per_img_d[pk] = d_arr
                per_img_e[pk] = e_arr
                pred_scores[pk] = {
                    "dP50_mean": dm["precision_at_k"],
                    "dIoU_mean": dm["iou"],
                    "dP50_img": float(d_arr.mean()),
                    "exP50_mean": em["precision_at_k"],
                    "exIoU_mean": em["iou"],
                    "exP50_img": float(e_arr.mean()),
                }

            boot_d, boot_e = {}, {}
            for mk in METHOD_KEYS:
                boot_d[mk] = {bk: cluster_bootstrap_diff(per_img_d[mk], per_img_d[bk], n_boot=n_boot) for bk in BASELINE_KEYS}
                boot_e[mk] = {bk: cluster_bootstrap_diff(per_img_e[mk], per_img_e[bk], n_boot=n_boot) for bk in BASELINE_KEYS}

            # Cross-Proxy Differential Prediction (DeepLabV3 - LPIPS on SAME architecture!)
            s_dl_derad = deradialize_spectrum(torch.from_numpy(s_delta_l.mean(axis=0))).numpy()
            actual_proxy_diff_2d = np.log(s_delta_derad + 1e-6) - np.log(s_dl_derad + 1e-6)
            actual_rad_s = radial_band_means(s_delta_s.mean(axis=0), bm)
            actual_rad_l = radial_band_means(s_delta_l.mean(axis=0), bm)
            actual_rad_s /= max(actual_rad_s.sum(), 1e-12)
            actual_rad_l /= max(actual_rad_l.sum(), 1e-12)

            cp_scores = {}
            for pk in ALL_PREDICTORS:
                ps_d = deradialize_spectrum(torch.from_numpy(locks_seg[mname][pk])).numpy()
                pl_d = deradialize_spectrum(torch.from_numpy(locks_lp[mname][pk])).numpy()
                pred_diff_2d = np.log(ps_d + 1e-6) - np.log(pl_d + 1e-6)

                pr_s = radial_band_means(locks_seg[mname][pk], bm)
                pr_l = radial_band_means(locks_lp[mname][pk], bm)
                pr_s /= max(pr_s.sum(), 1e-12)
                pr_l /= max(pr_l.sum(), 1e-12)

                cp_scores[pk] = {
                    "cross_proxy_2d_spearman": safe_spearman(pred_diff_2d.ravel(), actual_proxy_diff_2d.ravel()),
                    "cross_proxy_radial_spearman": safe_spearman(pr_s - pr_l, actual_rad_s - actual_rad_l),
                }
            cross_proxy_res[mname] = cp_scores

            ds_res[mname] = {
                "quality": {
                    "psnr_w0": float(psnr_0.mean()),
                    "psnr_seg": float(psnr_s.mean()),
                    "delta_psnr": float((psnr_s - psnr_0).mean()),
                    "ssim_w0": float(ssim_0.mean()),
                    "ssim_seg": float(ssim_s.mean()),
                    "deeplab_kl_w0": float(np.concatenate(kl_tr_0).mean()),
                    "deeplab_kl_seg": float(np.concatenate(kl_tr_s).mean()),
                    "deeplab_acc_w0": float(np.concatenate(acc_tr_0).mean()),
                    "deeplab_acc_seg": float(np.concatenate(acc_tr_s).mean()),
                    "indep_lraspp_kl_w0": float(np.concatenate(kl_in_0).mean()),
                    "indep_lraspp_kl_seg": float(np.concatenate(kl_in_s).mean()),
                    "indep_lraspp_acc_w0": float(np.concatenate(acc_in_0).mean()),
                    "indep_lraspp_acc_seg": float(np.concatenate(acc_in_s).mean()),
                },
                "bands": {
                    "C_b_mean": band_all["C_b"].tolist(),
                    "H_b_mean": band_all["H_b"].tolist(),
                    "E_b_mean": band_all["E_b"].tolist(),
                },
                "predictors": pred_scores,
                "bootstrap_delta_vs_baselines": boot_d,
                "bootstrap_excess_vs_baselines": boot_e,
            }

        report["datasets"][ds_name] = ds_res
        report["cross_proxy_diff"][ds_name] = cross_proxy_res

        if ds_name == "div2k_val":
            fig, axes = plt.subplots(2, 4, figsize=(16, 7.8), dpi=180)
            for row, mname in enumerate(("edsr_x4", "swinir_x4")):
                panels = [
                    (np.log10(deradialize_spectrum(torch.from_numpy(locks_seg[mname]["B3_P_phi"])).numpy() + 1e-6), f"{mname}\nLocked B3 (DeepLab P_Phi)"),
                    (np.log10(deradialize_spectrum(torch.from_numpy(locks_seg[mname]["M2_D_step_adam"])).numpy() + 1e-6), f"{mname}\nLocked M2 (D_step Adam)"),
                    (np.log10(vis_cache[mname]["delta_derad"] + 1e-6), f"{mname}\nActual Delta ({arm})"),
                    (np.log10(vis_cache[mname]["excess_derad"] + 1e-6), f"{mname}\nOff-Manifold Excess ({arm})"),
                ]
                for col, (arr, title) in enumerate(panels):
                    ax = axes[row, col]
                    vmin, vmax = np.quantile(arr, [0.02, 0.98])
                    ax.imshow(arr, cmap="inferno", vmin=vmin, vmax=vmax)
                    ax.set_title(title, fontsize=9)
                    ax.axis("off")
            plt.tight_layout()
            out_png = out_dir / "eval" / f"proxy2_deeplab_unblinding_{arm}.png"
            out_png.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out_png)
            plt.close(fig)

    out_json = out_dir / "eval" / f"proxy2_deeplab_report_{arm}.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2))
    print(f"Saved Proxy #2 report: {out_json}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["lock", "train", "eval"], required=True)
    parser.add_argument("--model", choices=["edsr_x4", "swinir_x4"], default="edsr_x4")
    parser.add_argument("--arm", choices=["r10", "r30", "pure_seg"], default="pure_seg")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--lpips-run-dir", type=Path, default=Path("/mnt/disk1/shiquantao/spectral_proxy_mvp/runs/gate1_blind_test"))
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    if args.phase == "lock":
        run_lock_phase(args.out_dir, args.data_root, device)
    elif args.phase == "train":
        run_train_arm(args.model, args.arm, args.out_dir, args.data_root, device)
    else:
        run_eval_phase(args.out_dir, args.lpips_run_dir, args.data_root, device, arm=args.arm)


if __name__ == "__main__":
    main()
