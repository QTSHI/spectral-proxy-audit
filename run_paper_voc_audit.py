"""Evaluate the nine existing SR checkpoints against VOC2012 segmentation masks."""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torchvision.models.segmentation import DeepLabV3_ResNet50_Weights, LRASPP_MobileNet_V3_Large_Weights

from eval_spectral_prediction import _load_ckpt_model
from run_meta_review_audit import ARCHS, CKPT_MAP
from run_paper_spectral_followups import SEED, bicubic_x4, dump_json
from run_proxy2_deeplab import FrozenSegProxy
from sr_data import DEFAULT_DATA_ROOT
from sr_models import compute_psnr

CLASSES = 21
EVALUATORS = {
    "deeplabv3_r50": DeepLabV3_ResNet50_Weights.DEFAULT,
    "lraspp_mbv3": LRASPP_MobileNet_V3_Large_Weights.DEFAULT,
}


def voc_crops(root, limit):
    image_ids = (root / "ImageSets/Segmentation/val.txt").read_text().split()
    assert len(image_ids) == len(set(image_ids)) == 1449
    sampled = (np.random.default_rng(SEED).choice(sorted(image_ids), size=limit, replace=False).tolist()
               if limit < len(image_ids) else sorted(image_ids))
    rgbs, masks, used, skipped = [], [], [], {}
    for image_id in sampled:
        with Image.open(root / "JPEGImages" / f"{image_id}.jpg") as image, Image.open(
            root / "SegmentationClass" / f"{image_id}.png"
        ) as mask:
            assert image.size == mask.size
            width, height = image.size
            if min(width, height) < 256:
                skipped[image_id] = "image_too_small"
                continue
            left, top = (width - 256) // 2, (height - 256) // 2
            box = (left, top, left + 256, top + 256)
            rgb = np.array(image.convert("RGB").crop(box))
            labels = np.array(mask.crop(box))
            assert labels.ndim == 2 and np.all((labels < CLASSES) | (labels == 255))
            rgbs.append(torch.from_numpy(rgb).permute(2, 0, 1))
            masks.append(torch.from_numpy(labels))
            used.append(image_id)
    assert used
    return torch.stack(rgbs), torch.stack(masks), {"val_size": len(image_ids), "sampled": len(sampled),
            "N": len(used), "image_ids": used, "skipped": skipped}


def per_image_confusion(labels, prediction):
    valid = labels != 255
    offsets = torch.arange(len(labels), device=labels.device)[:, None, None] * CLASSES ** 2
    indices = offsets + labels.long() * CLASSES + prediction
    hist = torch.bincount(indices[valid], minlength=len(labels) * CLASSES ** 2)
    return hist.reshape(-1, CLASSES, CLASSES).cpu().numpy()


def segmentation_metrics(confusion):
    intersection = np.diagonal(confusion, axis1=-2, axis2=-1)
    union = confusion.sum(-1) + confusion.sum(-2) - intersection
    iou = intersection / np.maximum(union, 1)
    return iou.sum(-1) / (union > 0).sum(-1), intersection.sum(-1) / confusion.sum(axis=(-1, -2))


def measure(log_probs, hr_log_probs, masks):
    prob = log_probs.exp()
    entropy = -(prob * log_probs).sum(1).mean((-2, -1))
    kl = (hr_log_probs.exp() * (hr_log_probs - log_probs)).sum(1).mean((-2, -1))
    return {"confusion": per_image_confusion(masks, log_probs.argmax(1)),
            "mean_entropy_nats": entropy.cpu().numpy(), "kl_hr_to_prediction": kl.cpu().numpy()}


def summarize(records):
    confusion = records["confusion"].sum(0)
    miou, acc = segmentation_metrics(confusion)
    return {"miou": float(miou), "pixel_acc": float(acc), "valid_pixels": int(confusion.sum()),
            "confusion_matrix_gt_rows": confusion.tolist(),
            **{key: float(value.mean()) for key, value in records.items() if key != "confusion"}}


def ci(point, resamples):
    low, high = np.quantile(resamples, [0.025, 0.975])
    return {"point": float(point), "ci_low": float(low), "ci_high": float(high)}


def paired_stats(arm, base, weights):
    n_items = len(arm["confusion"])
    confusion_a = arm["confusion"].reshape(n_items, -1).astype(np.float64)
    confusion_b = base["confusion"].reshape(n_items, -1).astype(np.float64)
    boot_a = segmentation_metrics((weights @ confusion_a).reshape(-1, CLASSES, CLASSES))
    boot_b = segmentation_metrics((weights @ confusion_b).reshape(-1, CLASSES, CLASSES))
    result_a = segmentation_metrics(arm["confusion"].sum(0))
    result_b = segmentation_metrics(base["confusion"].sum(0))
    result = {name: ci(point_a - point_b, draws_a - draws_b) for name, point_a, point_b, draws_a, draws_b
              in zip(("delta_miou", "delta_pixel_acc"), result_a, result_b, boot_a, boot_b)}
    ent_diff = arm["mean_entropy_nats"].astype(np.float64) - base["mean_entropy_nats"]
    result["delta_entropy_nats"] = ci(ent_diff.mean(), (weights @ ent_diff) / n_items)
    kl_base = base["kl_hr_to_prediction"].astype(np.float64)
    kl_diff = arm["kl_hr_to_prediction"].astype(np.float64) - kl_base
    result["delta_kl_percent_of_w0"] = ci(100 * kl_diff.mean() / kl_base.mean(),
                                         100 * (weights @ kl_diff) / (weights @ kl_base))
    per_image_pct = 100 * kl_diff / kl_base
    result["mean_per_image_delta_kl_percent"] = ci(per_image_pct.mean(), (weights @ per_image_pct) / n_items)
    return result


@torch.no_grad()
def run(voc_root, out_path, limit, batch_size):
    device = torch.device("cuda")
    hr_all, masks_all, data_meta = voc_crops(voc_root, limit)
    n_items = len(hr_all)
    weights = np.random.default_rng(SEED).multinomial(n_items, np.full(n_items, 1 / n_items), size=2000)
    weights = weights.astype(np.float64)
    arms = {"w0": "w0", "r30": "seg_r30", "pure": "seg_pure"}
    models = {arch: {name: _load_ckpt_model(arch, CKPT_MAP[arch, key], device) for name, key in arms.items()}
              for arch in ARCHS}
    sr_results = {arch: {name: [] for name in arms} for arch in ARCHS}
    seg_results = {name: {"hr": []} for name in EVALUATORS}
    evaluators = {name: FrozenSegProxy(name, device) for name in EVALUATORS}
    for start in range(0, n_items, batch_size):
        hr = hr_all[start:start + batch_size].to(device).float().div_(255)
        masks = masks_all[start:start + batch_size].to(device)
        lr = bicubic_x4(hr)
        hr_logits = {name: F.log_softmax(evaluator.logits(hr), dim=1) for name, evaluator in evaluators.items()}
        for name, logits in hr_logits.items():
            seg_results[name]["hr"].append(measure(logits, logits, masks))
        for arch, model_set in models.items():
            for arm, model in model_set.items():
                sr = model(lr)
                sr_results[arch][arm].append(compute_psnr(sr, hr).cpu().numpy())
                for name, evaluator in evaluators.items():
                    stats = measure(F.log_softmax(evaluator.logits(sr), dim=1), hr_logits[name], masks)
                    seg_results[name].setdefault((arch, arm), []).append(stats)
        print(f"VOC: {min(start + batch_size, n_items)}/{n_items}", flush=True)
    seg_results = {name: {key: {field: np.concatenate([row[field] for row in rows]) for field in rows[0]}
                          for key, rows in results.items()} for name, results in seg_results.items()}
    results = {}
    for arch in ARCHS:
        psnr = {name: np.concatenate(chunks).astype(np.float64) for name, chunks in sr_results[arch].items()}
        results[arch] = {}
        for arm, values in psnr.items():
            info = {"psnr_db": float(values.mean()), "evaluators": {}}
            if arm != "w0":
                diff = values - psnr["w0"]
                info["delta_psnr_db"] = ci(diff.mean(), (weights @ diff) / n_items)
            for name, records in seg_results.items():
                metrics = summarize(records[arch, arm])
                if arm != "w0":
                    metrics["change_vs_w0"] = paired_stats(records[arch, arm], records[arch, "w0"], weights)
                info["evaluators"][name] = metrics
            results[arch][arm] = info
    dump_json(out_path, {
        **data_meta, "sampling_seed": SEED, "dataset": "PASCAL VOC2012 segmentation val",
        "protocol": {"crop": "synchronous 256x256 RGB/mask center crop", "lr": "4x antialiased bicubic, align_corners=False",
                     "miou": "global 21-class confusion, include background, ignore label 255, exclude classes with zero union",
                     "entropy_and_kl": "all pixels, in nats; KL(HR || prediction); evaluator normalization matches Table 4",
                     "psnr": "mean per-image RGB PSNR, SR clamped to [0,1] as in the paper",
                     "weights": {name: weight.name for name, weight in EVALUATORS.items()},
                     "classes": EVALUATORS["deeplabv3_r50"].meta["categories"],
                     "bootstrap": {"n": 2000, "seed": SEED, "confidence": 0.95, "unit": "paired image",
                                   "miou": "recompute pooled confusion matrices and mIoU for each draw",
                                   "kl_pct": "both ratio of pooled image means and mean of per-image ratios"}},
        "hr_reference": {"psnr_db": None, "psnr_note": "HR vs itself has infinite theoretical PSNR",
                         "evaluators": {name: summarize(records["hr"]) for name, records in seg_results.items()}},
        "results": results,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--voc", type=Path, default=DEFAULT_DATA_ROOT / "audit_inputs/VOCdevkit/VOC2012")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n", type=int, choices=(200, 1449), default=200)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(4)
    run(args.voc, args.out, args.n, args.batch_size)
