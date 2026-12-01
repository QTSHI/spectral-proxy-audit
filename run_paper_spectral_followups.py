"""Frozen preconditioner and external-calibration follow-ups (experiments 2–3)."""

import argparse
import json
import time
from pathlib import Path

import lpips
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from blind_spectral_probe import (
    ExactRollbackContext, ProbeResult, _central_diff_step_spectrum, _cosine_similarity,
    _restore_rng, compute_windowed_power_spectrum, deradialize_spectrum,
    make_radial_band_masks, save_prediction_lock, verify_prediction_lock,
)
from eval_spectral_prediction import (
    _infer_dataset, _load_ckpt_model, cluster_bootstrap_diff, radial_band_means, safe_spearman,
)
from run_meta_review_audit import ARCHS, CKPT_MAP, LOCK_PATHS
from run_proxy2_deeplab import FrozenSegProxy
from sr_data import DEFAULT_DATA_ROOT, _load_rgb_tensor, load_gate1_datasets
from sr_models import load_pretrained_sr

SEED = 20261201
PROXIES = {"lpips_vgg": "lpips", "deeplabv3_r50": "seg"}
BASE = "v_fid_original"
ALPHA = 1e-4
EPS = 1e-8
DEMO_THRESHOLD = 0.5


def bicubic_x4(hr):
    return F.interpolate(hr.float(), scale_factor=0.25, mode="bicubic",
                         align_corners=False, antialias=True)


def dump_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def external_crops(root):
    candidates = sorted(root.glob("*.jpg"))
    assert len(candidates) == 100, f"Expected BSD100 JPEGs, found {len(candidates)}"
    eligible = []
    for path in candidates:
        with Image.open(path) as image:
            if min(image.size) >= 256:
                eligible.append(path)
    paths = np.random.default_rng(SEED).choice(eligible, size=16, replace=False)
    samples = []
    for path in paths:
        rgb = _load_rgb_tensor(path)
        height, width = rgb.shape[-2:]
        top, left = (height - 256) // 2, (width - 256) // 2
        hr = rgb[:, top:top + 256, left:left + 256]
        samples.append({"hr": hr, "lr": bicubic_x4(hr[None])[0]})
    return samples, {
        "dataset": "BSD100 (original BSDS300 test JPEGs)", "eligible": len(eligible),
        "files_in_batch_order": [path.name for path in paths],
        "sampling_seed": SEED, "lr": "antialiased bicubic x4, align_corners=False",
        "source": "https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/segbench/BSDS300-images.tgz",
    }


def make_batches(samples, device):
    assert len(samples) == 16
    return [{key: torch.stack([samples[index][key] for index in range(start, start + 4)]).to(device)
             for key in ("lr", "hr")} for start in range(0, 16, 4)]


def bitwise_equal(first, second):
    return torch.equal(first.detach().contiguous().reshape(-1).view(torch.uint8),
                       second.detach().contiguous().reshape(-1).view(torch.uint8))


def frozen_probe(model, batches, loss_fn, new_preconditioners):
    started = time.perf_counter()
    params = [param for param in model.parameters() if param.requires_grad]
    count = sum(param.numel() for param in params)
    fid = [torch.zeros_like(param) for param in params]
    proxy = [torch.zeros_like(param) for param in params] if new_preconditioners else None
    grad = [torch.zeros_like(param) for param in params]
    arrays = {}
    with ExactRollbackContext(model, disable_tf32=True) as ctx:
        with torch.no_grad():
            ref = model(batches[0]["lr"])
        for batch in batches:
            _restore_rng(ctx._rng_snap)
            gf = torch.autograd.grad(F.l1_loss(model(batch["lr"]), batch["hr"]), params,
                                     allow_unused=True)
            for acc, value in zip(fid, gf):
                if value is not None:
                    acc.add_(value.detach().float().square() / len(batches))
            del gf
            _restore_rng(ctx._rng_snap)
            gp = torch.autograd.grad(loss_fn(model(batch["lr"]), batch["hr"]), params,
                                     allow_unused=True)
            for index, value in enumerate(gp):
                if value is not None:
                    grad[index].add_(value.detach().float() / len(batches))
                    if proxy is not None:
                        proxy[index].add_(value.detach().float().square() / len(batches))
            del gp

        def measure(name, direction):
            with torch.no_grad():
                spectrum = _central_diff_step_spectrum(
                    model, params, direction, batches, lambda net, batch: net(batch["lr"]),
                    ctx._rng_snap, alpha=ALPHA, border_trim=16, window="hann", color_mode="rgb_sum",
                )
            assert all(bitwise_equal(param, ctx._param_snap[key]) for key, param in model.named_parameters())
            arrays[name] = spectrum.cpu().numpy().astype(np.float64)

        diag = {}
        if proxy is not None:
            sum_fid = sum(float(value.sum(dtype=torch.float64)) for value in fid)
            sum_proxy = sum(float(value.sum(dtype=torch.float64)) for value in proxy)
            mean_fid, mean_proxy = sum_fid / count, sum_proxy / count
            dot = sum(float((vf.sqrt() * vp.sqrt()).sum(dtype=torch.float64)) for vf, vp in zip(fid, proxy))
            diag = {"cos_sqrt_vfid_sqrt_vphi": dot / np.sqrt(sum_fid * sum_proxy),
                    "mean_v_fid": mean_fid, "mean_v_phi": mean_proxy, "parameter_count": count}
            measure("v_phi", [value / (vp.sqrt() + EPS) for value, vp in zip(grad, proxy)])
            measure("v_mix_normalized", [value / ((0.5 * (vf / mean_fid + vp / mean_proxy)).sqrt() + EPS)
                                         for value, vf, vp in zip(grad, fid, proxy)])
        else:
            measure("M2_D_step_adam", [value / (vf.sqrt() + EPS) for value, vf in zip(grad, fid)])
        rollback = ctx.restore_all_and_verify(restore_tf32=False)
        assert all(bitwise_equal(buffer, ctx._buffer_snap[key]) for key, buffer in model.named_buffers())
        with torch.no_grad():
            after = model(batches[0]["lr"])
        assert bitwise_equal(ref, after), "Probe changed calibration output bits"
        rollback.update(bitwise_verified=True, max_abs_output_diff=0.0)
    return ProbeResult(arrays, make_radial_band_masks(224, 224).numpy(), {
        **diag, "rollback": rollback, "alpha": ALPHA, "tf32": False, "elapsed_s": time.perf_counter() - started,
    })


def lock_spectra(lock_dir, result):
    sha = save_prediction_lock(lock_dir, result).read_text().split()[0]
    verify_prediction_lock(lock_dir)
    return {**result.metadata, "sha256": sha, "sha256_prefix": sha[:12]}


def power(image):
    return compute_windowed_power_spectrum(image, border_trim=16, window="hann")


def excess(sr_power, hr_power):
    return (torch.log((sr_power + 1e-12) / (hr_power + 1e-12))).clamp_min(0)


def top50(spectrum, rings, valid):
    flat = spectrum.reshape(-1, valid.numel())
    derad = flat.clone()
    for mask in rings.flatten(1):
        values = flat[:, mask]
        derad[:, mask] = values / values.median(dim=1, keepdim=True).values.clamp_min(1e-12)
    derad[:, ~valid] = -torch.inf
    return np.argpartition(derad.cpu().numpy(), -50, axis=1)[:, -50:]


def score(pred_peaks, mean_peaks, image_peaks, names):
    scores = {name: np.isin(image_peaks, pred_peaks[name]).mean(axis=1) for name in names}
    return {name: {
        "mean_spectrum_precision_at_50": float(np.isin(mean_peaks, pred_peaks[name]).mean()),
        "per_image_precision_at_50": float(scores[name].mean()),
        **({"paired_vs_original_v_fid": cluster_bootstrap_diff(scores[name], scores[BASE], seed=SEED)}
           if name != BASE else {}),
    } for name in names}


def describe_rho(cells):
    return {method: {"n_cells": len(cells), "mean": float(np.mean(values)),
                     "range": [min(values), max(values)]}
            for method in cells[0] for values in [[cell[method] for cell in cells]]}


def normalized_radial(array, masks):
    radial = radial_band_means(array, masks)
    return radial / max(radial.sum(), 1e-12)


def run_arch(arch, out, bsd_root):
    device = torch.device("cuda")
    datasets = load_gate1_datasets(DEFAULT_DATA_ROOT)
    calibration = make_batches(datasets["calib"], device)
    external_items, external_meta = external_crops(bsd_root)
    external = make_batches(external_items, device)
    original_files = [datasets["calib"][index]["id"] for index in range(16)]
    seg = FrozenSegProxy("deeplabv3_r50", device)
    vgg = lpips.LPIPS(net="vgg").to(device).eval().requires_grad_(False)
    proxy_losses = {"lpips_vgg": lambda pred, hr: vgg(2 * pred - 1, 2 * hr - 1).mean(),
                    "deeplabv3_r50": seg.kl_loss}
    spectra, info2, info3 = {}, {}, {}
    for proxy, loss in proxy_losses.items():
        lock_dir = LOCK_PATHS[arch, proxy]
        verify_prediction_lock(lock_dir)
        with np.load(lock_dir / "locked_predictions.npz") as locked:
            orig = locked["M2_D_step_adam"]
        model = load_pretrained_sr(arch, device, trainable=True)
        pre = frozen_probe(model, calibration, loss, True)
        ext = frozen_probe(model, external, loss, False)
        del model
        info2[proxy] = lock_spectra(out / "locks" / "exp2" / arch / proxy, pre)
        info3[proxy] = lock_spectra(out / "locks" / "exp3" / arch / proxy, ext)
        info3[proxy]["original_sha256"] = (lock_dir / "prediction_lock.sha256").read_text().split()[0]
        new = ext.predictors["M2_D_step_adam"]
        a, b = torch.from_numpy(orig), torch.from_numpy(new)
        info3[proxy]["spectrum_cosine"] = {"raw": _cosine_similarity(a, b), "deradialized":
                                             _cosine_similarity(deradialize_spectrum(a), deradialize_spectrum(b))}
        spectra[proxy] = {BASE: orig, **pre.predictors, "external_m2_adam": new}
        print(f"{arch} {proxy}: probes locked", flush=True)
    del seg, vgg
    torch.cuda.empty_cache()
    masks = make_radial_band_masks(224, 224, n_bands=32)
    coords = torch.arange(224) - 112
    valid = (coords[:, None].square() + coords[None, :].square() > 16).flatten().to(device)
    rings = masks.to(device)
    peaks = {p: {m: top50(torch.from_numpy(sp).to(device), rings, valid)[0] for m, sp in ss.items()}
             for p, ss in spectra.items()}
    pr = {p: {m: normalized_radial(sp, masks.numpy()) for m, sp in ss.items()} for p, ss in spectra.items()}
    actual, cross = {}, {}
    w0 = _load_ckpt_model(arch, CKPT_MAP[arch, "w0"], device)
    for dataset in ("div2k_val", "urban100"):
        ds = datasets[dataset]
        assert len(ds) == 100
        _, hr, ref = _infer_dataset(w0, ds, device)
        hr_sp = power(hr).to(device)
        actual[dataset], cross[dataset] = {}, {}
        for regime in ("r30", "pure"):
            actual[dataset][regime], actual_rad = {}, {}
            for proxy, arm in PROXIES.items():
                model = _load_ckpt_model(arch, CKPT_MAP[arch, f"{arm}_{regime}"], device)
                _, _, sr = _infer_dataset(model, ds, device)
                del model
                delta_sp = power(sr - ref).to(device)
                sr_sp = power(sr).to(device)
                delta_mean = delta_sp.mean(0)
                actual_rad[proxy] = normalized_radial(delta_mean.cpu().numpy(), masks.numpy())
                targets = {"delta": (delta_mean, delta_sp),
                           "excess": (excess(sr_sp.mean(0), hr_sp.mean(0)), excess(sr_sp, hr_sp))}
                actual[dataset][regime][proxy] = {
                    name: score(peaks[proxy], top50(mean, rings, valid)[0], top50(per_img, rings, valid), peaks[proxy])
                    for name, (mean, per_img) in targets.items()}
            semantic, perceptual = "deeplabv3_r50", "lpips_vgg"
            diff = actual_rad[semantic] - actual_rad[perceptual]
            cross[dataset][regime] = {method: safe_spearman(pr[semantic][method] - pr[perceptual][method], diff)
                                      for method in pr[semantic]}
            for method in ("v_phi", "v_mix_normalized"):
                selected = {proxy: method if info2[proxy]["cos_sqrt_vfid_sqrt_vphi"] < DEMO_THRESHOLD else BASE
                            for proxy in PROXIES}
                cross[dataset][regime][f"diagnostic_gate_{method}"] = safe_spearman(
                    pr[semantic][selected[semantic]] - pr[perceptual][selected[perceptual]], diff)
            print(f"{arch} {dataset} {regime}: evaluated", flush=True)
    dump_json(out / f"{arch}.json", {"original_files": original_files, "external": external_meta,
              "exp2": info2, "exp3": info3, "top50": actual, "cross_proxy": cross})


def collect(out):
    shards = {arch: json.loads((out / f"{arch}.json").read_text()) for arch in ARCHS}
    first = shards[ARCHS[0]]
    assert all(shard["external"] == first["external"] and shard["original_files"] == first["original_files"]
               for shard in shards.values())
    for exp, stem in ((2, "precond_trigger"), (3, "external_calib")):
        exclude = (lambda name: name == "external_m2_adam") if exp == 2 else (
            lambda name: name not in (BASE, "external_m2_adam"))
        results = {}
        cells = []
        for arch, shard in shards.items():
            cross = {ds: {reg: {method: value for method, value in vals.items() if not exclude(method)}
                          for reg, vals in regs.items()} for ds, regs in shard["cross_proxy"].items()}
            cells.extend(vals for regs in cross.values() for vals in regs.values())
            top = shard["top50"]
            for regs in top.values():
                for proxies in regs.values():
                    for targets in proxies.values():
                        for methods in targets.values():
                            for name in list(methods):
                                if exclude(name):
                                    del methods[name]
            results[arch] = {"probes": shard[f"exp{exp}"], "top50": top, "cross_proxy_spearman": cross}
        shards = {arch: json.loads((out / f"{arch}.json").read_text()) for arch in ARCHS}
        config = {"alpha": ALPHA, "eps": EPS, "calibration_batch_sizes": [4] * 4,
                  "crop_size": 256, "tf32": False, "fft": "16px trim, Hann, RGB-summed power",
                  "original_calibration_ids": first["original_files"], "n_eval_per_dataset": 100,
                  "top50": "32-ring median deradialization, exclude DC radius <= 4; excess = ReLU(log(S_SR/S_HR)); mean-spectrum excess uses pooled powers",
                  "bootstrap": {"n": 2000, "seed": SEED, "confidence": 0.95, "unit": "paired image"},
                  "cross_proxy": "Spearman of DeepLab minus LPIPS, after sum-normalizing 32 raw radial band means per proxy; actual target is Delta power"}
        if exp == 2:
            config.update(v_mix_normalization="divide each moment by global parameter mean, then take 50/50 mixture",
                          diagnostic_gate={"cosine_below": DEMO_THRESHOLD, "status": "Illustrative fixed threshold; not validated or optimized on these cells."})
        else:
            config["external_calibration"] = first["external"]
        dump_json(out.parent / f"exp{exp}_{stem}.json", {"protocol": config, "results": results,
                  "cross_proxy_summary": describe_rho(cells)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arch", choices=(*ARCHS, "collect"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bsd", type=Path,
                        default=DEFAULT_DATA_ROOT / "audit_inputs/BSDS300/images/test")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.arch == "collect":
        collect(args.output)
    else:
        run_arch(args.arch, args.output, args.bsd)
