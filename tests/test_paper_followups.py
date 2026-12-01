"""Synthetic checks for the frozen-probe and VOC follow-up metrics."""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from blind_spectral_probe import deradialize_spectrum, make_radial_band_masks
from eval_spectral_prediction import topk_peak_metrics
from run_paper_spectral_followups import bitwise_equal, top50
from run_paper_voc_audit import paired_stats, per_image_confusion, segmentation_metrics


def test_batch_top50_agrees_with_paper_metric():
    generator = torch.Generator().manual_seed(997)
    spectra = torch.rand(3, 48, 48, generator=generator)
    rings = make_radial_band_masks(48, 48, n_bands=32)
    coords = torch.arange(48) - 24
    valid = (coords[:, None].square() + coords[None, :].square() > 16).flatten()
    peaks = top50(spectra, rings, valid)
    ref = [deradialize_spectrum(spectrum).numpy() for spectrum in spectra]
    for idx in range(1, len(ref)):
        expected = topk_peak_metrics(ref[0], ref[idx], k=50)["precision_at_k"]
        assert np.isin(peaks[0], peaks[idx]).mean() == expected


def test_bitwise_rollback_check_distinguishes_signed_zero():
    assert not bitwise_equal(torch.tensor(0.0), torch.tensor(-0.0))


def test_voc_confusion_and_bootstrap_ignore_void_pixels():
    labels = torch.tensor([[[0, 1, 255]], [[1, 1, 255]]])
    base = per_image_confusion(labels, torch.tensor([[[0, 0, 2]], [[1, 1, 2]]]))
    arm = per_image_confusion(labels, torch.tensor([[[0, 1, 1]], [[1, 1, 0]]]))
    assert segmentation_metrics(base.sum(0)) == ((1 / 2 + 2 / 3) / 2, 3 / 4)
    assert segmentation_metrics(arm.sum(0)) == (1, 1)
    common = {"mean_entropy_nats": np.array([1, 2]), "kl_hr_to_prediction": np.array([1, 2])}
    draws = np.array([[1, 1], [0, 2], [2, 0]])
    stats = paired_stats(dict(confusion=arm, **common), dict(confusion=base, **common), draws)
    assert stats["delta_pixel_acc"]["point"] == 0.25
    assert stats["delta_entropy_nats"]["point"] == stats["delta_kl_percent_of_w0"]["point"] == 0
