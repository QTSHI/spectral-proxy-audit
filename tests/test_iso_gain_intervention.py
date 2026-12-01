"""Unit tests for Week 2 Gate 2 Iso-Proxy-Gain interventions."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from iso_gain_intervention import (  # noqa: E402
    SpectralGradientController,
    _GradTransformFn,
    _interpolate_at_x,
    build_isolated_harmonic_notch,
    focal_frequency_loss,
)


def test_c3_exact_norm_match_to_c4b() -> None:
    torch.manual_seed(0)
    g = torch.randn(2, 3, 64, 64)
    c4b = SpectralGradientController("C4b_ema_azim", 64, 64, torch.device("cpu"), tau=2.0)
    c3 = SpectralGradientController("C3_norm_match", 64, 64, torch.device("cpu"), tau=2.0)

    out_c4b = c4b.transform_grad(g)
    out_c3 = c3.transform_grad(g)

    assert abs(float(out_c3.norm().item()) - float(out_c4b.norm().item())) < 1e-4
    # C3 must preserve exact direction of g (cosine similarity == 1.0)
    cos = float((out_c3.flatten() @ g.flatten()) / (out_c3.norm() * g.norm()))
    assert cos > 0.99999


def test_harmonic_notch_preserves_cardinal_axes() -> None:
    notch = build_isolated_harmonic_notch(64, 64, strides=(2, 4), window_size=8, sigma=1.5, attenuation=0.9)
    # Non-Nyquist cardinal axes (e.g. horizontal/vertical edges at mid frequency) must remain ~1.0
    assert float(notch[32, 44].item()) > 0.99
    assert float(notch[44, 32].item()) > 0.99
    # Isolated PixelShuffle/Swin harmonic intersection (+pi/2, +pi/2) -> (48, 48) must be strongly attenuated
    assert float(notch[48, 48].item()) < 0.2


def test_grad_transform_autograd_hook_forward_identity() -> None:
    x = torch.randn(2, 3, 64, 64, requires_grad=True)
    ctrl = SpectralGradientController("C4c_harmonic_notch", 64, 64, torch.device("cpu"))
    y = _GradTransformFn.apply(x, ctrl)
    assert float((y - x).abs().max().item()) == 0.0
    (y.square().sum()).backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_ffl_and_interpolation() -> None:
    a = torch.rand(2, 3, 32, 32)
    b = torch.rand(2, 3, 32, 32)
    assert float(focal_frequency_loss(a, a).item()) == 0.0
    assert float(focal_frequency_loss(a, b).item()) > 0.0
    assert abs(_interpolate_at_x([0.1, 0.2, 0.3], [27.0, 26.0, 25.0], 0.15) - 26.5) < 1e-6
    assert _interpolate_at_x([0.1, 0.2], [27.0, 26.0], 0.5) is None
