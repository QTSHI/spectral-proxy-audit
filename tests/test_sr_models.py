"""Unit tests for SR model wrappers including RRDBNetX4."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sr_models import RRDBNetX4, compute_psnr  # noqa: E402


def test_rrdbnet_x4_forward_and_backward_shape() -> None:
    torch.manual_seed(0)
    model = RRDBNetX4(in_nc=3, out_nc=3, nf=8, nb=1, gc=4)
    x = torch.rand(2, 3, 16, 16, requires_grad=True)
    y = model(x)
    assert y.shape == (2, 3, 64, 64)
    assert torch.isfinite(y).all()
    loss = y.square().mean()
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_compute_psnr_identity_and_known_mse() -> None:
    a = torch.full((2, 3, 8, 8), 0.5)
    b = torch.full((2, 3, 8, 8), 0.6)
    psnr = compute_psnr(a, b)
    assert psnr.shape == (2,)
    assert torch.allclose(psnr, torch.full((2,), 20.0), atol=1e-4)
