"""Unit tests for pre-registered blind spectral probe (Phase I Day 1-2)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from blind_spectral_probe import (  # noqa: E402
    ExactRollbackContext,
    compute_band_metrics,
    compute_windowed_power_spectrum,
    make_radial_band_masks,
    run_blind_probe,
    save_prediction_lock,
    verify_prediction_lock,
)


class _StochasticConvNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 3, 3, padding=1)
        self.register_buffer("step_buf", torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.step_buf.add_(1.0)
        noise = torch.randn_like(x) * 0.05
        return self.conv(x) + noise


def test_exact_rollback_params_optimizer_rng() -> None:
    torch.manual_seed(42)
    model = _StochasticConvNet()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    x = torch.rand(2, 3, 16, 16)

    # Warm up 1 optimizer step to populate state
    loss0 = model(x).square().mean()
    loss0.backward()
    opt.step()
    opt.zero_grad()

    snap_state = torch.get_rng_state()
    with torch.no_grad():
        ref_out = model(x).clone()
    torch.set_rng_state(snap_state)

    with ExactRollbackContext(model, opt, disable_tf32=False) as ctx:
        for _ in range(3):
            loss = model(x).square().mean()
            loss.backward()
            opt.step()
            opt.zero_grad()
        stats = ctx.restore_all_and_verify()

    assert stats["max_abs_param_diff"] == 0.0
    assert stats["max_abs_buffer_diff"] == 0.0
    with torch.no_grad():
        after_out = model(x)
    assert float((after_out - ref_out).abs().max().item()) == 0.0


def test_white_probe_and_step_invariance() -> None:
    torch.manual_seed(123)
    net = nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(8, 3 * 4, 3, padding=1),
        nn.PixelShuffle(2),
    )
    batches = [(torch.rand(2, 3, 16, 16), torch.rand(2, 3, 32, 32)) for _ in range(2)]
    res = run_blind_probe(
        net,
        batches,
        forward_fn=lambda m, b: m(b[0]),
        fidelity_loss_fn=lambda x, b: F.l1_loss(x, b[1]),
        proxy_loss_fn=lambda x, b: (x[:, :, ::2, ::2] - x[:, :, 1::2, 1::2]).square().mean(),
        get_hr_fn=lambda b: b[1],
        alpha=1e-4,
        hutchinson_samples=8,
        border_trim=2,
    )
    assert res.metadata["step_invariance_cos_alpha_01alpha"] > 0.999
    assert res.metadata["rollback"]["max_abs_param_diff"] == 0.0
    assert res.metadata["rollback"]["max_abs_output_diff"] == 0.0
    assert np.isfinite(res.predictors["B4_G_white"]).all()
    assert float(res.predictors["B4_G_white"].sum()) > 0.0


def test_warmed_up_adam_avoids_sign_degeneracy() -> None:
    """Linear model with orthogonal feature channels: warmed-up Adam must differ from sign(g) and scale with w."""
    torch.manual_seed(7)
    net = nn.Conv2d(3, 3, 1, bias=False)
    batches = [(torch.rand(2, 3, 16, 16), torch.rand(2, 3, 16, 16))]

    res_w1 = run_blind_probe(
        net,
        batches,
        forward_fn=lambda m, b: m(b[0]),
        fidelity_loss_fn=lambda x, b: F.l1_loss(x, b[1]),
        proxy_loss_fn=lambda x, b: 1.0 * x.square().mean(),
        get_hr_fn=lambda b: b[1],
        hutchinson_samples=4,
    )
    res_w2 = run_blind_probe(
        net,
        batches,
        forward_fn=lambda m, b: m(b[0]),
        fidelity_loss_fn=lambda x, b: F.l1_loss(x, b[1]),
        proxy_loss_fn=lambda x, b: 3.0 * x.square().mean(),
        get_hr_fn=lambda b: b[1],
        hutchinson_samples=4,
    )
    # Scaling proxy loss by 3x scales power spectrum by ~9x (whereas sign(g) would give 1x)
    ratio = float(res_w2.predictors["M2_D_step_adam"].sum() / res_w1.predictors["M2_D_step_adam"].sum())
    assert abs(ratio - 9.0) < 0.2


def test_hann_window_suppresses_boundary_cross() -> None:
    """A smooth non-periodic linear ramp produces strong '+' axis leakage without windowing."""
    h, w = 64, 64
    yy, xx = torch.meshgrid(torch.linspace(0, 1, h), torch.linspace(0, 1, w), indexing="ij")
    ramp = (0.7 * yy + 0.3 * xx)[None, None].repeat(1, 3, 1, 1)

    p_none = compute_windowed_power_spectrum(ramp, window="none")[0]
    p_hann = compute_windowed_power_spectrum(ramp, window="hann")[0]

    # Measure high-freq axial cross energy (excluding DC +/- 3 px)
    cy, cx = h // 2, w // 2
    axis_mask = torch.zeros((h, w), dtype=torch.bool)
    axis_mask[cy, :] = True
    axis_mask[:, cx] = True
    axis_mask[cy - 3 : cy + 4, cx - 3 : cx + 4] = False

    cross_frac_none = float(p_none[axis_mask].sum() / p_none.sum())
    cross_frac_hann = float(p_hann[axis_mask].sum() / p_hann.sum())
    assert cross_frac_hann < 0.2 * cross_frac_none


def test_band_metrics_identity_and_excess() -> None:
    torch.manual_seed(9)
    h, w = 32, 32
    band_masks = make_radial_band_masks(h, w, n_bands=6)

    # Smooth natural-like HR
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij")
    x_hr = torch.exp(-(yy.square() + xx.square()) * 4.0)[None, None].repeat(4, 3, 1, 1)
    x_0 = 0.6 * x_hr  # under-recovered baseline

    # Case A: plausible restoration (closer to x_hr, no off-manifold spike)
    x_plausible = 0.9 * x_hr
    m_plaus = compute_band_metrics(x_plausible, x_0, x_hr, band_masks, window="none")
    assert m_plaus["identity_max_err"] < 1e-5
    assert np.all(m_plaus["E_b"] <= 1e-6)

    # Case B: off-manifold checkerboard injection
    cb = torch.ones((1, 1, h, w))
    cb[:, :, ::2, 1::2] = -1.0
    cb[:, :, 1::2, ::2] = -1.0
    x_hack = x_0 + 0.5 * cb
    m_hack = compute_band_metrics(x_hack, x_0, x_hr, band_masks, window="none")
    assert m_hack["identity_max_err"] < 1e-5
    assert float(m_hack["E_b"][-1]) > 0.0
    assert float(m_hack["H_b"][-1]) > 0.0


def test_prediction_lock_sha256_and_tamper_detection(tmp_path: Path) -> None:
    net = nn.Conv2d(3, 3, 3, padding=1)
    batches = [(torch.rand(1, 3, 16, 16), torch.rand(1, 3, 16, 16))]
    res = run_blind_probe(
        net,
        batches,
        forward_fn=lambda m, b: m(b[0]),
        fidelity_loss_fn=lambda x, b: F.l1_loss(x, b[1]),
        proxy_loss_fn=lambda x, b: x.square().mean(),
        get_hr_fn=lambda b: b[1],
        hutchinson_samples=2,
    )
    save_prediction_lock(tmp_path, res, extra_meta={"tag": "unit"})
    meta = verify_prediction_lock(tmp_path)
    assert meta["tag"] == "unit"

    # Tamper 1 byte in metadata.json
    meta_path = tmp_path / "metadata.json"
    txt = meta_path.read_text()
    meta_path.write_text(txt.replace("unit", "hack"))
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        verify_prediction_lock(tmp_path)
