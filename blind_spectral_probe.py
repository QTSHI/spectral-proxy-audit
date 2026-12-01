#!/usr/bin/env python3
"""Pre-registered blind spectral probe with exact bitwise rollback (Phase I Day 1-2).

Computes B1-B5, M1 (R_prod), and M2 (D_step SGD & warmed-up second-moment Adam)
at initialization without modifying model weights, optimizer state, or RNG state,
and exports a SHA-256 pre-registration lock bundle.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _snapshot_rng() -> dict[str, Any]:
    state: dict[str, Any] = {
        "py_random": random.getstate(),
        "np_random": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    return state


def _restore_rng(state: dict[str, Any]) -> None:
    random.setstate(state["py_random"])
    np.random.set_state(state["np_random"])
    torch.set_rng_state(state["torch_cpu"])
    if state["torch_cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda"])


class ExactRollbackContext:
    """Context manager guaranteeing zero-error restoration of model, optimizer, RNG, and TF32."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        *,
        disable_tf32: bool = True,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.disable_tf32 = bool(disable_tf32)
        self._param_snap: dict[str, Tensor] = {}
        self._buffer_snap: dict[str, Tensor] = {}
        self._opt_snap: Optional[dict[str, Any]] = None
        self._rng_snap: Optional[dict[str, Any]] = None
        self._prev_matmul_tf32: Optional[bool] = None
        self._prev_cudnn_tf32: Optional[bool] = None

    def __enter__(self) -> "ExactRollbackContext":
        if self.disable_tf32 and torch.cuda.is_available():
            self._prev_matmul_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
            self._prev_cudnn_tf32 = bool(torch.backends.cudnn.allow_tf32)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        self._param_snap = {k: v.detach().clone() for k, v in self.model.named_parameters()}
        self._buffer_snap = {k: v.detach().clone() for k, v in self.model.named_buffers()}
        if self.optimizer is not None:
            self._opt_snap = copy.deepcopy(self.optimizer.state_dict())
        self._rng_snap = _snapshot_rng()
        return self

    def restore_rng(self) -> None:
        if self._rng_snap is not None:
            _restore_rng(self._rng_snap)

    def restore_model_params(self) -> None:
        with torch.no_grad():
            for k, p in self.model.named_parameters():
                p.copy_(self._param_snap[k])
            for k, b in self.model.named_buffers():
                b.copy_(self._buffer_snap[k])

    def restore_all_and_verify(self, *, restore_tf32: bool = True) -> dict[str, float]:
        self.restore_model_params()
        if self.optimizer is not None and self._opt_snap is not None:
            self.optimizer.load_state_dict(copy.deepcopy(self._opt_snap))
        self.restore_rng()

        if restore_tf32 and self.disable_tf32 and torch.cuda.is_available():
            if self._prev_matmul_tf32 is not None:
                torch.backends.cuda.matmul.allow_tf32 = self._prev_matmul_tf32
            if self._prev_cudnn_tf32 is not None:
                torch.backends.cudnn.allow_tf32 = self._prev_cudnn_tf32

        max_param_diff = 0.0
        for k, p in self.model.named_parameters():
            diff = float((p.detach() - self._param_snap[k]).abs().max().item())
            max_param_diff = max(max_param_diff, diff)

        max_buf_diff = 0.0
        for k, b in self.model.named_buffers():
            diff = float((b.detach() - self._buffer_snap[k]).abs().max().item())
            max_buf_diff = max(max_buf_diff, diff)

        if max_param_diff != 0.0 or max_buf_diff != 0.0:
            raise AssertionError(
                f"Rollback verification failed: max_param_diff={max_param_diff}, max_buf_diff={max_buf_diff}"
            )
        return {"max_abs_param_diff": max_param_diff, "max_abs_buffer_diff": max_buf_diff}

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.restore_all_and_verify()


def _rgb_to_y(x: Tensor) -> Tensor:
    if x.shape[1] == 1:
        return x
    if x.shape[1] != 3:
        return x.mean(dim=1, keepdim=True)
    w = x.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
    return (x * w).sum(dim=1, keepdim=True)


def _crop_border(x: Tensor, border_trim: int) -> Tensor:
    if border_trim <= 0:
        return x
    if x.shape[-2] <= 2 * border_trim or x.shape[-1] <= 2 * border_trim:
        raise ValueError(f"border_trim={border_trim} too large for shape {tuple(x.shape)}")
    return x[..., border_trim:-border_trim, border_trim:-border_trim]


def compute_windowed_fft2(
    x: Tensor,
    *,
    border_trim: int = 0,
    window: str = "hann",
    subtract_mean: bool = True,
    color_mode: str = "rgb_sum",
) -> Tensor:
    """Compute shifted orthonormal 2D FFT of cropped, windowed tensor [B, C', H', W']."""
    if x.ndim != 4:
        raise ValueError(f"Expected 4D tensor [B,C,H,W], got {tuple(x.shape)}")
    x_in = x.float()
    if color_mode == "y_channel":
        x_in = _rgb_to_y(x_in)
    elif color_mode != "rgb_sum":
        raise ValueError(f"Unknown color_mode={color_mode!r}")

    x_in = _crop_border(x_in, border_trim)
    if subtract_mean:
        x_in = x_in - x_in.mean(dim=(-2, -1), keepdim=True)

    h, w = x_in.shape[-2:]
    if window == "hann":
        wy = torch.hann_window(h, periodic=False, device=x_in.device, dtype=x_in.dtype)
        wx = torch.hann_window(w, periodic=False, device=x_in.device, dtype=x_in.dtype)
        win2d = torch.outer(wy, wx)
        x_in = x_in * win2d[None, None]
    elif window == "none":
        pass
    else:
        raise ValueError(f"Unknown window={window!r}")

    return torch.fft.fftshift(torch.fft.fft2(x_in, norm="ortho"), dim=(-2, -1))


def compute_windowed_power_spectrum(
    x: Tensor,
    *,
    border_trim: int = 0,
    window: str = "hann",
    subtract_mean: bool = True,
    color_mode: str = "rgb_sum",
) -> Tensor:
    """Compute channel-summed 2D power spectrum [B, H', W']."""
    fft = compute_windowed_fft2(
        x,
        border_trim=border_trim,
        window=window,
        subtract_mean=subtract_mean,
        color_mode=color_mode,
    )
    return fft.abs().square().sum(dim=1)


def _normalized_freq_grid(h: int, w: int, device: Optional[torch.device] = None) -> tuple[Tensor, Tensor, Tensor]:
    ky = (torch.arange(h, device=device, dtype=torch.float32) - (h // 2)) / max(h / 2.0, 1.0)
    kx = (torch.arange(w, device=device, dtype=torch.float32) - (w // 2)) / max(w / 2.0, 1.0)
    yy, xx = torch.meshgrid(ky, kx, indexing="ij")
    rr = torch.sqrt(yy.square() + xx.square())
    return yy, xx, rr


def make_radial_band_masks(h: int, w: int, n_bands: int = 8, device: Optional[torch.device] = None) -> Tensor:
    """Return disjoint radial ring masks [n_bands, H, W] covering [0, sqrt(2)]."""
    _, _, rr = _normalized_freq_grid(h, w, device=device)
    edges = torch.linspace(0.0, math.sqrt(2.0) + 1e-6, n_bands + 1, device=device)
    masks = []
    for i in range(n_bands):
        if i == 0:
            m = (rr >= edges[i]) & (rr <= edges[i + 1])
        else:
            m = (rr > edges[i]) & (rr <= edges[i + 1])
        masks.append(m)
    return torch.stack(masks, dim=0)


def make_radial_prior_b1(h: int, w: int, power: float = 2.0, device: Optional[torch.device] = None) -> Tensor:
    """B1: monotonic radial high-frequency ill-posedness prior."""
    _, _, rr = _normalized_freq_grid(h, w, device=device)
    return rr.clamp_min(1e-6).pow(power)


def make_harmonic_prior_b2(
    h: int,
    w: int,
    *,
    strides: tuple[int, ...] = (2, 4),
    window_size: Optional[int] = None,
    sigma: float = 1.5,
    device: Optional[torch.device] = None,
) -> Tensor:
    """B2: continuous Gaussian lattice prior at upsampling stride & Swin window harmonics."""
    yy_px, xx_px = torch.meshgrid(
        torch.arange(h, device=device, dtype=torch.float32) - (h // 2),
        torch.arange(w, device=device, dtype=torch.float32) - (w // 2),
        indexing="ij",
    )
    centers_y: set[float] = set()
    centers_x: set[float] = set()
    for s in strides:
        for k in range(-s // 2, s // 2 + 1):
            if k == 0:
                continue
            centers_y.add(k * h / float(s))
            centers_x.add(k * w / float(s))
    if window_size is not None and window_size > 1:
        for k in range(-window_size // 2, window_size // 2 + 1):
            if k == 0:
                continue
            centers_y.add(k * h / float(window_size))
            centers_x.add(k * w / float(window_size))

    prior = torch.zeros((h, w), device=device, dtype=torch.float32)
    inv_2s2 = 1.0 / (2.0 * float(sigma) ** 2)
    for cy in centers_y:
        for cx in centers_x:
            dist2 = (yy_px - cy).square() + (xx_px - cx).square()
            prior = prior + torch.exp(-dist2 * inv_2s2)
    # Also include axial harmonics for window/stride grid lines
    for cy in centers_y:
        prior = prior + 0.5 * torch.exp(-(yy_px - cy).square() * inv_2s2)
    for cx in centers_x:
        prior = prior + 0.5 * torch.exp(-(xx_px - cx).square() * inv_2s2)
    return prior


def deradialize_spectrum(spec_2d: Tensor, n_rings: int = 32, eps: float = 1e-12) -> Tensor:
    """Divide 2D spectrum [H, W] by per-ring azimuthal median to remove 1/f^alpha decay."""
    if spec_2d.ndim != 2:
        raise ValueError(f"Expected 2D spectrum [H, W], got {tuple(spec_2d.shape)}")
    h, w = spec_2d.shape
    ring_masks = make_radial_band_masks(h, w, n_bands=n_rings, device=spec_2d.device)
    bg = torch.ones_like(spec_2d)
    for m in ring_masks:
        if bool(m.any()):
            med = torch.median(spec_2d[m]).clamp_min(eps)
            bg[m] = med
    return spec_2d / bg


def compute_band_metrics(
    x_w: Tensor,
    x_0: Tensor,
    x_hr: Tensor,
    band_masks: Tensor,
    *,
    border_trim: int = 0,
    window: str = "hann",
    subtract_mean: bool = True,
    color_mode: str = "rgb_sum",
    eps: float = 1e-12,
) -> dict[str, np.ndarray | float]:
    """Compute C_b, H_b, E_b, gamma_b and verify H_b = C_b + 2*Cov_b identity."""
    f_w = compute_windowed_fft2(
        x_w, border_trim=border_trim, window=window, subtract_mean=subtract_mean, color_mode=color_mode
    )
    f_0 = compute_windowed_fft2(
        x_0, border_trim=border_trim, window=window, subtract_mean=subtract_mean, color_mode=color_mode
    )
    f_hr = compute_windowed_fft2(
        x_hr, border_trim=border_trim, window=window, subtract_mean=subtract_mean, color_mode=color_mode
    )

    f_delta = f_w - f_0
    f_e0 = f_0 - f_hr
    f_ew = f_w - f_hr

    n_bands = band_masks.shape[0]
    c_b = np.zeros(n_bands, dtype=np.float64)
    h_b = np.zeros(n_bands, dtype=np.float64)
    e_b = np.zeros(n_bands, dtype=np.float64)
    cov_b = np.zeros(n_bands, dtype=np.float64)
    gamma_b = np.zeros(n_bands, dtype=np.float64)

    for i in range(n_bands):
        m = band_masks[i][None, None]
        cb_i = float((f_delta.abs().square() * m).sum(dim=(1, 2, 3)).mean().item())
        hb_i = float(((f_ew.abs().square() - f_e0.abs().square()) * m).sum(dim=(1, 2, 3)).mean().item())
        eb_i = float(((f_w.abs().square() - f_hr.abs().square()) * m).sum(dim=(1, 2, 3)).mean().item())
        cross_i = float((((f_delta.conj() * f_e0).real) * m).sum(dim=(1, 2, 3)).mean().item())
        c_b[i] = cb_i
        h_b[i] = hb_i
        e_b[i] = eb_i
        cov_b[i] = cross_i
        gamma_b[i] = (hb_i - cb_i) / max(cb_i, eps)

    identity_max_err = float(np.max(np.abs(h_b - (c_b + 2.0 * cov_b))))
    return {
        "C_b": c_b,
        "H_b": h_b,
        "E_b": e_b,
        "gamma_b": gamma_b,
        "cov_b": cov_b,
        "identity_max_err": identity_max_err,
    }


def _cosine_similarity(a: Tensor, b: Tensor, eps: float = 1e-12) -> float:
    af = a.reshape(-1).double()
    bf = b.reshape(-1).double()
    denom = (af.norm() * bf.norm()).clamp_min(eps)
    return float((af @ bf / denom).item())


def _central_diff_step_spectrum(
    model: nn.Module,
    params: list[nn.Parameter],
    direction: list[Tensor],
    batches: Sequence[Any],
    forward_fn: Callable[[nn.Module, Any], Tensor],
    rng_snap: dict[str, Any],
    *,
    alpha: float,
    border_trim: int,
    window: str,
    color_mode: str,
) -> Tensor:
    """Compute central-difference output change power spectrum along direction."""
    dir_norm = math.sqrt(sum(float(d.double().square().sum().item()) for d in direction))
    if dir_norm == 0.0:
        raise ValueError("Probe direction has zero norm")
    eps_step = float(alpha) / dir_norm

    orig = [p.detach().clone() for p in params]
    try:
        # theta + eps * u
        with torch.no_grad():
            for p, p0, d in zip(params, orig, direction):
                p.copy_(p0 + eps_step * d)
        _restore_rng(rng_snap)
        plus_outs = [forward_fn(model, b).detach() for b in batches]

        # theta - eps * u
        with torch.no_grad():
            for p, p0, d in zip(params, orig, direction):
                p.copy_(p0 - eps_step * d)
        _restore_rng(rng_snap)
        minus_outs = [forward_fn(model, b).detach() for b in batches]
    finally:
        with torch.no_grad():
            for p, p0 in zip(params, orig):
                p.copy_(p0)

    specs = []
    for xp, xm in zip(plus_outs, minus_outs):
        # Scale by dir_norm / (2 * eps_step) = dir_norm^2 / (2 * alpha) so magnitude matches J J^T g
        delta = (xp - xm) / (2.0 * eps_step)
        specs.append(
            compute_windowed_power_spectrum(
                delta, border_trim=border_trim, window=window, subtract_mean=True, color_mode=color_mode
            ).mean(dim=0)
        )
    return torch.stack(specs, dim=0).mean(dim=0)


@dataclass
class ProbeResult:
    predictors: dict[str, np.ndarray]
    band_masks: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)


def run_blind_probe(
    model: nn.Module,
    batches: Sequence[Any],
    forward_fn: Callable[[nn.Module, Any], Tensor],
    fidelity_loss_fn: Callable[[Tensor, Any], Tensor],
    proxy_loss_fn: Callable[[Tensor, Any], Tensor],
    get_hr_fn: Callable[[Any], Tensor],
    *,
    alpha: float = 1e-4,
    hutchinson_samples: int = 16,
    border_trim: int = 0,
    window: str = "hann",
    color_mode: str = "rgb_sum",
    n_bands: int = 8,
    strides: tuple[int, ...] = (2, 4),
    window_size: Optional[int] = None,
    harmonic_sigma: float = 1.5,
    adam_eps: float = 1e-8,
    seed: int = 20261130,
) -> ProbeResult:
    """Run B1-B5, M1, M2_sgd, M2_adam with exact rollback and SHA-256-ready outputs."""
    if len(batches) == 0:
        raise ValueError("batches must be non-empty")

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("Model has no trainable parameters (requires_grad=True)")

    t_start = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    with ExactRollbackContext(model, disable_tf32=True) as ctx:
        rng_snap = _snapshot_rng()
        with torch.no_grad():
            x0_ref = forward_fn(model, batches[0]).detach().clone()

        # Accumulate B3 (P_Phi), B5 (initial residual), v_fid (warmed-up Adam 2nd moment), and proxy param grad
        p_phi_list: list[Tensor] = []
        b5_list: list[Tensor] = []
        v_fid = [torch.zeros_like(p, dtype=torch.float32) for p in params]
        g_proxy_acc = [torch.zeros_like(p, dtype=torch.float32) for p in params]
        n_batches = len(batches)

        for b in batches:
            _restore_rng(rng_snap)
            model.zero_grad(set_to_none=True)
            x_hat = forward_fn(model, b)
            l_fid = fidelity_loss_fn(x_hat, b)
            g_fid_params = torch.autograd.grad(l_fid, params, retain_graph=False, allow_unused=True)
            for acc, g in zip(v_fid, g_fid_params):
                if g is not None:
                    acc.add_(g.detach().float().square() / float(n_batches))

            _restore_rng(rng_snap)
            model.zero_grad(set_to_none=True)
            x_hat = forward_fn(model, b)
            x_hat.retain_grad()
            l_proxy = proxy_loss_fn(x_hat, b)
            g_proxy_params = torch.autograd.grad(l_proxy, params, retain_graph=False, allow_unused=True)
            for acc, g in zip(g_proxy_acc, g_proxy_params):
                if g is not None:
                    acc.add_(g.detach().float() / float(n_batches))

            # Input-space proxy gradient via autograd.grad on x_hat
            _restore_rng(rng_snap)
            x_det = x_hat.detach().requires_grad_(True)
            l_proxy_in = proxy_loss_fn(x_det, b)
            (g_phi_x,) = torch.autograd.grad(l_proxy_in, x_det)
            p_phi_list.append(
                compute_windowed_power_spectrum(
                    g_phi_x.detach(),
                    border_trim=border_trim,
                    window=window,
                    subtract_mean=True,
                    color_mode=color_mode,
                ).mean(dim=0)
            )
            hr = get_hr_fn(b).detach()
            b5_list.append(
                compute_windowed_power_spectrum(
                    hr - x_hat.detach(),
                    border_trim=border_trim,
                    window=window,
                    subtract_mean=True,
                    color_mode=color_mode,
                ).mean(dim=0)
            )

        b3_p_phi = torch.stack(p_phi_list, dim=0).mean(dim=0)
        b5_resid = torch.stack(b5_list, dim=0).mean(dim=0)
        h_spec, w_spec = b3_p_phi.shape

        b1_radial = make_radial_prior_b1(h_spec, w_spec, device=b3_p_phi.device)
        b2_harmonic = make_harmonic_prior_b2(
            h_spec,
            w_spec,
            strides=strides,
            window_size=window_size,
            sigma=harmonic_sigma,
            device=b3_p_phi.device,
        )
        band_masks = make_radial_band_masks(h_spec, w_spec, n_bands=n_bands, device=b3_p_phi.device)

        # B4: Linear Hutchinson white-noise probe L_white = <x_hat, xi> (never MSE)
        b4_specs: list[Tensor] = []
        gen = torch.Generator(device=x0_ref.device).manual_seed(seed + 101)
        for _ in range(hutchinson_samples):
            g_white_acc = [torch.zeros_like(p, dtype=torch.float32) for p in params]
            for b in batches:
                _restore_rng(rng_snap)
                model.zero_grad(set_to_none=True)
                x_hat = forward_fn(model, b)
                xi = torch.randn(x_hat.shape, generator=gen, device=x_hat.device, dtype=x_hat.dtype)
                g_w_params = torch.autograd.grad(
                    (x_hat * xi).sum(), params, retain_graph=False, allow_unused=True
                )
                for acc, g in zip(g_white_acc, g_w_params):
                    if g is not None:
                        acc.add_(g.detach().float() / float(n_batches))
            b4_specs.append(
                _central_diff_step_spectrum(
                    model,
                    params,
                    g_white_acc,
                    batches,
                    forward_fn,
                    rng_snap,
                    alpha=alpha,
                    border_trim=border_trim,
                    window=window,
                    color_mode=color_mode,
                )
            )
        b4_white = torch.stack(b4_specs, dim=0).mean(dim=0)

        # M1: Product approximation G_theta^white * P_Phi
        m1_prod = b4_white * b3_p_phi

        # M2_sgd: Direct 1-step SGD response & step-size invariance check (alpha vs 0.1*alpha)
        m2_sgd = _central_diff_step_spectrum(
            model,
            params,
            g_proxy_acc,
            batches,
            forward_fn,
            rng_snap,
            alpha=alpha,
            border_trim=border_trim,
            window=window,
            color_mode=color_mode,
        )
        m2_sgd_small = _central_diff_step_spectrum(
            model,
            params,
            g_proxy_acc,
            batches,
            forward_fn,
            rng_snap,
            alpha=0.1 * alpha,
            border_trim=border_trim,
            window=window,
            color_mode=color_mode,
        )
        step_invariance_cos = _cosine_similarity(m2_sgd, m2_sgd_small)

        # M2_adam: Warmed-up second-moment preconditioned 1-step Adam response
        u_adam = [g / (v.sqrt() + adam_eps) for g, v in zip(g_proxy_acc, v_fid)]
        m2_adam = _central_diff_step_spectrum(
            model,
            params,
            u_adam,
            batches,
            forward_fn,
            rng_snap,
            alpha=alpha,
            border_trim=border_trim,
            window=window,
            color_mode=color_mode,
        )

        rollback_stats = ctx.restore_all_and_verify(restore_tf32=False)
        _restore_rng(rng_snap)
        with torch.no_grad():
            x0_after = forward_fn(model, batches[0]).detach()
        max_output_diff = float((x0_after - x0_ref).abs().max().item())
        if max_output_diff != 0.0:
            raise AssertionError(f"Post-rollback forward output changed: max_output_diff={max_output_diff}")

    elapsed_s = time.perf_counter() - t_start
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated() / (1024.0 ** 2)) if torch.cuda.is_available() else 0.0
    )

    predictors = {
        "B1_radial": b1_radial.cpu().numpy().astype(np.float64),
        "B2_harmonic": b2_harmonic.cpu().numpy().astype(np.float64),
        "B3_P_phi": b3_p_phi.cpu().numpy().astype(np.float64),
        "B4_G_white": b4_white.cpu().numpy().astype(np.float64),
        "B5_init_resid": b5_resid.cpu().numpy().astype(np.float64),
        "M1_R_prod": m1_prod.cpu().numpy().astype(np.float64),
        "M2_D_step_sgd": m2_sgd.cpu().numpy().astype(np.float64),
        "M2_D_step_adam": m2_adam.cpu().numpy().astype(np.float64),
    }
    metadata = {
        "alpha": float(alpha),
        "hutchinson_samples": int(hutchinson_samples),
        "border_trim": int(border_trim),
        "window": window,
        "color_mode": color_mode,
        "n_bands": int(n_bands),
        "strides": list(strides),
        "window_size": window_size,
        "harmonic_sigma": float(harmonic_sigma),
        "step_invariance_cos_alpha_01alpha": float(step_invariance_cos),
        "rollback": {**rollback_stats, "max_abs_output_diff": max_output_diff},
        "elapsed_seconds": float(elapsed_s),
        "peak_vram_mb": float(peak_vram_mb),
    }
    return ProbeResult(predictors=predictors, band_masks=band_masks.cpu().numpy(), metadata=metadata)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def save_prediction_lock(out_dir: str | Path, result: ProbeResult, extra_meta: Optional[dict[str, Any]] = None) -> Path:
    """Save locked_predictions.npz, metadata.json, and prediction_lock.sha256."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    npz_path = out / "locked_predictions.npz"
    meta_path = out / "metadata.json"
    sha_path = out / "prediction_lock.sha256"

    arrays = {**result.predictors, "band_masks": result.band_masks}
    np.savez(npz_path, **arrays)

    meta = dict(result.metadata)
    if extra_meta:
        meta.update(extra_meta)
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False))

    lines = [
        f"{_sha256_file(npz_path)}  locked_predictions.npz",
        f"{_sha256_file(meta_path)}  metadata.json",
    ]
    sha_path.write_text("\n".join(lines) + "\n")
    return sha_path


def verify_prediction_lock(lock_dir: str | Path) -> dict[str, Any]:
    """Verify SHA-256 hashes in prediction_lock.sha256 and return loaded metadata."""
    d = Path(lock_dir)
    sha_path = d / "prediction_lock.sha256"
    if not sha_path.is_file():
        raise RuntimeError(f"Missing lock file: {sha_path}")

    for raw in sha_path.read_text().strip().splitlines():
        expected_hash, fname = raw.split(None, 1)
        fpath = d / fname.strip()
        if not fpath.is_file():
            raise RuntimeError(f"Missing locked artifact: {fpath}")
        actual_hash = _sha256_file(fpath)
        if actual_hash != expected_hash:
            raise RuntimeError(f"SHA-256 mismatch for {fname}: expected {expected_hash}, got {actual_hash}")

    return json.loads((d / "metadata.json").read_text())


def _run_synthetic_cli(out_dir: Path, device: torch.device) -> None:
    torch.manual_seed(0)
    net = nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(16, 3 * 16, 3, padding=1),
        nn.PixelShuffle(4),
    ).to(device)
    batches = [(torch.rand(2, 3, 16, 16, device=device), torch.rand(2, 3, 64, 64, device=device)) for _ in range(2)]
    res = run_blind_probe(
        net,
        batches,
        forward_fn=lambda m, b: m(b[0]),
        fidelity_loss_fn=lambda x, b: F.l1_loss(x, b[1]),
        proxy_loss_fn=lambda x, b: (x[:, :, ::2, ::2] - x[:, :, 1::2, 1::2]).square().mean(),
        get_hr_fn=lambda b: b[1],
        border_trim=4,
        hutchinson_samples=8,
    )
    save_prediction_lock(out_dir, res, extra_meta={"mode": "synthetic"})
    verify_prediction_lock(out_dir)
    print(json.dumps(res.metadata, indent=2))


def _run_v8_sanity_cli(out_dir: Path, device: torch.device, max_cines: int = 2) -> None:
    """Day 1-2 engineering sanity check on read-only regflow_cine_sr v8 weights (NOT a Go gate)."""
    regflow_root = Path("/mnt/disk1/shiquantao/regflow_cine_sr")
    cmrx_hr = Path(
        "/mnt/disk2/shiquantao/cmrx2023_onboard_20261116T150821Z/"
        "stage4_20261116T185657Z/runs/preprocess_CMRX2023_20261116T192855Z/hr"
    )
    if str(regflow_root) not in sys.path:
        sys.path.insert(0, str(regflow_root))

    from baselines.registry import load_baseline_checkpoint
    from regflow_sr.cli import normalized_cine
    from regflow_sr.data import cine_windows, load_cine, make_lr, read_manifest
    from regflow_sr.motion_losses import DiffeoMotionLoss, load_frozen_hr_reg
    from regflow_sr.v2_haar_flow import haar_dwt

    reg_hr = load_frozen_hr_reg(str(regflow_root / "runs/diffeo_reg_hr/reg_hr_frozen.pt"), device)
    diffeo = DiffeoMotionLoss(reg_hr).to(device)

    paths = read_manifest(cmrx_hr, regflow_root / "data/splits/VALI.txt")[:max_cines]
    cines = []
    for p in paths:
        hr, _ = normalized_cine(load_cine(p, key="HR", layout="HWT"))
        lr, _ = make_lr(hr, 4.0, "fourier_magnitude")
        cines.append({"hr": hr[:8].to(device), "lr": lr[:8].to(device)})

    specs = [
        ("swinir", regflow_root / "runs/baselines/swinir_320kf/model.pt", 8),
        ("basicvsr_pp", regflow_root / "runs/baselines/basicvsr_pp_320kf/model.pt", None),
        ("i2sb", regflow_root / "runs/baselines/i2sb_320kf/model.pt", None),
    ]

    summary: dict[str, Any] = {
        "notice": "Day 1-2 engineering sanity check on v8 weights ONLY; NOT a Go gate.",
        "models": {},
    }
    for mname, ckpt_path, win_sz in specs:
        model, _, _, _ = load_baseline_checkpoint(ckpt_path, device)
        model.eval().requires_grad_(True)

        def _make_fwd(name: str):
            def _fwd(m: nn.Module, b: dict[str, Tensor]) -> Tensor:
                lr = b["lr"]
                h, w = b["hr"].shape[-2:]
                if name == "swinir":
                    wins = cine_windows(lr, "three-frame")
                    return m(wins, lr, (h, w))
                if name == "i2sb":
                    wins = cine_windows(lr, "three-frame")
                    bic = F.interpolate(wins, size=(h, w), mode="bicubic", align_corners=False)
                    return m.sample_bridge_trainable(bic, nfe=4, sigma_max=0.15)
                return m(lr, (h, w))
            return _fwd

        def _fid(x_hat: Tensor, b: dict[str, Tensor]) -> Tensor:
            return F.l1_loss(x_hat, b["hr"])

        def _proxy(x_hat: Tensor, b: dict[str, Tensor]) -> Tensor:
            hr = b["hr"]
            valid = torch.ones(len(x_hat) - 1, dtype=torch.bool, device=x_hat.device)
            return diffeo(x_hat[:-1], x_hat[1:], hr[:-1], hr[1:], valid)["motion"]

        res = run_blind_probe(
            model,
            cines,
            forward_fn=_make_fwd(mname),
            fidelity_loss_fn=_fid,
            proxy_loss_fn=_proxy,
            get_hr_fn=lambda b: b["hr"],
            alpha=1e-4,
            hutchinson_samples=8,
            border_trim=8,
            window="hann",
            color_mode="y_channel",
            strides=(2, 4),
            window_size=win_sz,
        )
        lock_sub = out_dir / mname
        save_prediction_lock(lock_sub, res, extra_meta={"mode": "v8_sanity", "model": mname})
        verify_prediction_lock(lock_sub)

        # Retrospective Haar subband & Nyquist corner energy check on M2_D_step_sgd
        m2 = torch.from_numpy(res.predictors["M2_D_step_sgd"])
        h_s, w_s = m2.shape
        yy, xx = torch.meshgrid(torch.arange(h_s), torch.arange(w_s), indexing="ij")
        corners = torch.zeros((h_s, w_s), dtype=torch.bool)
        for cy, cx in ((0, 0), (0, w_s - 1), (h_s - 1, 0), (h_s - 1, w_s - 1)):
            corners |= ((yy - cy) ** 2 + (xx - cx) ** 2) <= 10 ** 2
        nyq_frac = float((m2[corners].sum() / max(float(m2.sum()), 1e-12)).item())

        summary["models"][mname] = {
            **res.metadata,
            "m2_sgd_nyquist_corner_frac": nyq_frac,
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "v8_sanity_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-registered blind spectral probe.")
    parser.add_argument("--mode", choices=["synthetic", "v8_sanity"], default="synthetic")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-cines", type=int, default=2)
    args = parser.parse_args()

    device = torch.device(args.device)
    if args.mode == "synthetic":
        _run_synthetic_cli(args.out_dir, device)
    else:
        _run_v8_sanity_cli(args.out_dir, device, max_cines=args.max_cines)


if __name__ == "__main__":
    main()
