"""Unified [0, 1] RGB wrapper & loader for pretrained 4x SR models (EDSR-x4 & SwinIR-x4)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

_THIRD_PARTY = Path(__file__).resolve().parent / "third_party"
if str(_THIRD_PARTY) not in sys.path:
    sys.path.insert(0, str(_THIRD_PARTY))

from edsr_ref import edsr_r16f64  # noqa: E402
from network_swinir import SwinIR  # noqa: E402

DEFAULT_WEIGHTS_DIR = Path("/mnt/disk1/shiquantao/datasets/natural_sr/weights")


class _ResidualDenseBlock5C(nn.Module):
    def __init__(self, nf: int = 64, gc: int = 32) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(nf, gc, 3, 1, 1)
        self.conv2 = nn.Conv2d(nf + gc, gc, 3, 1, 1)
        self.conv3 = nn.Conv2d(nf + 2 * gc, gc, 3, 1, 1)
        self.conv4 = nn.Conv2d(nf + 3 * gc, gc, 3, 1, 1)
        self.conv5 = nn.Conv2d(nf + 4 * gc, nf, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x: Tensor) -> Tensor:
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class _RRDB(nn.Module):
    def __init__(self, nf: int = 64, gc: int = 32) -> None:
        super().__init__()
        self.RDB1 = _ResidualDenseBlock5C(nf, gc)
        self.RDB2 = _ResidualDenseBlock5C(nf, gc)
        self.RDB3 = _ResidualDenseBlock5C(nf, gc)

    def forward(self, x: Tensor) -> Tensor:
        out = self.RDB1(x)
        out = self.RDB2(out)
        out = self.RDB3(out)
        return out * 0.2 + x


class RRDBNetX4(nn.Module):
    """Official ESRGAN RRDBNet (23 RRDB blocks, Nearest-Neighbor + Conv 4x upsampler)."""

    def __init__(self, in_nc: int = 3, out_nc: int = 3, nf: int = 64, nb: int = 23, gc: int = 32) -> None:
        super().__init__()
        self.conv_first = nn.Conv2d(in_nc, nf, 3, 1, 1)
        self.RRDB_trunk = nn.Sequential(*[_RRDB(nf, gc) for _ in range(nb)])
        self.trunk_conv = nn.Conv2d(nf, nf, 3, 1, 1)
        self.upconv1 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.upconv2 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.HRconv = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_last = nn.Conv2d(nf, out_nc, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x: Tensor) -> Tensor:
        fea = self.conv_first(x)
        trunk = self.trunk_conv(self.RRDB_trunk(fea))
        fea = fea + trunk
        fea = self.lrelu(self.upconv1(F.interpolate(fea, scale_factor=2, mode="nearest")))
        fea = self.lrelu(self.upconv2(F.interpolate(fea, scale_factor=2, mode="nearest")))
        out = self.conv_last(self.lrelu(self.HRconv(fea)))
        return out


def build_sr_model(model_name: str) -> nn.Module:
    """Instantiate EDSR-baseline-x4, SwinIR-classicalSR-x4, or RRDBNet-PSNR-x4 ([0, 1] RGB)."""
    if model_name == "edsr_x4":
        return edsr_r16f64(scale=4, pretrained=False)
    if model_name == "swinir_x4":
        return SwinIR(
            upscale=4,
            in_chans=3,
            img_size=48,
            window_size=8,
            img_range=1.0,
            depths=[6, 6, 6, 6, 6, 6],
            embed_dim=180,
            num_heads=[6, 6, 6, 6, 6, 6],
            mlp_ratio=2,
            upsampler="pixelshuffle",
            resi_connection="1conv",
        )
    if model_name == "rrdbnet_x4":
        return RRDBNetX4(in_nc=3, out_nc=3, nf=64, nb=23, gc=32)
    raise ValueError(f"Unknown model_name={model_name!r}; expected 'edsr_x4', 'swinir_x4', or 'rrdbnet_x4'")


def default_ckpt_path(model_name: str, weights_dir: Path = DEFAULT_WEIGHTS_DIR) -> Path:
    if model_name == "edsr_x4":
        return weights_dir / "edsr64_x4.pt"
    if model_name == "swinir_x4":
        return weights_dir / "001_classicalSR_DIV2K_s48w8_SwinIR-M_x4.pth"
    if model_name == "rrdbnet_x4":
        return weights_dir / "RRDB_PSNR_x4.pth"
    raise ValueError(f"Unknown model_name={model_name!r}")


def load_pretrained_sr(
    model_name: str,
    device: torch.device,
    ckpt_path: str | Path | None = None,
    *,
    trainable: bool = False,
) -> nn.Module:
    """Load pretrained 4x SR model strictly."""
    path = Path(ckpt_path) if ckpt_path is not None else default_ckpt_path(model_name)
    model = build_sr_model(model_name).to(device)
    ckpt = torch.load(str(path), map_location=device, weights_only=True)
    if isinstance(ckpt, dict) and "params" in ckpt:
        state = ckpt["params"]
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        state = ckpt["state_dict"]
    else:
        state = ckpt
    model.load_state_dict(state, strict=True)
    model.eval()
    model.requires_grad_(trainable)
    return model


@torch.no_grad()
def compute_psnr(pred: Tensor, target: Tensor, max_val: float = 1.0) -> Tensor:
    """Compute per-image PSNR [B] on clamped [0, 1] tensors."""
    mse = (pred.clamp(0.0, max_val) - target.clamp(0.0, max_val)).square().mean(dim=(1, 2, 3))
    return -10.0 * torch.log10(mse.clamp_min(1e-12))
