# Spectral Proxy Audit

Can a proxy objective improve its own score while introducing a visible frequency pattern? This code tests spectral changes before fine-tuning and compares interventions at the same proxy gain.

代理引导超分辨率的微调前冻结谱诊断，以及同等代理增益（Iso-Proxy-Gain）审计。

**Unpublished research code** by Quantao Shi (石全涛). The repository contains the audit code and synthetic tests. Weights, datasets, run directories and manuscripts are excluded. The [license](LICENSE) covers first-party code and grants no permission for reuse or redistribution. See [third-party notices](THIRD_PARTY_NOTICES.md) for the vendored implementations.

## Offline CPU checks

Use a clean environment. Installing dependencies requires access to packages. The tests run offline after installation, using synthetic tensors and local model initialization.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest tests/ -q
```

Expect **17 passed**. The [follow-up tests](tests/test_paper_followups.py) check the batched top-50 score, bitwise rollback and segmentation metrics. [Probe tests](tests/test_blind_spectral_probe.py) exercise the frozen probe on synthetic signals. No model training or paper results are reproduced by this command.

在安装依赖后，可用 CPU 离线运行 17 项合成测试，无需训练数据或预训练权重。历史实验的输入和运行目录需另备。

For a matching Python 3.12 environment on macOS ARM64, install with `python -m pip install -r requirements.txt -c constraints-macos-arm64-py312.txt`. A warning about the legacy `timm.models.layers` import can appear in this configuration.

## Method

The code inspects 2D Fourier artifacts that a perceptual or segmentation proxy can induce in single-image super-resolution, using a frozen / blind spectral probe and Iso-Proxy-Gain gradient interventions.

SR wrappers in `sr_models.py` cover EDSR-x4, SwinIR-x4, and RRDBNet-x4 (ESRGAN-style). Scripts also use LPIPS-VGG and DeepLabV3-ResNet50 proxies (via torchvision).

## Layout

- `blind_spectral_probe.py` — frozen / blind spectral probe, band metrics, and prediction locks
- `iso_gain_intervention.py` — Iso-Proxy-Gain controllers (e.g. norm-match, harmonic notch)
- `eval_spectral_prediction.py` — unblinding / prediction evaluation helpers
- `sr_models.py`, `sr_data.py` — 4× SR wrappers and data helpers
- `run_*.py`, `audit_*.py`, `build_paper_artifacts.py` — experiment and audit drivers (many expect local run directories that are not in this repo)
- `tests/` — unit tests for the probe, Iso-Proxy-Gain, evaluation metrics, and model wrappers
- `third_party/` — vendored SwinIR and EDSR code (see `THIRD_PARTY_NOTICES.md`)

## Running experiments

The original laboratory environment used CPython 3.11. Select matching PyTorch and torchvision builds for your hardware. Some experiment scripts import `regflow_sr` or `baselines` from separate research projects. The public CPU checks cover the components listed above.

## What is not in this repo

- Training and fine-tuning checkpoints
- Datasets
- Unpublished manuscript files and paper figures

Some experiment scripts still contain local absolute paths. Replace those paths and supply your own data and checkpoints before running training or audit scripts.

## License

All rights reserved; see `LICENSE`. Third-party SwinIR and EDSR code is documented in `THIRD_PARTY_NOTICES.md`.
