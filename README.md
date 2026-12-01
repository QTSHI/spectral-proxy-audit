# Spectral Proxy Audit

Pre-fine-tuning frozen spectral diagnosis and Iso-Proxy-Gain auditing of proxy-guided single-image super-resolution.

代理引导超分辨率的微调前冻结谱诊断，以及同等代理增益（Iso-Proxy-Gain）审计。

**Unpublished research code** by Quantao Shi (石全涛). This is not a published paper, not a complete reproduction bundle, and not a license to reuse or redistribute the work. Weights, datasets, run directories, and manuscripts are not included.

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

## Install

Python 3.9+ is required. The original laboratory environment used CPython 3.11.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Install a PyTorch wheel that matches your CPU or CUDA setup. Versions are not pinned.

## Tests

```bash
python -m pytest tests/ -q
```

Tests add the repository root to `sys.path`. They are mostly CPU unit tests with synthetic tensors and do not need the excluded weights or datasets.

Some experiment scripts import `regflow_sr` or `baselines` from other laboratory projects that are not in this repository. Those scripts are not covered by the unit tests above.

## What is not in this repo

- Training and fine-tuning checkpoints
- Datasets
- Unpublished manuscript files and paper figures

Some experiment scripts still contain local absolute paths. Replace those paths and supply your own data and checkpoints before running training or audit scripts.

## License

All rights reserved; see `LICENSE`. Third-party SwinIR and EDSR code is documented in `THIRD_PARTY_NOTICES.md`.
