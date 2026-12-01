# spectral-proxy-audit

**Private, unpublished research code.** This repository is not published work and is not licensed for public use or redistribution. Weights, datasets, run directories, and manuscript files are not included.

The code implements **pre-fine-tuning frozen spectral diagnosis** of proxy-guided single-image super-resolution, plus **Iso-Proxy-Gain** gradient interventions used to audit whether a perceptual or segmentation proxy induces architecture-specific 2D Fourier artifacts.

Supported SR wrappers in `sr_models.py` include EDSR-x4, SwinIR-x4, and RRDBNet-x4 (ESRGAN-style). Proxy paths used in the scripts include LPIPS-VGG and DeepLabV3-ResNet50 (via torchvision).

This is a code-and-tests slice exported from a laboratory working directory. It is **not** a complete reproduction bundle.

## Layout

- `blind_spectral_probe.py` — frozen / blind spectral probe, band metrics, and prediction locks
- `iso_gain_intervention.py` — Iso-Proxy-Gain controllers (e.g. norm-match, harmonic notch)
- `eval_spectral_prediction.py` — unblinding / prediction evaluation helpers
- `sr_models.py`, `sr_data.py` — 4× SR wrappers and data helpers
- `run_*.py`, `audit_*.py`, `build_paper_artifacts.py` — experiment and audit drivers (many expect local run directories that are not in this repo)
- `tests/` — unit tests for the probe, Iso-Proxy-Gain, evaluation metrics, and model wrappers
- `third_party/` — vendored SwinIR and EDSR code (see `THIRD_PARTY_NOTICES.md`)

## Install

Python 3.9+ is required (`from __future__ import annotations` plus built-in generic type hints). The laboratory environment that produced this code used **CPython 3.11**.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

PyTorch must match your local CPU or CUDA setup. This repository does not pin a wheel index.

## Tests

From the repository root:

```bash
python -m pytest tests/ -q
```

Tests add the repository root to `sys.path` themselves. They are mostly CPU unit tests with synthetic tensors; they do not require the excluded weights or datasets.

Some experiment scripts import `regflow_sr` or `baselines` from other laboratory projects. Those packages are **not** part of this repository, and those scripts are not covered by the unit tests above.

## What was excluded

- `runs/` (training and fine-tuning checkpoints, including `*.pt`)
- `paper/` (unpublished manuscript, figures, rebuttal notes)
- Virtual environments, `__pycache__`, and other caches

Default data and weight paths in a few modules still point at laboratory absolute paths (for example under `/mnt/disk1/shiquantao/...`). This export does not rewrite those files. To run training or audit scripts locally, change those paths yourself and supply your own data and checkpoints.

## License

All rights reserved for first-party code; see `LICENSE`. Third-party files in `third_party/` keep their upstream copyrights; see `THIRD_PARTY_NOTICES.md`. This code is unpublished research and must not be treated as released or openly reusable software.
