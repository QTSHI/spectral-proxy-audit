# Third-party notices

This repository includes vendored model code under `third_party/`. Those files
keep their upstream authorship. They are included for research reproducibility.
The All Rights Reserved notice applies to first-party code only. The upstream
terms continue to apply to each third-party file.

## SwinIR — `third_party/network_swinir.py`

- Paper: SwinIR: Image Restoration Using Swin Transformer, https://arxiv.org/abs/2108.10257
- Authorship recorded in the file header: originally written by Ze Liu, modified by Jingyun Liang.
- This file imports `timm` (`DropPath`, `to_2tuple`, `trunc_normal_`).
- No separate LICENSE file was present in the source tree. Preserve the file header if the file is moved.

## EDSR — `third_party/edsr_ref.py`

- Paper: Enhanced Deep Residual Networks for Single Image Super-Resolution, https://arxiv.org/abs/1707.02921
- The file header states the implementation is from https://github.com/sanghyun-son/EDSR-PyTorch
- The file also references torchSR pretrained weight URLs (weights themselves are **not** included in this repository).
- No separate LICENSE file was present in the source tree. Preserve the file header if the file is moved.

Do not assume these components may be redistributed under a permissive license without checking the upstream projects.
