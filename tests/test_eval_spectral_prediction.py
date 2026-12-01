"""Unit tests for Gate 1 blind unblinding evaluator."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval_spectral_prediction import (  # noqa: E402
    cluster_bootstrap_diff,
    topk_peak_metrics,
)


def test_topk_peak_metrics_exact_and_disjoint() -> None:
    pred = np.zeros((32, 32), dtype=np.float64)
    actual = np.zeros((32, 32), dtype=np.float64)
    pred[2:6, 2:6] = 10.0
    actual[2:6, 2:6] = 8.0
    exact = topk_peak_metrics(pred, actual, k=16)
    assert exact["precision_at_k"] == 1.0
    assert exact["iou"] == 1.0

    other = np.zeros((32, 32), dtype=np.float64)
    other[24:28, 24:28] = 10.0
    disjoint = topk_peak_metrics(pred, other, k=16)
    assert disjoint["precision_at_k"] == 0.0
    assert disjoint["iou"] == 0.0


def test_cluster_bootstrap_diff_significant_and_null() -> None:
    rng = np.random.default_rng(0)
    a = 0.8 + 0.05 * rng.normal(size=50)
    b = 0.5 + 0.05 * rng.normal(size=50)
    res = cluster_bootstrap_diff(a, b, n_boot=1000, seed=1)
    assert res["ci_low"] > 0.2
    assert res["ci_high"] < 0.4

    null = cluster_bootstrap_diff(a, a, n_boot=500, seed=1)
    assert null["mean_diff"] == 0.0
    assert null["ci_low"] == 0.0
    assert null["ci_high"] == 0.0
