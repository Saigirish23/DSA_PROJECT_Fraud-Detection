import networkx as nx
import numpy as np
import pandas as pd
import pytest
import torch

from src.splits import (
    ELLIPTIC_TEST_MIN_STEP,
    ELLIPTIC_TRAIN_MAX_STEP,
    ELLIPTIC_VAL_MAX_STEP,
    ELLIPTIC_VAL_MIN_STEP,
    compute_canonical_splits,
    scale_features_train_only,
    verify_no_split_overlap,
)
from src.tree_baseline import train_and_evaluate_tree_baseline, tune_threshold_f1_prauc


def test_canonical_elliptic_temporal_split_boundaries():
    # Build synthetic array spanning steps 1..49 with labeled and unlabeled (-1) nodes
    rng = np.random.default_rng(42)
    time_steps = np.repeat(np.arange(1, 50), 10)
    y = rng.choice([0, 1, -1], size=len(time_steps), p=[0.4, 0.1, 0.5])
    # Guarantee both classes exist in train
    y[0] = 0
    y[1] = 1

    tr, va, te, split_kind = compute_canonical_splits(time_steps, y, allow_stratified_fallback=False)
    assert split_kind == "time_based"
    verify_no_split_overlap(tr, va, te, y)

    assert np.all(time_steps[tr] <= ELLIPTIC_TRAIN_MAX_STEP)
    assert np.all((time_steps[va] >= ELLIPTIC_VAL_MIN_STEP) & (time_steps[va] <= ELLIPTIC_VAL_MAX_STEP))
    assert np.all(time_steps[te] >= ELLIPTIC_TEST_MIN_STEP)
    assert not np.any(y[tr | va | te] == -1)


def test_train_only_feature_scaling_has_zero_leakage():
    x_clean = np.array(
        [
            [1.0, 10.0],
            [3.0, 20.0],
            [5.0, 30.0],
            [1000.0, 9999.0],  # test outlier
        ],
        dtype=np.float32,
    )
    x_perturbed = x_clean.copy()
    x_perturbed[3] = [1e6, -1e6]  # drastically alter test row

    train_mask = np.array([True, True, True, False])
    scaled_clean, scaler_clean = scale_features_train_only(x_clean, train_mask)
    scaled_perturbed, scaler_perturbed = scale_features_train_only(x_perturbed, train_mask)

    np.testing.assert_allclose(scaler_clean.mean_, scaler_perturbed.mean_, atol=1e-6)
    np.testing.assert_allclose(scaler_clean.scale_, scaler_perturbed.scale_, atol=1e-6)
    np.testing.assert_allclose(scaled_clean[:3], scaled_perturbed[:3], atol=1e-6)


def test_tree_baseline_runs_and_tunes_threshold():
    rng = np.random.default_rng(42)
    n = 300
    X = rng.normal(size=(n, 6)).astype(np.float32)
    y = np.where(X[:, 0] + 0.5 * X[:, 1] > 1.2, 1, 0).astype(np.int64)
    # Mark some nodes unlabeled
    y[-30:] = -1

    time_steps = np.repeat(np.arange(1, 50), 7)[:n]
    tr, va, te, _ = compute_canonical_splits(time_steps, y, allow_stratified_fallback=False)
    X_scaled, _ = scale_features_train_only(X, tr)

    result = train_and_evaluate_tree_baseline(X_scaled, y, tr, va, te, seed=42)
    assert result["backend"] in {"LightGBM", "XGBoost", "HistGradientBoostingClassifier"}
    assert 0.05 <= result["best_threshold"] <= 0.95
    assert result["test_metrics"]["pr_auc"] > 0.3
    assert result["test_metrics"]["roc_auc"] > 0.5


def test_threshold_tuning_tie_breaks_cleanly():
    y_val = np.array([0, 0, 1, 1])
    val_prob = np.array([0.1, 0.2, 0.8, 0.9])
    best = tune_threshold_f1_prauc(y_val, val_prob)
    assert best["f1"] == pytest.approx(1.0)
    assert best["pr_auc"] == pytest.approx(1.0)
    assert 0.2 < best["threshold"] <= 0.8
