"""Single source of truth for canonical dataset splits and leak-free feature scaling."""

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import config

ELLIPTIC_TRAIN_MAX_STEP = 34
ELLIPTIC_VAL_MIN_STEP = 35
ELLIPTIC_VAL_MAX_STEP = 39
ELLIPTIC_TEST_MIN_STEP = 40


def compute_time_based_split_indices(time_step_np, labeled_mask_np, y_np):
    """
    Compute canonical temporal split indices on labeled nodes.

    For Elliptic (time steps 1..49):
        - Train: time_step <= 34
        - Val:   35 <= time_step <= 39
        - Test:  time_step >= 40
    For other temporal graphs with >= 3 distinct usable time steps:
        - Chronological 70% / 15% / 15% split by sorted time steps.
    """
    time_step_np = np.asarray(time_step_np)
    labeled_mask_np = np.asarray(labeled_mask_np, dtype=bool)
    y_np = np.asarray(y_np)

    usable_mask = (time_step_np > 0) & labeled_mask_np
    if usable_mask.sum() < 10:
        return None

    usable_steps = np.unique(time_step_np[usable_mask])
    if usable_steps.size < 3:
        return None

    min_ts = int(usable_steps.min())
    max_ts = int(usable_steps.max())

    if min_ts == 1 and max_ts == 49:
        train_steps = usable_steps[usable_steps <= ELLIPTIC_TRAIN_MAX_STEP]
        val_steps = usable_steps[
            (usable_steps >= ELLIPTIC_VAL_MIN_STEP) & (usable_steps <= ELLIPTIC_VAL_MAX_STEP)
        ]
        test_steps = usable_steps[usable_steps >= ELLIPTIC_TEST_MIN_STEP]
    else:
        n_steps = usable_steps.size
        train_cut = max(1, int(n_steps * 0.70))
        val_cut = max(train_cut + 1, int(n_steps * 0.85))
        val_cut = min(val_cut, n_steps - 1)

        train_steps = usable_steps[:train_cut]
        val_steps = usable_steps[train_cut:val_cut]
        test_steps = usable_steps[val_cut:]

    if len(train_steps) == 0 or len(val_steps) == 0 or len(test_steps) == 0:
        return None

    train_idx = np.where(labeled_mask_np & np.isin(time_step_np, train_steps))[0]
    val_idx = np.where(labeled_mask_np & np.isin(time_step_np, val_steps))[0]
    test_idx = np.where(labeled_mask_np & np.isin(time_step_np, test_steps))[0]

    if len(train_idx) == 0 or len(val_idx) == 0 or len(test_idx) == 0:
        return None

    if np.unique(y_np[train_idx]).size < 2:
        return None

    return train_idx.astype(np.int64), val_idx.astype(np.int64), test_idx.astype(np.int64)


def compute_canonical_splits(
    time_step_np,
    y_np,
    random_seed=config.RANDOM_SEED,
    allow_stratified_fallback=True,
):
    """
    Return canonical boolean masks (train_mask, val_mask, test_mask, split_kind).

    Prefers the time-based split whenever valid temporal coverage exists; falls back
    to a deterministic stratified random split only if `allow_stratified_fallback=True`.
    """
    y_np = np.asarray(y_np, dtype=np.int64)
    num_nodes = len(y_np)
    labeled_mask_np = y_np >= 0

    if time_step_np is not None:
        split_indices = compute_time_based_split_indices(time_step_np, labeled_mask_np, y_np)
    else:
        split_indices = None

    if split_indices is not None:
        train_idx, val_idx, test_idx = split_indices
        split_kind = "time_based"
    elif allow_stratified_fallback:
        labeled_idx = np.where(labeled_mask_np)[0]
        if len(labeled_idx) < 3:
            raise ValueError("Not enough labeled nodes to construct train/val/test splits")
        labeled_y = y_np[labeled_idx]
        stratify_targets = labeled_y if len(np.unique(labeled_y)) > 1 else None

        train_idx, test_idx = train_test_split(
            labeled_idx,
            test_size=0.30,
            stratify=stratify_targets,
            random_state=random_seed,
        )
        train_labels = y_np[train_idx]
        stratify_train = train_labels if len(np.unique(train_labels)) > 1 else None
        tr_rel_idx, val_rel_idx = train_test_split(
            np.arange(len(train_idx)),
            test_size=0.20,
            stratify=stratify_train,
            random_state=random_seed,
        )
        val_idx = train_idx[val_rel_idx]
        train_idx = train_idx[tr_rel_idx]
        split_kind = "stratified_random"
    else:
        raise ValueError("Canonical time-based split could not be constructed and fallback is disabled")

    train_mask = np.zeros(num_nodes, dtype=bool)
    val_mask = np.zeros(num_nodes, dtype=bool)
    test_mask = np.zeros(num_nodes, dtype=bool)
    train_mask[train_idx] = True
    val_mask[val_idx] = True
    test_mask[test_idx] = True

    verify_no_split_overlap(train_mask, val_mask, test_mask, y_np)
    return train_mask, val_mask, test_mask, split_kind


def verify_no_split_overlap(train_mask, val_mask, test_mask, y=None):
    """Assert train/val/test masks are pairwise disjoint and cover only labeled nodes."""
    tr = np.asarray(train_mask, dtype=bool)
    va = np.asarray(val_mask, dtype=bool)
    te = np.asarray(test_mask, dtype=bool)

    if (tr & va).any() or (tr & te).any() or (va & te).any():
        raise ValueError("Train, validation, and test masks must be pairwise disjoint")

    if y is not None:
        y_np = np.asarray(y)
        if ((tr | va | te) & (y_np < 0)).any():
            raise ValueError("Split masks must not include unlabeled (-1) nodes")


def scale_features_train_only(feature_matrix, train_mask_np, scaler=None):
    """
    Standardize features by fitting StandardScaler strictly on `train_mask_np`.
    Returns `(scaled_float32_matrix, fitted_scaler)`.
    """
    x = np.asarray(feature_matrix, dtype=np.float32).copy()
    x = np.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0)
    train_mask_np = np.asarray(train_mask_np, dtype=bool)

    if scaler is None:
        scaler = StandardScaler()
        if train_mask_np.sum() > 0:
            x[train_mask_np] = scaler.fit_transform(x[train_mask_np])
            if (~train_mask_np).any():
                x[~train_mask_np] = scaler.transform(x[~train_mask_np])
        else:
            x = scaler.fit_transform(x)
    else:
        x = scaler.transform(x)

    x = np.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0).astype(np.float32)
    return x, scaler


def to_torch_masks(train_mask_np, val_mask_np, test_mask_np):
    """Convert numpy boolean masks to torch.bool tensors."""
    return (
        torch.tensor(train_mask_np, dtype=torch.bool),
        torch.tensor(val_mask_np, dtype=torch.bool),
        torch.tensor(test_mask_np, dtype=torch.bool),
    )
