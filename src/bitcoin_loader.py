
import os

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

import config
from src.splits import compute_canonical_splits, scale_features_train_only, to_torch_masks


def _stratified_split_indices(labeled_idx, y_labeled):
    from sklearn.model_selection import train_test_split

    train_idx, temp_idx, y_train, y_temp = train_test_split(
        labeled_idx,
        y_labeled,
        test_size=0.30,
        stratify=y_labeled,
        random_state=config.RANDOM_SEED,
    )
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=0.50,
        stratify=y_temp,
        random_state=config.RANDOM_SEED,
    )
    return train_idx, val_idx, test_idx


def load_bitcoin_dataset():
    raw = os.path.join(config.RAW_DATA_DIR, "bitcoin")

    print("Loading Elliptic Bitcoin dataset...")

    feat_df = pd.read_csv(os.path.join(raw, "elliptic_txs_features.csv"), header=None)
    edges_df = pd.read_csv(os.path.join(raw, "elliptic_txs_edgelist.csv"))
    class_df = pd.read_csv(os.path.join(raw, "elliptic_txs_classes.csv"))

    print(f"  Transactions: {len(feat_df)}")
    print(f"  Edges: {len(edges_df)}")
    print(f"  Labels: {len(class_df)}")

    feat_df.columns = ["tx_id", "time_step"] + [f"f_{i}" for i in range(feat_df.shape[1] - 2)]

    class_df.columns = ["tx_id", "class"]
    merged = feat_df.merge(class_df, on="tx_id", how="left")

    label_map = {"1": 1, "2": 0, "unknown": -1, 1: 1, 2: 0}
    merged["label"] = merged["class"].map(label_map).fillna(-1).astype(int)

    print(f"  Illicit (fraud): {(merged['label'] == 1).sum()}")
    print(f"  Licit (normal):  {(merged['label'] == 0).sum()}")
    print(f"  Unknown:         {(merged['label'] == -1).sum()}")

    feature_cols = [f"f_{i}" for i in range(93)]
    X = merged[feature_cols].values.astype(np.float32)

    tx_ids = merged["tx_id"].values
    tx_idx = {tid: i for i, tid in enumerate(tx_ids)}
    n_nodes = len(tx_ids)

    src_ids = edges_df.iloc[:, 0].values
    dst_ids = edges_df.iloc[:, 1].values

    src_list, dst_list = [], []
    for s, d in zip(src_ids, dst_ids):
        if s in tx_idx and d in tx_idx:
            src_list.append(tx_idx[s])
            dst_list.append(tx_idx[d])

    edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
    print(f"  Valid edges in graph: {edge_index.shape[1]}")

    y_np = merged["label"].values.astype(np.int64)
    y = torch.tensor(y_np, dtype=torch.long)
    time_np = pd.to_numeric(merged["time_step"], errors="coerce").fillna(-1).astype(np.int64).to_numpy()

    train_mask_np, val_mask_np, test_mask_np, _ = compute_canonical_splits(
        time_np,
        y_np,
        random_seed=config.RANDOM_SEED,
        allow_stratified_fallback=False,
    )
    X, scaler = scale_features_train_only(X, train_mask_np)
    x = torch.tensor(X, dtype=torch.float32)

    train_mask, val_mask, test_mask = to_torch_masks(train_mask_np, val_mask_np, test_mask_np)
    data = Data(
        x=x,
        edge_index=edge_index,
        y=y,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        labeled_mask=torch.tensor(y_np >= 0, dtype=torch.bool),
        time_step=torch.tensor(time_np, dtype=torch.long),
    )

    y_labeled = y_np[y_np >= 0]

    fraud_ratio = y_labeled.mean() if len(y_labeled) else 0.0
    print(f"  Fraud ratio in labeled set: {fraud_ratio:.2%}")
    print(
        f"  Train: {int(data.train_mask.sum())} | "
        f"Val: {int(data.val_mask.sum())} | "
        f"Test: {int(data.test_mask.sum())}"
    )
    print(f"  Feature shape: {x.shape}")

    return data, scaler
