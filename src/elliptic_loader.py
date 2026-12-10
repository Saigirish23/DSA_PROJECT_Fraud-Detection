
import os

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

import config
from src.splits import compute_canonical_splits, scale_features_train_only, to_torch_masks


def load_elliptic_full():
    raw = os.path.join(config.RAW_DATA_DIR, "bitcoin")

    feat_path = os.path.join(raw, "elliptic_txs_features.csv")
    edge_path = os.path.join(raw, "elliptic_txs_edgelist.csv")
    class_path = os.path.join(raw, "elliptic_txs_classes.csv")

    feat_df = pd.read_csv(feat_path, header=None)
    edges_df = pd.read_csv(edge_path)
    class_df = pd.read_csv(class_path)

    if feat_df.shape[1] < 3:
        raise ValueError("Elliptic feature matrix is malformed: expected at least 3 columns")

    feature_dim = feat_df.shape[1] - 2
    feat_df.columns = ["txId", "time_step"] + [f"f_{i}" for i in range(feature_dim)]

    class_df.columns = ["txId", "class"]
    df = feat_df.merge(class_df, on="txId", how="left")

    label_map = {"1": 1, "2": 0, "unknown": -1, 1: 1, 2: 0}
    df["label"] = df["class"].map(label_map).fillna(-1).astype(int)

    tx_ids = df["txId"].astype(str).values
    tx_idx = {tid: i for i, tid in enumerate(tx_ids)}
    n_nodes = len(tx_ids)

    feat_cols = ["time_step"] + [f"f_{i}" for i in range(feature_dim)]
    x_np = df[feat_cols].values.astype(np.float32)

    time_np = pd.to_numeric(df["time_step"], errors="coerce").fillna(-1).astype(np.int64).values
    label_np = df["label"].values.astype(np.int64)

    train_mask_np, val_mask_np, test_mask_np, _ = compute_canonical_splits(
        time_np,
        label_np,
        random_seed=config.RANDOM_SEED,
        allow_stratified_fallback=False,
    )
    x_np, scaler = scale_features_train_only(x_np, train_mask_np)

    src_ids = edges_df.iloc[:, 0].astype(str).values
    dst_ids = edges_df.iloc[:, 1].astype(str).values

    edge_pairs = []
    edge_attr_rows = []

    node_time = pd.to_numeric(df["time_step"], errors="coerce").fillna(0).to_numpy(dtype=np.float32)
    max_delta = 1.0
    raw_deltas = []
    for s, d in zip(src_ids, dst_ids):
      if s in tx_idx and d in tx_idx:
        si = tx_idx[s]
        di = tx_idx[d]
        raw_deltas.append(abs(float(node_time[si] - node_time[di])))
    if raw_deltas:
      max_delta = max(max(raw_deltas), 1.0)

    for s, d in zip(src_ids, dst_ids):
      if s not in tx_idx or d not in tx_idx:
        continue

      si = tx_idx[s]
      di = tx_idx[d]
      dt_norm = abs(float(node_time[si] - node_time[di])) / max_delta

      edge_pairs.append([si, di])
      edge_attr_rows.append([0.0, dt_norm, 1.0])

      edge_pairs.append([di, si])
      edge_attr_rows.append([0.0, dt_norm, 0.0])

    if edge_pairs:
      edge_index = torch.tensor(edge_pairs, dtype=torch.long).t().contiguous()
      edge_attr = torch.tensor(edge_attr_rows, dtype=torch.float32)
    else:
      edge_index = torch.empty((2, 0), dtype=torch.long)
      edge_attr = torch.empty((0, 3), dtype=torch.float32)

    x = torch.tensor(x_np, dtype=torch.float32)
    y = torch.tensor(label_np, dtype=torch.long)

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y)
    train_mask, val_mask, test_mask = to_torch_masks(train_mask_np, val_mask_np, test_mask_np)
    data.train_mask = train_mask
    data.val_mask = val_mask
    data.test_mask = test_mask
    data.labeled_mask = torch.tensor(label_np >= 0, dtype=torch.bool)
    data.time_step = torch.tensor(time_np, dtype=torch.long)
    data.tx_ids = tx_ids

    return data, scaler, feat_cols
