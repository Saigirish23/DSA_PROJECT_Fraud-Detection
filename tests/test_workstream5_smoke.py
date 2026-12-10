import os
import pandas as pd
import torch

import config
from dashboard.dashboard_server import app
from src.bitcoin_model import EllipticGNN
from src.bitcoin_train_tuned import _forward_model


def test_label_paths_are_separated():
    assert config.HEURISTIC_LABELS_PATH != config.GROUND_TRUTH_LABELS_PATH
    assert config.HEURISTIC_LABELS_PATH.endswith("heuristic_labels.csv")
    assert config.GROUND_TRUTH_LABELS_PATH.endswith("ground_truth_labels.csv")


def test_dashboard_api_labels_separates_sources(tmp_path, monkeypatch):
    import dashboard.dashboard_server as ds

    gt_path = tmp_path / "ground_truth_labels.csv"
    heur_path = tmp_path / "heuristic_labels.csv"
    pd.DataFrame({"node_id": ["a", "b", "c"], "is_fraud": [1, 0, -1]}).to_csv(gt_path, index=False)
    pd.DataFrame({"node_id": ["a", "b", "c"], "fraud_score": [0.9, 0.2, 0.1], "heuristic_label": [1, 1, 0]}).to_csv(
        heur_path, index=False
    )

    monkeypatch.setattr(ds, "GROUND_TRUTH_LABELS_PATH", str(gt_path))
    monkeypatch.setattr(ds, "HEURISTIC_LABELS_PATH", str(heur_path))

    client = app.test_client()
    resp_gt = client.get("/api/labels?source=ground_truth").get_json()
    assert resp_gt == {"fraud": 1, "normal": 1, "unknown": 1, "source": "ground_truth"}

    resp_h = client.get("/api/labels?source=heuristic").get_json()
    assert resp_h == {"fraud": 2, "normal": 1, "unknown": 0, "source": "heuristic"}


def test_elliptic_gnn_accepts_optional_edge_attr():
    model = EllipticGNN(num_features=8, hidden=16, out=2, dropout=0.1)
    x = torch.randn(10, 8)
    edge_index = torch.tensor([[0, 1, 2], [1, 2, 0]], dtype=torch.long)
    edge_attr = torch.randn(3, 3)

    out_with_attr = _forward_model(model, x, edge_index, edge_attr=edge_attr)
    out_without_attr = model(x, edge_index)
    assert out_with_attr.shape == (10, 2)
    assert out_without_attr.shape == (10, 2)
