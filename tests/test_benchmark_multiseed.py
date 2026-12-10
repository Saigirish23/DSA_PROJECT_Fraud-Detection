import numpy as np
import pandas as pd
import pytest

from src import benchmark_multiseed as bm


def test_verify_real_elliptic_present_raises_on_missing(tmp_path, monkeypatch):
    missing_paths = [str(tmp_path / "missing_features.csv")]
    monkeypatch.setattr(bm, "ELLIPTIC_EXPECTED_PATHS", missing_paths)
    with pytest.raises(FileNotFoundError, match="refusing silent synthetic fallback"):
        bm.verify_real_elliptic_present()


def test_compute_budget_rows_exact_counts():
    y_test = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int64)
    probs = np.linspace(0.95, 0.05, num=10, dtype=np.float32)
    rows = bm._compute_budget_rows("TestModel", 42, y_test, probs, budgets=(0.10, 0.20))

    assert len(rows) == 2
    assert rows[0]["n_flagged"] == 1
    assert rows[0]["precision"] == pytest.approx(1.0)
    assert rows[0]["fraud_capture_rate"] == pytest.approx(0.5)
    assert rows[1]["n_flagged"] == 2
    assert rows[1]["precision"] == pytest.approx(1.0)
    assert rows[1]["fraud_capture_rate"] == pytest.approx(1.0)


def test_compute_temporal_drift_rows_steps_40_to_49():
    y_all = np.array([0, 1, 0, 1], dtype=np.int64)
    ts_all = np.array([34, 40, 40, 49], dtype=np.int64)
    eval_mask = np.array([False, True, True, True], dtype=bool)
    probs = np.array([0.1, 0.9, 0.2, 0.8], dtype=np.float32)

    rows = bm._compute_temporal_drift_rows("TestModel", 42, y_all, ts_all, eval_mask, probs, threshold=0.5)
    assert [r["time_step"] for r in rows] == [40, 49]
    assert rows[0]["f1"] == pytest.approx(1.0)
    assert rows[1]["f1"] == pytest.approx(1.0)


def test_format_markdown_table():
    df = pd.DataFrame([{"Model": "GNN", "F1": "0.2500 ± 0.0100"}])
    md = bm._format_markdown_table(df)
    assert "| Model | F1 |" in md
    assert "| GNN | 0.2500 ± 0.0100 |" in md
