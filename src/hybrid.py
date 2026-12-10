
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score

import config
from src.gnn_model import FraudGCN
from src.data_loader import set_seeds
from src.splits import (
    compute_canonical_splits,
    scale_features_train_only,
    to_torch_masks,
    verify_no_split_overlap,
)

logger = config.setup_logging(__name__)


def _safe_roc_auc(y_true, y_prob):
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    if len(np.unique(y_true)) < 2:
        return 0.5
    return float(roc_auc_score(y_true, y_prob))


def _safe_pr_auc(y_true, y_prob):
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    if len(np.unique(y_true)) < 2:
        return float(y_true.mean()) if len(y_true) else 0.0
    return float(average_precision_score(y_true, y_prob))


def _verify_labels_are_ground_truth(data):
    y = data.y.detach().cpu().numpy()
    y = y[y != -1]
    fraud_ratio = float(y.mean()) if len(y) else 0.0
    assert 0.03 <= fraud_ratio <= 0.30, (
        "LABEL LEAKAGE RISK: Fraud ratio {:.2%} is suspicious. "
        "Verify data.y comes from account_ground_truth.csv".format(fraud_ratio)
    )
    return True


def strategy_a_feature_augmentation(
    G,
    features_df,
    labels_series,
    fraud_scores,
    device="cpu",
    data=None,
    train_mask=None,
    val_mask=None,
    test_mask=None,
    time_step=None,
    seed=None,
    epochs=None,
    patience=None,
    batch_size=None,
    jk_mode=None,
):
    from torch_geometric.data import Data
    from src.train import train_model, get_gnn_predictions

    logger.info("=" * 60)
    logger.info("Strategy A: Feature Augmentation (heuristic score as input feature)")
    logger.info("=" * 60)

    set_seeds(seed)

    nodes = sorted(G.nodes())
    node_strs = [str(n) for n in nodes]
    node_to_idx = {node: idx for idx, node in enumerate(nodes)}
    num_nodes = len(nodes)

    feature_cols = [col for col in features_df.columns if col != "node_id"]
    num_original_features = len(feature_cols)

    features_work = features_df.copy()
    features_work["node_id"] = features_work["node_id"].astype(str)
    work_indexed = features_work.drop_duplicates(subset=["node_id"]).set_index("node_id")
    aligned = work_indexed.reindex(node_strs)[feature_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)

    feature_matrix = np.zeros((num_nodes, num_original_features + 1), dtype=np.float32)
    feature_matrix[:, :num_original_features] = aligned.to_numpy(dtype=np.float32)
    feature_matrix[:, -1] = np.array(
        [float(fraud_scores.get(n, fraud_scores.get(str(n), 0.0))) for n in nodes],
        dtype=np.float32,
    )

    if data is not None and getattr(data, "y", None) is not None and data.num_nodes == num_nodes:
        y = data.y.detach().cpu().clone().long()
        edge_index = data.edge_index.detach().cpu().clone()
        edge_attr = getattr(data, "edge_attr", None)
        if edge_attr is not None:
            edge_attr = edge_attr.detach().cpu().clone()
    else:
        edge_list = []
        for u, v in G.edges():
            if u in node_to_idx and v in node_to_idx:
                edge_list.append([node_to_idx[u], node_to_idx[v]])
        edge_index = (
            torch.tensor(edge_list, dtype=torch.long).t().contiguous()
            if edge_list
            else torch.empty((2, 0), dtype=torch.long)
        )
        edge_attr = None

        y = torch.full((num_nodes,), -1, dtype=torch.long)
        for node_id, label in labels_series.items():
            node_key = str(node_id)
            if node_key in node_to_idx:
                y[node_to_idx[node_key]] = int(label)

    y_np = y.numpy()
    if train_mask is not None and val_mask is not None and test_mask is not None:
        train_mask_np = np.asarray(train_mask.detach().cpu().numpy() if isinstance(train_mask, torch.Tensor) else train_mask, dtype=bool)
        val_mask_np = np.asarray(val_mask.detach().cpu().numpy() if isinstance(val_mask, torch.Tensor) else val_mask, dtype=bool)
        test_mask_np = np.asarray(test_mask.detach().cpu().numpy() if isinstance(test_mask, torch.Tensor) else test_mask, dtype=bool)
    elif data is not None and hasattr(data, "train_mask") and hasattr(data, "val_mask") and hasattr(data, "test_mask"):
        train_mask_np = data.train_mask.detach().cpu().numpy().astype(bool)
        val_mask_np = data.val_mask.detach().cpu().numpy().astype(bool)
        test_mask_np = data.test_mask.detach().cpu().numpy().astype(bool)
    else:
        ts_np = None
        if time_step is not None:
            ts_np = np.asarray(time_step.detach().cpu().numpy() if isinstance(time_step, torch.Tensor) else time_step)
        elif data is not None and hasattr(data, "time_step"):
            ts_np = data.time_step.detach().cpu().numpy()
        train_mask_np, val_mask_np, test_mask_np, _ = compute_canonical_splits(
            ts_np,
            y_np,
            random_seed=config.RANDOM_SEED if seed is None else int(seed),
            allow_stratified_fallback=True,
        )

    verify_no_split_overlap(train_mask_np, val_mask_np, test_mask_np, y_np)

    feature_matrix, _ = scale_features_train_only(feature_matrix, train_mask_np)
    x = torch.tensor(feature_matrix, dtype=torch.float32)
    logger.info("  Augmented feature matrix: %s (original + heuristic_score)", x.shape)

    train_mask_t, val_mask_t, test_mask_t = to_torch_masks(train_mask_np, val_mask_np, test_mask_np)

    aug_data = Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        y=y,
        train_mask=train_mask_t,
        val_mask=val_mask_t,
        test_mask=test_mask_t,
    )

    model, history = train_model(
        aug_data,
        device=device,
        epochs=epochs,
        patience=patience,
        batch_size=batch_size,
        jk_mode=jk_mode,
    )
    eval_nodes_mask = (aug_data.val_mask | aug_data.test_mask) & (aug_data.y != -1)
    _, probs = get_gnn_predictions(
        model,
        aug_data,
        device=device,
        batch_size=batch_size,
        node_mask=eval_nodes_mask,
    )
    best_threshold = float(history.get("best_threshold", 0.5))
    preds = (probs[:, 1] >= best_threshold).long()

    test_eval_mask = (aug_data.test_mask & (aug_data.y != -1)).cpu().numpy()
    y_true = y_np[test_eval_mask]
    y_pred = preds.cpu().numpy()[test_eval_mask]
    y_prob = probs.cpu().numpy()[test_eval_mask, 1]

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": _safe_roc_auc(y_true, y_prob),
        "pr_auc": _safe_pr_auc(y_true, y_prob),
        "threshold": best_threshold,
    }

    logger.info("  Strategy A Results (thr=%.2f):", best_threshold)
    for k, v in metrics.items():
        if k != "threshold":
            logger.info("    %-12s: %.4f", k.capitalize(), v)

    return preds, probs, metrics, model, history


def strategy_b_late_fusion(gnn_probs, heuristic_scores, labels, val_mask, test_mask, train_mask=None):
    logger.info("=" * 60)
    logger.info("Strategy B: Late Fusion (sweep α from 0.0 to 1.0)")
    logger.info("=" * 60)

    labels_np = labels.detach().cpu().numpy()
    labeled_mask_np = labels_np != -1
    fraud_ratio = float(labels_np[labeled_mask_np].mean()) if labeled_mask_np.any() else 0.0
    assert 0.03 <= fraud_ratio <= 0.30, (
        "LABEL LEAKAGE RISK: Fraud ratio {:.2%} is suspicious. "
        "Verify labels are true ground truth".format(fraud_ratio)
    )

    if isinstance(heuristic_scores, torch.Tensor):
        h_scores = heuristic_scores.detach().cpu().float().numpy()
    else:
        h_scores = np.array(heuristic_scores, dtype=np.float32)

    gnn_fraud_prob = gnn_probs[:, 1].detach().cpu().numpy()

    if train_mask is not None:
        ref_mask = np.asarray(
            train_mask.detach().cpu().numpy() if isinstance(train_mask, torch.Tensor) else train_mask,
            dtype=bool,
        )
        ref_scores = h_scores[ref_mask] if ref_mask.any() else h_scores
    else:
        val_ref = val_mask.detach().cpu().numpy() & labeled_mask_np
        ref_scores = h_scores[val_ref] if val_ref.any() else h_scores

    h_min, h_max = float(ref_scores.min()), float(ref_scores.max())
    if h_max > h_min:
        h_scores_norm = np.clip((h_scores - h_min) / (h_max - h_min), 0.0, 1.0)
    else:
        h_scores_norm = np.zeros_like(h_scores, dtype=np.float32)

    val_mask_np = val_mask.detach().cpu().numpy()
    test_mask_np = test_mask.detach().cpu().numpy()
    eval_val_mask_np = val_mask_np & labeled_mask_np
    eval_test_mask_np = test_mask_np & labeled_mask_np

    y_val_true = labels_np[eval_val_mask_np]
    y_test_true = labels_np[eval_test_mask_np]

    if y_val_true.size == 0:
        raise ValueError("No labeled validation nodes available for late fusion selection")
    if y_test_true.size == 0:
        raise ValueError("No labeled test nodes available for late fusion evaluation")

    results = []

    alphas = np.arange(
        config.ALPHA_SWEEP_START,
        config.ALPHA_SWEEP_END + config.ALPHA_SWEEP_STEP / 2,
        config.ALPHA_SWEEP_STEP
    )
    threshold_grid = np.arange(0.10, 0.95 + 0.001, 0.05)

    for alpha in alphas:
        final_score = alpha * gnn_fraud_prob + (1 - alpha) * h_scores_norm
        val_score = final_score[eval_val_mask_np]
        test_score = final_score[eval_test_mask_np]

        best_thr = 0.50
        best_val_f1 = -1.0
        best_val_precision = 0.0
        best_val_recall = 0.0

        for thr in threshold_grid:
            y_val_pred = (val_score > thr).astype(int)
            val_f1 = f1_score(y_val_true, y_val_pred, zero_division=0)
            val_precision = precision_score(y_val_true, y_val_pred, zero_division=0)
            val_recall = recall_score(y_val_true, y_val_pred, zero_division=0)
            if (val_f1 > best_val_f1) or (
                np.isclose(val_f1, best_val_f1) and val_precision > best_val_precision
            ):
                best_val_f1 = val_f1
                best_val_precision = val_precision
                best_val_recall = val_recall
                best_thr = float(thr)

        y_test_pred = (test_score > best_thr).astype(int)

        metrics = {
            "alpha": round(float(alpha), 2),
            "threshold": round(float(best_thr), 2),
            "val_precision": best_val_precision,
            "val_recall": best_val_recall,
            "val_f1": best_val_f1,
            "val_roc_auc": _safe_roc_auc(y_val_true, val_score),
            "val_pr_auc": _safe_pr_auc(y_val_true, val_score),
            "accuracy": accuracy_score(y_test_true, y_test_pred),
            "precision": precision_score(y_test_true, y_test_pred, zero_division=0),
            "recall": recall_score(y_test_true, y_test_pred, zero_division=0),
            "f1": f1_score(y_test_true, y_test_pred, zero_division=0),
            "roc_auc": _safe_roc_auc(y_test_true, test_score),
            "pr_auc": _safe_pr_auc(y_test_true, test_score),
        }
        results.append(metrics)
        logger.info(
            "  α=%.2f | thr*=%.2f | Val F1: %.4f | Test Acc: %.4f | Test P: %.4f | Test R: %.4f | Test F1: %.4f",
            alpha,
            best_thr,
            best_val_f1,
            metrics["accuracy"],
            metrics["precision"],
            metrics["recall"],
            metrics["f1"],
        )

    results_df = pd.DataFrame(results)

    best_idx = results_df.sort_values(["val_f1", "val_pr_auc"], ascending=False).index[0]
    best_alpha = results_df.loc[best_idx, "alpha"]
    best_threshold = results_df.loc[best_idx, "threshold"]
    best_metrics = results_df.loc[best_idx].to_dict()

    logger.info("-" * 60)
    logger.info(
        "  Selected α = %.2f | threshold = %.2f | Val F1 = %.4f | Test F1 = %.4f",
        best_alpha,
        best_threshold,
        best_metrics["val_f1"],
        best_metrics["f1"],
    )

    return best_alpha, best_threshold, best_metrics, results_df


def run_hybrid_comparison(G, features_df, labels_df, data, model, device="cpu", gnn_history=None):
    from src.train import _threshold_sweep, get_gnn_predictions

    logger.info("\n" + "=" * 70)
    logger.info("HYBRID MODEL COMPARISON")
    logger.info("=" * 70)

    _verify_labels_are_ground_truth(data)

    true_label_series = pd.Series(
        data.y.cpu().numpy(),
        index=sorted(G.nodes()),
    )
    heuristic_series = labels_df.set_index("node_id")["heuristic_label"]
    fraud_scores = labels_df.set_index("node_id")["fraud_score"]

    labels_np = data.y.cpu().numpy()
    train_mask_np = data.train_mask.cpu().numpy()
    val_mask_np = data.val_mask.cpu().numpy()
    test_mask_np = data.test_mask.cpu().numpy()
    verify_no_split_overlap(train_mask_np, val_mask_np, test_mask_np, labels_np)

    eval_val_mask_np = val_mask_np & (labels_np != -1)
    eval_mask_np = test_mask_np & (labels_np != -1)
    if eval_mask_np.sum() == 0:
        raise ValueError("No labeled nodes in test split for hybrid comparison")
    nodes = sorted(G.nodes())
    node_to_idx = {node: idx for idx, node in enumerate(nodes)}

    y_true_test = labels_np[eval_mask_np]

    h_scores_aligned = np.zeros(len(nodes), dtype=np.float32)
    for node in nodes:
        idx = node_to_idx[node]
        h_scores_aligned[idx] = fraud_scores.get(node, 0.0)

    h_preds_test = []
    for node in nodes:
        if node in node_to_idx:
            idx = node_to_idx[node]
            if eval_mask_np[idx]:
                h_preds_test.append(int(heuristic_series.get(node, 0)))
    h_preds_test = np.array(h_preds_test)

    heuristic_metrics = {
        "accuracy": accuracy_score(y_true_test, h_preds_test),
        "precision": precision_score(y_true_test, h_preds_test, zero_division=0),
        "recall": recall_score(y_true_test, h_preds_test, zero_division=0),
        "f1": f1_score(y_true_test, h_preds_test, zero_division=0),
        "roc_auc": _safe_roc_auc(y_true_test, h_scores_aligned[eval_mask_np]),
        "pr_auc": _safe_pr_auc(y_true_test, h_scores_aligned[eval_mask_np]),
    }

    _, gnn_probs = get_gnn_predictions(model, data, device)
    gnn_probs_np = gnn_probs.numpy()[:, 1]
    if gnn_history is not None and "best_threshold" in gnn_history:
        gnn_thr = float(gnn_history["best_threshold"])
    elif eval_val_mask_np.any():
        gnn_thr = float(_threshold_sweep(labels_np[eval_val_mask_np], gnn_probs_np[eval_val_mask_np])["threshold"])
    else:
        gnn_thr = 0.5

    gnn_probs_test = gnn_probs_np[eval_mask_np]
    y_pred_gnn = (gnn_probs_test >= gnn_thr).astype(int)

    gnn_metrics = {
        "accuracy": accuracy_score(y_true_test, y_pred_gnn),
        "precision": precision_score(y_true_test, y_pred_gnn, zero_division=0),
        "recall": recall_score(y_true_test, y_pred_gnn, zero_division=0),
        "f1": f1_score(y_true_test, y_pred_gnn, zero_division=0),
        "roc_auc": _safe_roc_auc(y_true_test, gnn_probs_test),
        "pr_auc": _safe_pr_auc(y_true_test, gnn_probs_test),
    }

    _, _, strategy_a_raw_metrics, _, _ = strategy_a_feature_augmentation(
        G,
        features_df,
        true_label_series,
        fraud_scores.to_dict(),
        device,
        data=data,
    )
    strategy_a_metrics = {
        k: strategy_a_raw_metrics[k]
        for k in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
    }

    best_alpha, best_threshold, strategy_b_metrics, fusion_results = strategy_b_late_fusion(
        gnn_probs,
        h_scores_aligned,
        data.y.cpu(),
        data.val_mask.cpu(),
        data.test_mask.cpu(),
        train_mask=data.train_mask.cpu(),
    )

    strategy_b_test_metrics = {
        k: strategy_b_metrics[k]
        for k in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
    }

    comparison = pd.DataFrame([
        {"Model": "Heuristic Only", **heuristic_metrics},
        {"Model": "GNN Only", **gnn_metrics},
        {"Model": "Hybrid (Strategy A)", **strategy_a_metrics},
        {
            "Model": "Hybrid (Strategy B, α={:.2f}, thr={:.2f})".format(best_alpha, best_threshold),
            **strategy_b_test_metrics,
        },
    ])

    logger.info("\n" + "=" * 70)
    logger.info("COMPARISON TABLE")
    logger.info("=" * 70)
    for _, row in comparison.iterrows():
        logger.info(
            "  %-35s  Acc=%.4f  P=%.4f  R=%.4f  F1=%.4f  ROC-AUC=%.4f  PR-AUC=%.4f",
            row["Model"], row["accuracy"], row["precision"],
            row["recall"], row["f1"], row["roc_auc"], row["pr_auc"]
        )
    logger.info("=" * 70)

    config.ensure_dirs()
    comparison.to_csv(
        config.RESULTS_DIR + "/model_comparison.csv", index=False
    )
    fusion_results.to_csv(
        config.RESULTS_DIR + "/alpha_sweep_results.csv", index=False
    )
    logger.info("  Results saved to outputs/results/")

    return comparison, fusion_results, best_alpha


if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from src.data_loader import load_dataset, build_graph, build_pyg_data
    from src.features import compute_all_features
    from src.heuristics import compute_fraud_scores, generate_heuristic_labels
    from src.train import train_model

    set_seeds()
    config.ensure_dirs()

    df, account_labels = load_dataset()
    G = build_graph(df)
    features_df = compute_all_features(G)
    scored_df = compute_fraud_scores(features_df)
    labels_df = generate_heuristic_labels(scored_df)
    data, scaler, node_to_idx = build_pyg_data(G, features_df)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, history = train_model(data, device)

    comparison, fusion_results, best_alpha = run_hybrid_comparison(
        G, features_df, labels_df, data, model, device
    )

    logger.info("\n✅ Hybrid model comparison complete!")
