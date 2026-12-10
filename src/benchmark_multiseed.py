"""Reproducible 3-seed Elliptic benchmark, temporal drift, and alert cost-curve generator."""

import argparse
import json
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import config
from src.data_loader import build_graph, build_pyg_data, load_data, set_seeds
from src.dynamic_graph import CANONICAL_FEATURE_COLUMNS, DynamicFraudGraph
from src.heuristics import compute_fraud_scores, evaluate_heuristic, generate_heuristic_labels
from src.hybrid import (
    _safe_pr_auc,
    _safe_roc_auc,
    strategy_a_feature_augmentation,
    strategy_b_late_fusion,
)
from src.splits import verify_no_split_overlap
from src.train import _binary_metrics, get_gnn_predictions, train_model
from src.tree_baseline import train_and_evaluate_tree_baseline

logger = config.setup_logging(__name__)

SEEDS = [42, 43, 44]
EXPECTED_ELLIPTIC_NUM_NODES = 203769
ARTIFACTS_DIR = os.path.join(PROJECT_ROOT, "artifacts")
ELLIPTIC_EXPECTED_PATHS = [
    os.path.join(config.RAW_DATA_DIR, "bitcoin", "elliptic_txs_features.csv"),
    os.path.join(config.RAW_DATA_DIR, "bitcoin", "elliptic_txs_edgelist.csv"),
    os.path.join(config.RAW_DATA_DIR, "bitcoin", "elliptic_txs_classes.csv"),
]


def verify_real_elliptic_present():
    """Ensure the real Elliptic dataset files exist on disk before running benchmark."""
    missing = [p for p in ELLIPTIC_EXPECTED_PATHS if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(
            "Real Elliptic dataset files are missing; refusing silent synthetic fallback. "
            f"Expected files not found: {missing}"
        )


def build_dynamic_canonical_features(df, all_nodes):
    """
    Stream transactions chronologically through DynamicFraudGraph and snapshot
    per Elliptic time-step boundary so every active node receives canonical features.
    """
    work = df[["sender_id", "receiver_id", "amount", "timestamp"]].copy()
    work["sender_id"] = work["sender_id"].astype(str)
    work["receiver_id"] = work["receiver_id"].astype(str)
    work["amount"] = pd.to_numeric(work["amount"], errors="coerce").fillna(0.0)
    work["ts_int"] = pd.to_datetime(work["timestamp"], errors="coerce").astype("int64") // 10**9
    work = work.sort_values(["ts_int", "sender_id", "receiver_id"], kind="mergesort").reset_index(drop=True)

    window_seconds = 7 * 24 * 60 * 60
    dg = DynamicFraudGraph(window_size=window_seconds)

    snapshots = []
    prev_ts = None
    for row in work.itertuples(index=False):
        ts = int(row.ts_int)
        if prev_ts is not None and ts != prev_ts:
            snap = dg.get_all_features()
            if not snap.empty:
                snapshots.append(snap)
        dg.add_transaction(row.sender_id, row.receiver_id, float(row.amount), ts)
        prev_ts = ts

    final_snap = dg.get_all_features()
    if not final_snap.empty:
        snapshots.append(final_snap)

    if not snapshots:
        raise RuntimeError("DynamicFraudGraph produced zero snapshots on Elliptic dataset")

    stacked = pd.concat(snapshots, ignore_index=True)
    stacked["node_id"] = stacked["node_id"].astype(str)
    agg = stacked.groupby("node_id", as_index=False)[CANONICAL_FEATURE_COLUMNS].mean()

    nodes_df = pd.DataFrame({"node_id": [str(n) for n in all_nodes]})
    merged = nodes_df.merge(agg, on="node_id", how="left")
    for col in CANONICAL_FEATURE_COLUMNS:
        merged[col] = pd.to_numeric(merged[col], errors="coerce").fillna(0.0)
    return merged


def _compute_temporal_drift_rows(model_name, seed, y_true_all, time_step_all, eval_mask_all, probs_all, threshold):
    rows = []
    for step in range(40, 50):
        step_mask = eval_mask_all & (time_step_all == step)
        if not step_mask.any():
            continue
        yt = y_true_all[step_mask]
        yp = probs_all[step_mask]
        yhat = (yp >= threshold).astype(int)
        m = _binary_metrics(yt, yhat, yp)
        rows.append(
            {
                "model": model_name,
                "seed": seed,
                "time_step": step,
                "n_nodes": int(step_mask.sum()),
                "n_fraud": int((yt == 1).sum()),
                "f1": m["f1"],
                "pr_auc": m["pr_auc"],
                "roc_auc": m["roc_auc"],
            }
        )
    return rows


def _compute_budget_rows(model_name, seed, y_test, test_probs, budgets=(0.01, 0.02, 0.05, 0.10)):
    n_test = len(y_test)
    total_fraud = max(int((y_test == 1).sum()), 1)
    order = np.argsort(-test_probs)
    y_sorted = y_test[order]

    rows = []
    for budget in budgets:
        k = max(1, min(n_test, int(round(budget * n_test))))
        tp = int((y_sorted[:k] == 1).sum())
        precision_k = float(tp / k)
        recall_k = float(tp / total_fraud)
        capture_rate_k = recall_k
        rows.append(
            {
                "model": model_name,
                "seed": seed,
                "budget_pct": budget * 100.0,
                "n_flagged": k,
                "tp": tp,
                "precision": precision_k,
                "recall": recall_k,
                "fraud_capture_rate": capture_rate_k,
            }
        )
    return rows


def plot_temporal_drift(drift_df, save_path, n_seeds=None):
    steps = sorted(drift_df["time_step"].unique())
    if n_seeds is None:
        n_seeds = max(1, int(drift_df["seed"].nunique())) if "seed" in drift_df.columns else len(SEEDS)
    models = [m for m in ["LightGBM Baseline", "GNN", "Hybrid A (Early Fusion)", "Hybrid B (Late Fusion)"] if m in drift_df["model"].unique()]
    palette = {
        "LightGBM Baseline": "#f39c12",
        "GNN": "#2980b9",
        "Hybrid A (Early Fusion)": "#27ae60",
        "Hybrid B (Late Fusion)": "#8e44ad",
    }

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharex=True)
    for ax, metric, title in [
        (axes[0], "f1", "Per-Time-Step Test F1 (Concept Drift, Steps 40–49)"),
        (axes[1], "pr_auc", "Per-Time-Step Test PR-AUC (Concept Drift, Steps 40–49)"),
    ]:
        for model_name in models:
            sub = drift_df[drift_df["model"] == model_name]
            agg = sub.groupby("time_step")[metric].agg(["mean", "std"]).reindex(steps)
            mean_vals = agg["mean"].to_numpy()
            std_vals = agg["std"].fillna(0.0).to_numpy()
            color = palette.get(model_name, "#333333")
            ax.plot(steps, mean_vals, marker="o", linewidth=2, label=model_name, color=color)
            ax.fill_between(steps, np.clip(mean_vals - std_vals, 0.0, 1.0), np.clip(mean_vals + std_vals, 0.0, 1.0), alpha=0.15, color=color)

        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("Elliptic Time Step", fontsize=11)
        ax.set_ylabel(metric.upper().replace("_", "-"), fontsize=11)
        ax.set_xticks(steps)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=9, loc="best")

    fig.suptitle(f"Elliptic Temporal Concept Drift Analysis ({n_seeds}-Seed Mean ± Std)", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_threshold_cost_curve(budget_df, save_path):
    budgets = sorted(budget_df["budget_pct"].unique())
    models = [
        m
        for m in [
            "Heuristic Baseline",
            "LightGBM Baseline",
            "GNN",
            "Hybrid A (Early Fusion)",
            "Hybrid B (Late Fusion)",
        ]
        if m in budget_df["model"].unique()
    ]
    palette = {
        "Heuristic Baseline": "#7f8c8d",
        "LightGBM Baseline": "#f39c12",
        "GNN": "#2980b9",
        "Hybrid A (Early Fusion)": "#27ae60",
        "Hybrid B (Late Fusion)": "#8e44ad",
    }

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharex=True)
    for model_name in models:
        sub = budget_df[budget_df["model"] == model_name]
        agg_p = sub.groupby("budget_pct")["precision"].agg(["mean", "std"]).reindex(budgets)
        agg_r = sub.groupby("budget_pct")["fraud_capture_rate"].agg(["mean", "std"]).reindex(budgets)
        color = palette.get(model_name, "#333333")

        p_m, p_s = agg_p["mean"].to_numpy(), agg_p["std"].fillna(0.0).to_numpy()
        r_m, r_s = agg_r["mean"].to_numpy(), agg_r["std"].fillna(0.0).to_numpy()

        axes[0].plot(budgets, p_m, marker="s", linewidth=2, label=model_name, color=color)
        axes[0].fill_between(budgets, np.clip(p_m - p_s, 0.0, 1.0), np.clip(p_m + p_s, 0.0, 1.0), alpha=0.12, color=color)

        axes[1].plot(budgets, r_m, marker="o", linewidth=2, label=model_name, color=color)
        axes[1].fill_between(budgets, np.clip(r_m - r_s, 0.0, 1.0), np.clip(r_m + r_s, 0.0, 1.0), alpha=0.12, color=color)

    axes[1].plot(budgets, [b / 100.0 for b in budgets], linestyle="--", color="#2c3e50", alpha=0.6, label="Random Baseline")

    axes[0].set_title("Alert Precision vs. Review Budget", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Flagged Accounts Budget (%)", fontsize=11)
    axes[0].set_ylabel("Precision", fontsize=11)
    axes[0].set_xticks(budgets)
    axes[0].set_xticklabels([f"{int(b)}%" for b in budgets])
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=9, loc="best")

    axes[1].set_title("Recall / Fraud Capture Rate vs. Review Budget", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Flagged Accounts Budget (%)", fontsize=11)
    axes[1].set_ylabel("Recall / Fraud Capture Rate", fontsize=11)
    axes[1].set_xticks(budgets)
    axes[1].set_xticklabels([f"{int(b)}%" for b in budgets])
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(fontsize=9, loc="best")

    fig.suptitle("Business Alert Review Budget Curve on Elliptic Test Set (Steps 40–49)", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _format_markdown_table(df):
    cols = list(df.columns)
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    lines = [header, sep]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def run_benchmark(epochs=35, patience=10, batch_size=512, jk_mode="cat", resume=True, seeds=None):
    verify_real_elliptic_present()
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    seed_cache_dir = os.path.join(ARTIFACTS_DIR, "seed_cache")
    os.makedirs(seed_cache_dir, exist_ok=True)
    config.ensure_dirs()

    seeds_to_run = list(SEEDS if seeds is None else seeds)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(
        "Running %d-seed Elliptic benchmark on device=%s (jk_mode=%s, epochs=%d, patience=%d, bs=%d, seeds=%s)",
        len(seeds_to_run),
        device,
        jk_mode,
        epochs,
        patience,
        batch_size,
        seeds_to_run,
    )

    df, account_labels = load_data()
    G = build_graph(df)
    if G.number_of_nodes() != EXPECTED_ELLIPTIC_NUM_NODES:
        raise RuntimeError(
            f"Expected real Elliptic graph with {EXPECTED_ELLIPTIC_NUM_NODES} nodes, got {G.number_of_nodes()}. "
            "Refusing to evaluate on non-Elliptic or synthetic fallback data."
        )
    all_nodes = sorted(G.nodes())

    cached_features_loaded = False
    if os.path.exists(config.NODE_FEATURES_PATH):
        cached_df = pd.read_csv(config.NODE_FEATURES_PATH)
        if len(cached_df) == EXPECTED_ELLIPTIC_NUM_NODES and set(["node_id"] + CANONICAL_FEATURE_COLUMNS).issubset(cached_df.columns):
            cached_df["node_id"] = cached_df["node_id"].astype(str)
            features_df = cached_df
            cached_features_loaded = True
            logger.info("Reused cached node features from %s (%d rows)", config.NODE_FEATURES_PATH, len(features_df))

    if not cached_features_loaded:
        features_df = build_dynamic_canonical_features(df, all_nodes)
        features_df.to_csv(config.NODE_FEATURES_PATH, index=False)
        logger.info("Saved canonical node features cache to %s", config.NODE_FEATURES_PATH)

    scored_df = compute_fraud_scores(features_df)
    labels_df = generate_heuristic_labels(scored_df)
    data, _, node_to_idx = build_pyg_data(G, features_df)
    assert data.num_nodes == EXPECTED_ELLIPTIC_NUM_NODES, (
        f"Expected {EXPECTED_ELLIPTIC_NUM_NODES} nodes in PyG Data, got {data.num_nodes}"
    )

    y_np = data.y.cpu().numpy()
    train_mask_np = data.train_mask.cpu().numpy()
    val_mask_np = data.val_mask.cpu().numpy()
    test_mask_np = data.test_mask.cpu().numpy()
    time_step_np = data.time_step.cpu().numpy()
    verify_no_split_overlap(train_mask_np, val_mask_np, test_mask_np, y_np)

    eval_test_mask = test_mask_np & (y_np != -1)
    y_test = y_np[eval_test_mask]

    # Align heuristic scores and predictions to node order
    labels_indexed = labels_df.copy()
    labels_indexed["node_id"] = labels_indexed["node_id"].astype(str)
    labels_indexed = labels_indexed.drop_duplicates(subset=["node_id"]).set_index("node_id")
    node_strs = [str(n) for n in all_nodes]
    h_scores_all = labels_indexed.reindex(node_strs)["fraud_score"].fillna(0.0).to_numpy(dtype=np.float32)

    h_train_min = float(h_scores_all[train_mask_np].min())
    h_train_max = float(h_scores_all[train_mask_np].max())
    if h_train_max > h_train_min:
        h_scores_norm_all = np.clip((h_scores_all - h_train_min) / (h_train_max - h_train_min), 0.0, 1.0)
    else:
        h_scores_norm_all = np.zeros_like(h_scores_all)

    h_train_thr = float(np.quantile(h_scores_all[train_mask_np], 1.0 - config.HEURISTIC_FRAUD_THRESHOLD))
    h_preds_train_fit = (h_scores_all >= h_train_thr).astype(np.int64)
    h_test_metrics = _binary_metrics(y_test, h_preds_train_fit[eval_test_mask], h_scores_all[eval_test_mask])
    logger.info("Train-only heuristic quantile threshold (top %.0f%%): %.6f", config.HEURISTIC_FRAUD_THRESHOLD * 100, h_train_thr)
    fraud_scores_dict = dict(zip(node_strs, h_scores_all.tolist()))
    true_label_series = pd.Series(y_np, index=all_nodes)

    per_seed_rows = []
    drift_rows = []
    budget_rows = []
    tree_label_name = "LightGBM Baseline"

    for seed in seeds_to_run:
        cache_path = os.path.join(seed_cache_dir, f"seed_{seed}_jk{jk_mode}_ep{epochs}_bs{batch_size}.json")
        if resume and os.path.exists(cache_path):
            with open(cache_path, "r", encoding="utf-8") as fh:
                cached = json.load(fh)
            updated_rows = [
                {"model": "Heuristic Baseline", "seed": seed, **h_test_metrics}
                if r.get("model") == "Heuristic Baseline"
                else r
                for r in cached["per_seed_rows"]
            ]
            per_seed_rows.extend(updated_rows)
            drift_rows.extend(cached["drift_rows"])
            budget_rows.extend(cached["budget_rows"])
            tree_label_name = cached.get("tree_label_name", tree_label_name)
            logger.info("Loaded cached benchmark results for seed=%d from %s", seed, cache_path)
            continue

        seed_per_seed_rows = []
        seed_drift_rows = []
        seed_budget_rows = []

        logger.info("=" * 72)
        logger.info("BENCHMARK SEED %d", seed)
        logger.info("=" * 72)

        # 1. Heuristic Baseline
        seed_per_seed_rows.append({"model": "Heuristic Baseline", "seed": seed, **h_test_metrics})
        seed_budget_rows.extend(_compute_budget_rows("Heuristic Baseline", seed, y_test, h_scores_all[eval_test_mask]))

        # 2. Tree Baseline (LightGBM / XGBoost / HistGB)
        tree_res = train_and_evaluate_tree_baseline(
            data.x.cpu().numpy(),
            y_np,
            train_mask_np,
            val_mask_np,
            test_mask_np,
            seed=seed,
        )
        tree_label_name = f"{tree_res['backend']} Baseline"
        seed_per_seed_rows.append({"model": tree_label_name, "seed": seed, **tree_res["test_metrics"]})
        seed_drift_rows.extend(
            _compute_temporal_drift_rows(
                tree_label_name,
                seed,
                y_np,
                time_step_np,
                eval_test_mask,
                tree_res["all_probs"],
                tree_res["best_threshold"],
            )
        )
        seed_budget_rows.extend(_compute_budget_rows(tree_label_name, seed, y_test, tree_res["test_probs"]))

        # 3. GNN (fixed logit-difference AsymmetricFocalLoss)
        set_seeds(seed)
        gnn_model, gnn_hist = train_model(
            data,
            device=device,
            epochs=epochs,
            patience=patience,
            batch_size=batch_size,
            jk_mode=jk_mode,
        )
        eval_nodes_mask = (data.val_mask | data.test_mask) & (data.y != -1)
        _, gnn_probs_t = get_gnn_predictions(
            gnn_model,
            data,
            device=device,
            batch_size=batch_size,
            node_mask=eval_nodes_mask,
        )
        gnn_probs_all = gnn_probs_t.cpu().numpy()[:, 1]
        gnn_thr = float(gnn_hist["best_threshold"])
        seed_per_seed_rows.append({"model": "GNN", "seed": seed, **gnn_hist["test_metrics"]})
        seed_drift_rows.extend(
            _compute_temporal_drift_rows("GNN", seed, y_np, time_step_np, eval_test_mask, gnn_probs_all, gnn_thr)
        )
        seed_budget_rows.extend(_compute_budget_rows("GNN", seed, y_test, gnn_probs_all[eval_test_mask]))

        del gnn_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # 4. Hybrid A (Early Fusion on shared masks)
        _, hybrid_a_probs_t, hybrid_a_metrics, hybrid_a_model, hybrid_a_hist = strategy_a_feature_augmentation(
            G,
            features_df,
            true_label_series,
            fraud_scores_dict,
            device=device,
            data=data,
            seed=seed,
            epochs=epochs,
            patience=patience,
            batch_size=batch_size,
            jk_mode=jk_mode,
        )
        del hybrid_a_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        hybrid_a_probs_all = hybrid_a_probs_t.cpu().numpy()[:, 1]
        hybrid_a_thr = float(hybrid_a_hist["best_threshold"])
        seed_per_seed_rows.append({"model": "Hybrid A (Early Fusion)", "seed": seed, **hybrid_a_metrics})
        seed_drift_rows.extend(
            _compute_temporal_drift_rows(
                "Hybrid A (Early Fusion)",
                seed,
                y_np,
                time_step_np,
                eval_test_mask,
                hybrid_a_probs_all,
                hybrid_a_thr,
            )
        )
        seed_budget_rows.extend(_compute_budget_rows("Hybrid A (Early Fusion)", seed, y_test, hybrid_a_probs_all[eval_test_mask]))

        # 5. Hybrid B (Late Fusion on shared masks)
        best_alpha, best_b_thr, hybrid_b_metrics, _ = strategy_b_late_fusion(
            gnn_probs_t,
            h_scores_all,
            data.y.cpu(),
            data.val_mask.cpu(),
            data.test_mask.cpu(),
            train_mask=data.train_mask.cpu(),
        )
        hybrid_b_probs_all = best_alpha * gnn_probs_all + (1.0 - best_alpha) * h_scores_norm_all
        seed_per_seed_rows.append(
            {
                "model": "Hybrid B (Late Fusion)",
                "seed": seed,
                **{k: hybrid_b_metrics[k] for k in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]},
            }
        )
        seed_drift_rows.extend(
            _compute_temporal_drift_rows(
                "Hybrid B (Late Fusion)",
                seed,
                y_np,
                time_step_np,
                eval_test_mask,
                hybrid_b_probs_all,
                float(best_b_thr),
            )
        )
        seed_budget_rows.extend(_compute_budget_rows("Hybrid B (Late Fusion)", seed, y_test, hybrid_b_probs_all[eval_test_mask]))

        with open(cache_path, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "seed": seed,
                    "tree_label_name": tree_label_name,
                    "per_seed_rows": seed_per_seed_rows,
                    "drift_rows": seed_drift_rows,
                    "budget_rows": seed_budget_rows,
                },
                fh,
                indent=2,
            )

        per_seed_rows.extend(seed_per_seed_rows)
        drift_rows.extend(seed_drift_rows)
        budget_rows.extend(seed_budget_rows)
        logger.info("Saved checkpoint for seed=%d -> %s", seed, cache_path)

    per_seed_df = pd.DataFrame(per_seed_rows)
    per_seed_df.to_csv(os.path.join(ARTIFACTS_DIR, "multiseed_per_seed.csv"), index=False)

    model_order = [
        "Heuristic Baseline",
        tree_label_name,
        "GNN",
        "Hybrid A (Early Fusion)",
        "Hybrid B (Late Fusion)",
    ]
    metric_cols = ["pr_auc", "roc_auc", "f1", "precision", "recall"]
    pretty_names = {
        "pr_auc": "PR-AUC",
        "roc_auc": "ROC-AUC",
        "f1": "F1",
        "precision": "Precision",
        "recall": "Recall",
    }

    summary_rows = []
    md_rows = []
    for m_name in model_order:
        sub = per_seed_df[per_seed_df["model"] == m_name]
        row = {"Model": m_name}
        md_row = {"Model": m_name}
        for col in metric_cols:
            mean_v = float(sub[col].mean())
            std_v = float(sub[col].std(ddof=1)) if len(sub) > 1 else 0.0
            row[f"{col}_mean"] = mean_v
            row[f"{col}_std"] = std_v
            row[pretty_names[col]] = f"{mean_v:.4f} ± {std_v:.4f}"
            md_row[pretty_names[col]] = f"{mean_v:.4f} ± {std_v:.4f}"
        summary_rows.append(row)
        md_rows.append(md_row)

    summary_df = pd.DataFrame(summary_rows)
    summary_path = os.path.join(ARTIFACTS_DIR, "multiseed_metrics.csv")
    summary_df.to_csv(summary_path, index=False)

    drift_df = pd.DataFrame(drift_rows)
    drift_df.to_csv(os.path.join(ARTIFACTS_DIR, "temporal_drift_metrics.csv"), index=False)
    plot_temporal_drift(drift_df, os.path.join(ARTIFACTS_DIR, "temporal_drift_f1.png"), n_seeds=len(seeds_to_run))

    budget_df = pd.DataFrame(budget_rows)
    budget_df.to_csv(os.path.join(ARTIFACTS_DIR, "threshold_cost_metrics.csv"), index=False)
    plot_threshold_cost_curve(budget_df, os.path.join(ARTIFACTS_DIR, "threshold_cost_curve.png"))

    md_df = pd.DataFrame(md_rows)
    seed_label = f"{seeds_to_run[0]}–{seeds_to_run[-1]}" if len(seeds_to_run) > 1 else str(seeds_to_run[0])
    print(f"\n### {len(seeds_to_run)}-Seed Elliptic Test Benchmark (mean ± std, seeds {seed_label})\n")
    print(_format_markdown_table(md_df))
    print(f"\nSaved summary CSV: {summary_path}")
    print(f"Saved temporal drift plot: {os.path.join(ARTIFACTS_DIR, 'temporal_drift_f1.png')}")
    print(f"Saved threshold cost curve: {os.path.join(ARTIFACTS_DIR, 'threshold_cost_curve.png')}")

    return summary_df


def _parse_args():
    parser = argparse.ArgumentParser(description="Multi-seed Elliptic fraud detection benchmark")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--jk-mode", type=str, default="cat", choices=["cat", "lstm"])
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--no-resume", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_benchmark(
        epochs=args.epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        jk_mode=args.jk_mode,
        resume=not args.no_resume,
        seeds=args.seeds,
    )
