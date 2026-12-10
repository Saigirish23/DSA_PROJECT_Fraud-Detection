"""Tabular gradient-boosted tree baseline evaluated on shared canonical splits."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

import config
from src.splits import verify_no_split_overlap

logger = config.setup_logging(__name__)


def _safe_roc_auc(y_true, y_prob):
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    if y_true.size == 0 or len(np.unique(y_true)) < 2:
        return 0.5
    return float(roc_auc_score(y_true, y_prob))


def _safe_pr_auc(y_true, y_prob):
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    if y_true.size == 0 or len(np.unique(y_true)) < 2:
        return float(y_true.mean()) if y_true.size else 0.0
    return float(average_precision_score(y_true, y_prob))


def compute_binary_metrics(y_true, y_pred, y_prob):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_prob = np.asarray(y_prob)
    if y_true.size == 0:
        return {
            "accuracy": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "roc_auc": 0.5,
            "pr_auc": 0.0,
        }
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": _safe_roc_auc(y_true, y_prob),
        "pr_auc": _safe_pr_auc(y_true, y_prob),
    }


def tune_threshold_f1_prauc(y_val, val_prob, start=0.05, end=0.95, step=0.01):
    """
    Select classification threshold on validation probabilities maximizing F1,
    tie-broken by PR-AUC (and precision if still tied).
    """
    y_val = np.asarray(y_val)
    val_prob = np.asarray(val_prob)
    val_pr_auc = _safe_pr_auc(y_val, val_prob)

    thresholds = np.arange(start, end + 1e-9, step)
    best = {
        "threshold": 0.50,
        "f1": -1.0,
        "pr_auc": val_pr_auc,
        "precision": -1.0,
        "recall": 0.0,
    }

    for thr in thresholds:
        pred = (val_prob >= thr).astype(int)
        f1 = float(f1_score(y_val, pred, zero_division=0))
        prec = float(precision_score(y_val, pred, zero_division=0))
        rec = float(recall_score(y_val, pred, zero_division=0))
        score_key = (round(f1, 12), round(val_pr_auc, 12), round(prec, 12))
        best_key = (round(best["f1"], 12), round(best["pr_auc"], 12), round(best["precision"], 12))
        if score_key > best_key:
            best = {
                "threshold": float(thr),
                "f1": f1,
                "pr_auc": val_pr_auc,
                "precision": prec,
                "recall": rec,
            }
    return best


def _build_tree_estimator(y_train, seed=42):
    n_pos = int((y_train == 1).sum())
    n_neg = int((y_train == 0).sum())
    scale_pos = float(n_neg / max(n_pos, 1))

    try:
        import lightgbm as lgb

        model = lgb.LGBMClassifier(
            n_estimators=500,
            learning_rate=0.05,
            num_leaves=31,
            subsample_for_bin=50000,
            colsample_bytree=0.8,
            subsample=0.8,
            subsample_freq=1,
            min_child_samples=20,
            class_weight="balanced",
            random_state=int(seed),
            n_jobs=-1,
            verbose=-1,
        )
        return "LightGBM", model, lgb
    except ImportError:
        logger.warning("LightGBM not installed; trying XGBoost fallback")

    try:
        import xgboost as xgb

        model = xgb.XGBClassifier(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos,
            eval_metric="aucpr",
            random_state=int(seed),
            n_jobs=-1,
        )
        return "XGBoost", model, xgb
    except ImportError:
        logger.warning("XGBoost not installed; falling back to HistGradientBoostingClassifier")

    from sklearn.ensemble import HistGradientBoostingClassifier

    model = HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=31,
        class_weight="balanced",
        early_stopping=True,
        random_state=int(seed),
    )
    return "HistGradientBoostingClassifier", model, None


def train_and_evaluate_tree_baseline(
    X,
    y,
    train_mask,
    val_mask,
    test_mask,
    seed=config.RANDOM_SEED,
):
    """
    Train LightGBM/XGBoost/HistGB on canonical node features using shared masks,
    tune threshold on validation set, and return predictions & test metrics.
    """
    X_np = np.asarray(X, dtype=np.float32)
    y_np = np.asarray(y, dtype=np.int64)
    train_mask_np = np.asarray(train_mask, dtype=bool)
    val_mask_np = np.asarray(val_mask, dtype=bool)
    test_mask_np = np.asarray(test_mask, dtype=bool)

    verify_no_split_overlap(train_mask_np, val_mask_np, test_mask_np, y_np)

    tr = train_mask_np & (y_np >= 0)
    va = val_mask_np & (y_np >= 0)
    te = test_mask_np & (y_np >= 0)

    if not tr.any() or not va.any() or not te.any():
        raise ValueError("Train, validation, and test masks must all contain labeled nodes")

    X_train, y_train = X_np[tr], y_np[tr]
    X_val, y_val = X_np[va], y_np[va]
    X_test, y_test = X_np[te], y_np[te]

    backend, model, pkg = _build_tree_estimator(y_train, seed=seed)
    logger.info("Training tabular tree baseline (%s) with seed=%d...", backend, seed)

    if backend == "LightGBM":
        try:
            model.fit(
                X_train,
                y_train,
                eval_X=X_val,
                eval_y=y_val,
                eval_metric="average_precision",
                callbacks=[pkg.early_stopping(stopping_rounds=50, verbose=False)],
            )
        except TypeError:
            model.fit(
                X_train,
                y_train,
                eval_set=[(X_val, y_val)],
                eval_metric="average_precision",
                callbacks=[pkg.early_stopping(stopping_rounds=50, verbose=False)],
            )
    elif backend == "XGBoost":
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
    else:
        model.fit(X_train, y_train)

    all_probs = model.predict_proba(X_np)[:, 1].astype(np.float32)
    val_probs = all_probs[va]
    test_probs = all_probs[te]

    thr_info = tune_threshold_f1_prauc(y_val, val_probs)
    best_threshold = float(thr_info["threshold"])

    val_pred = (val_probs >= best_threshold).astype(int)
    test_pred = (test_probs >= best_threshold).astype(int)

    val_metrics = compute_binary_metrics(y_val, val_pred, val_probs)
    test_metrics = compute_binary_metrics(y_test, test_pred, test_probs)

    logger.info(
        "  [%s] val_thr=%.2f | test PR-AUC=%.4f ROC-AUC=%.4f F1=%.4f P=%.4f R=%.4f",
        backend,
        best_threshold,
        test_metrics["pr_auc"],
        test_metrics["roc_auc"],
        test_metrics["f1"],
        test_metrics["precision"],
        test_metrics["recall"],
    )

    return {
        "backend": backend,
        "model": model,
        "best_threshold": best_threshold,
        "all_probs": all_probs,
        "val_probs": val_probs,
        "test_probs": test_probs,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
    }


if __name__ == "__main__":
    import sys

    sys.path.insert(0, ".")
    from src.data_loader import build_graph, build_pyg_data, load_data, set_seeds
    from src.features import compute_all_features

    set_seeds()
    df, _ = load_data()
    G = build_graph(df)
    features_df = compute_all_features(G, transactions_df=df)
    data, _, _ = build_pyg_data(G, features_df)

    result = train_and_evaluate_tree_baseline(
        data.x.numpy(),
        data.y.numpy(),
        data.train_mask.numpy(),
        data.val_mask.numpy(),
        data.test_mask.numpy(),
        seed=config.RANDOM_SEED,
    )
    print(f"Backend: {result['backend']} | Best thr: {result['best_threshold']:.2f}")
    print("Test metrics:", result["test_metrics"])
