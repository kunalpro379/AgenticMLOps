"""Model Evaluation, Cross-Validation, Holdout Metrics & Weakness/Error Analysis Engine."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
    silhouette_score,
)
from sklearn.model_selection import KFold, StratifiedKFold

from core.domain.models import ProblemType
from core.interfaces.contracts import ModelAdapter


def compute_metrics(
    problem_type: ProblemType,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute standardized task-appropriate evaluation metrics and primary optimization score."""
    if problem_type == ProblemType.BINARY_CLASSIFICATION:
        acc = float(accuracy_score(y_true, y_pred))
        f1 = float(f1_score(y_true, y_pred, average="binary", zero_division=0))
        prec = float(precision_score(y_true, y_pred, average="binary", zero_division=0))
        rec = float(recall_score(y_true, y_pred, average="binary", zero_division=0))
        cm = confusion_matrix(y_true, y_pred).tolist()
        metrics: dict[str, Any] = {
            "accuracy": round(acc, 5),
            "f1": round(f1, 5),
            "precision": round(prec, 5),
            "recall": round(rec, 5),
            "confusion_matrix": cm,
        }
        if y_proba is not None and y_proba.ndim == 2 and y_proba.shape[1] >= 2:
            auc = float(roc_auc_score(y_true, y_proba[:, 1]))
            ll = float(log_loss(y_true, np.clip(y_proba, 1e-7, 1 - 1e-7)))
            metrics["roc_auc"] = round(auc, 5)
            metrics["log_loss"] = round(ll, 5)
            metrics["primary_metric"] = "roc_auc"
            metrics["primary_score"] = round(auc, 5)
        else:
            metrics["primary_metric"] = "f1"
            metrics["primary_score"] = round(f1, 5)
        return metrics

    if problem_type == ProblemType.MULTICLASS_CLASSIFICATION:
        acc = float(accuracy_score(y_true, y_pred))
        f1_m = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        prec_m = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
        rec_m = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
        return {
            "accuracy": round(acc, 5),
            "f1_macro": round(f1_m, 5),
            "precision_macro": round(prec_m, 5),
            "recall_macro": round(rec_m, 5),
            "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
            "primary_metric": "f1_macro",
            "primary_score": round(f1_m, 5),
        }

    if problem_type in (ProblemType.REGRESSION, ProblemType.TIME_SERIES_FORECASTING):
        r2 = float(r2_score(y_true, y_pred))
        rmse = float(root_mean_squared_error(y_true, y_pred))
        mae = float(mean_absolute_error(y_true, y_pred))
        denom = np.where(np.abs(y_true) > 1e-6, np.abs(y_true), 1.0)
        mape = float(np.mean(np.abs((y_true - y_pred) / denom)))
        return {
            "r2": round(r2, 5),
            "rmse": round(rmse, 5),
            "mae": round(mae, 5),
            "mape": round(mape, 5),
            "primary_metric": "r2",
            "primary_score": round(r2, 5),
        }

    return {"primary_metric": "score", "primary_score": 0.0}


def cross_validate_adapter(
    adapter: ModelAdapter,
    X_train: Any,
    y_train: np.ndarray,
    problem_type: ProblemType,
    cv_folds: int = 3,
    params: dict[str, Any] | None = None,
    time_budget: int | None = None,
) -> dict[str, Any]:
    """Run strict out-of-fold CV on training data and return mean/std CV score + fitted full model."""
    if problem_type == ProblemType.CLUSTERING:
        fitted = adapter.fit(X_train, None, problem_type=problem_type, params=params)
        labels = adapter.predict(fitted["model"], X_train)
        sil = float(silhouette_score(X_train, labels)) if len(set(labels)) > 1 else 0.0
        return {
            "model": fitted["model"],
            "best_params": fitted["best_params"],
            "metadata": fitted["metadata"],
            "cv_primary_score": round(sil, 5),
            "cv_std": 0.0,
            "train_primary_score": round(sil, 5),
            "cv_metrics": {"silhouette": round(sil, 5), "primary_metric": "silhouette", "primary_score": round(sil, 5)},
        }

    if problem_type == ProblemType.ANOMALY_DETECTION:
        fitted = adapter.fit(X_train, None, problem_type=problem_type, params=params)
        preds = adapter.predict(fitted["model"], X_train)
        anomaly_rate = float(np.mean(preds == -1))
        return {
            "model": fitted["model"],
            "best_params": fitted["best_params"],
            "metadata": fitted["metadata"],
            "cv_primary_score": round(1.0 - abs(anomaly_rate - 0.05), 5),
            "cv_std": 0.0,
            "train_primary_score": round(1.0 - abs(anomaly_rate - 0.05), 5),
            "cv_metrics": {"anomaly_rate": round(anomaly_rate, 5), "primary_metric": "anomaly_separation"},
        }

    # For FLAML, it runs internal CV within its time budget, so evaluate on a clean split or 3-fold
    if adapter.family_name == "flaml_automl":
        is_clf = problem_type in (
            ProblemType.BINARY_CLASSIFICATION,
            ProblemType.MULTICLASS_CLASSIFICATION,
        )
        splitter = (
            StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
            if is_clf
            else KFold(n_splits=cv_folds, shuffle=True, random_state=42)
        )
        tr_idx, va_idx = next(splitter.split(X_train, y_train))
        X_tr = X_train.iloc[tr_idx] if hasattr(X_train, "iloc") else X_train[tr_idx]
        X_va = X_train.iloc[va_idx] if hasattr(X_train, "iloc") else X_train[va_idx]
        y_tr, y_va = y_train[tr_idx], y_train[va_idx]
        fitted_val = adapter.fit(X_tr, y_tr, problem_type=problem_type, params=params, time_budget=time_budget)
        val_m = compute_metrics(
            problem_type,
            y_va,
            adapter.predict(fitted_val["model"], X_va),
            adapter.predict_proba(fitted_val["model"], X_va),
        )
        tr_m = compute_metrics(
            problem_type,
            y_tr,
            adapter.predict(fitted_val["model"], X_tr),
            adapter.predict_proba(fitted_val["model"], X_tr),
        )
        # Refit on complete X_train
        fitted_full = adapter.fit(
            X_train,
            y_train,
            problem_type=problem_type,
            params=params,
            time_budget=max(4, (time_budget or 8) // 2),
        )
        return {
            "model": fitted_full["model"],
            "best_params": fitted_full["best_params"],
            "metadata": fitted_full["metadata"],
            "cv_primary_score": val_m["primary_score"],
            "cv_std": 0.0,
            "train_primary_score": tr_m["primary_score"],
            "cv_metrics": val_m,
        }

    is_clf = problem_type in (
        ProblemType.BINARY_CLASSIFICATION,
        ProblemType.MULTICLASS_CLASSIFICATION,
    )
    if is_clf:
        splitter = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    elif problem_type == ProblemType.TIME_SERIES_FORECASTING:
        from sklearn.model_selection import TimeSeriesSplit

        splitter = TimeSeriesSplit(n_splits=cv_folds)
    else:
        splitter = KFold(n_splits=cv_folds, shuffle=True, random_state=42)

    fold_scores: list[float] = []
    train_scores: list[float] = []
    last_metrics: dict[str, Any] = {}

    for tr_idx, va_idx in splitter.split(X_train, y_train):
        X_tr = X_train.iloc[tr_idx] if hasattr(X_train, "iloc") else X_train[tr_idx]
        X_va = X_train.iloc[va_idx] if hasattr(X_train, "iloc") else X_train[va_idx]
        y_tr, y_va = y_train[tr_idx], y_train[va_idx]

        fitted = adapter.fit(X_tr, y_tr, problem_type=problem_type, params=params)
        va_m = compute_metrics(
            problem_type,
            y_va,
            adapter.predict(fitted["model"], X_va),
            adapter.predict_proba(fitted["model"], X_va),
        )
        tr_m = compute_metrics(
            problem_type,
            y_tr,
            adapter.predict(fitted["model"], X_tr),
            adapter.predict_proba(fitted["model"], X_tr),
        )
        fold_scores.append(va_m["primary_score"])
        train_scores.append(tr_m["primary_score"])
        last_metrics = va_m

    full_fit = adapter.fit(X_train, y_train, problem_type=problem_type, params=params)
    return {
        "model": full_fit["model"],
        "best_params": full_fit["best_params"],
        "metadata": full_fit["metadata"],
        "cv_primary_score": round(float(np.mean(fold_scores)), 5),
        "cv_std": round(float(np.std(fold_scores)), 5),
        "train_primary_score": round(float(np.mean(train_scores)), 5),
        "cv_metrics": {**last_metrics, "primary_score": round(float(np.mean(fold_scores)), 5)},
    }


def diagnose_model_weaknesses(
    problem_type: ProblemType,
    cv_score: float,
    train_score: float,
    cv_std: float,
    holdout_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Identify concrete weaknesses (overfitting, variance, recall gap) to guide autonomous next iterations."""
    weaknesses: list[str] = []
    recommended_actions: list[str] = []

    gap = train_score - cv_score
    if gap > 0.08:
        weaknesses.append(f"Overfitting detected (train={train_score:.3f} vs CV={cv_score:.3f}, gap={gap:.3f})")
        recommended_actions.append("optuna_regularized_hpo")

    if cv_std > 0.05:
        weaknesses.append(f"High cross-validation variance (std={cv_std:.3f})")
        recommended_actions.append("feature_engineering_and_selection")

    if cv_score < 0.85:
        weaknesses.append(f"Headroom remaining on primary CV score ({cv_score:.3f})")
        recommended_actions.append("feature_engineering_round")
        recommended_actions.append("flaml_and_optuna_tuning")

    if holdout_metrics and problem_type == ProblemType.BINARY_CLASSIFICATION:
        rec = holdout_metrics.get("recall", 1.0)
        prec = holdout_metrics.get("precision", 1.0)
        if abs(rec - prec) > 0.20:
            weaknesses.append(f"Precision/recall imbalance (precision={prec:.3f}, recall={rec:.3f})")
            recommended_actions.append("threshold_calibration")

    return {
        "overfitting_gap": round(gap, 5),
        "weaknesses": weaknesses,
        "recommended_actions": list(dict.fromkeys(recommended_actions)),
    }
