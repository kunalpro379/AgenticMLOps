"""SHAP Explainability & Permutation Feature Importance Engine."""

from __future__ import annotations

from typing import Any

import numpy as np
import shap
from sklearn.inspection import permutation_importance

from core.domain.models import ProblemType
from core.interfaces.contracts import ModelAdapter


def explain_model(
    adapter: ModelAdapter,
    model: Any,
    X_sample: Any,
    y_sample: np.ndarray | None,
    feature_names: list[str],
    problem_type: ProblemType,
) -> dict[str, Any]:
    """Compute SHAP feature attributions (TreeExplainer) with permutation & native importance fallback."""
    X_sub = X_sample.iloc[: min(120, len(X_sample))] if hasattr(X_sample, "iloc") else X_sample[:120]
    y_sub = y_sample[: len(X_sub)] if y_sample is not None else None

    method = "native_feature_importance"
    shap_importances: dict[str, float] = {}

    # Unwrap FLAML or sklearn Pipeline estimator for TreeExplainer
    target_est = model
    if hasattr(model, "model") and hasattr(model.model, "estimator"):
        target_est = model.model.estimator
    elif hasattr(model, "named_steps") and "model" in model.named_steps:
        target_est = model.named_steps["model"]

    try:
        explainer = shap.TreeExplainer(target_est)
        shap_vals = explainer.shap_values(X_sub)
        if isinstance(shap_vals, list):
            arr = np.mean([np.abs(np.asarray(v)) for v in shap_vals], axis=0)
        else:
            arr = np.abs(np.asarray(shap_vals))
        if arr.ndim == 3:
            mean_abs = np.mean(arr, axis=(0, 2))
        elif arr.ndim == 2:
            mean_abs = np.mean(arr, axis=0)
        else:
            mean_abs = arr
        total = float(np.sum(mean_abs))
        if total > 0 and len(mean_abs) == len(feature_names):
            normed = mean_abs / total
            pairs = sorted(zip(feature_names, normed.tolist()), key=lambda x: x[1], reverse=True)
            shap_importances = {k: round(float(v), 5) for k, v in pairs[:15]}
            method = "shap_tree_explainer"
    except Exception:
        pass

    native = adapter.feature_importances(model, feature_names)

    # Permutation importance fallback if SHAP unavailable
    if not shap_importances and y_sub is not None and problem_type not in (
        ProblemType.CLUSTERING,
        ProblemType.ANOMALY_DETECTION,
    ):
        try:
            scoring = "roc_auc" if problem_type == ProblemType.BINARY_CLASSIFICATION else (
                "f1_macro" if problem_type == ProblemType.MULTICLASS_CLASSIFICATION else "r2"
            )
            perm = permutation_importance(model, X_sub, y_sub, n_repeats=3, random_state=42, scoring=scoring)
            vals = np.maximum(0.0, perm.importances_mean)
            total = float(vals.sum())
            if total > 0:
                vals = vals / total
            pairs = sorted(zip(feature_names, vals.tolist()), key=lambda x: x[1], reverse=True)
            shap_importances = {k: round(float(v), 5) for k, v in pairs[:15]}
            method = "permutation_importance"
        except Exception:
            pass

    final_importances = shap_importances or dict(list(native.items())[:15])
    top_drivers = [
        {"feature": feat, "importance": score}
        for feat, score in list(final_importances.items())[:10]
    ]
    return {
        "method": method,
        "top_features": top_drivers,
        "feature_importances": final_importances,
        "native_importances": dict(list(native.items())[:15]),
    }
