"""Optuna Hyperparameter Optimization Engine with TPE Sampler and Median/SuccessiveHalving Pruning."""

from __future__ import annotations

from typing import Any

import numpy as np
import optuna
from sklearn.metrics import f1_score, r2_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold

from automl.models.adapters import ModelAdapterRegistry, build_default_model_registry
from core.domain.models import ProblemType

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _score_fold(
    problem_type: ProblemType,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None,
) -> float:
    if problem_type == ProblemType.BINARY_CLASSIFICATION:
        if y_proba is not None and y_proba.ndim == 2 and y_proba.shape[1] >= 2:
            return float(roc_auc_score(y_true, y_proba[:, 1]))
        return float(f1_score(y_true, y_pred, average="binary", zero_division=0))
    if problem_type == ProblemType.MULTICLASS_CLASSIFICATION:
        return float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    return float(r2_score(y_true, y_pred))


def _suggest_params(trial: optuna.Trial, model_family: str) -> dict[str, Any]:
    if model_family == "lightgbm":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 60, 260),
            "num_leaves": trial.suggest_int("num_leaves", 15, 63),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.20, log=True),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 1.0),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 30),
        }
    if model_family == "xgboost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 60, 260),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.20, log=True),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 10.0, log=True),
        }
    if model_family == "catboost":
        return {
            "iterations": trial.suggest_int("iterations", 80, 260),
            "depth": trial.suggest_int("depth", 4, 7),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.20, log=True),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 10.0),
        }
    if model_family == "random_forest":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 80, 260),
            "max_depth": trial.suggest_int("max_depth", 4, 18),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 8),
        }
    if model_family == "logistic_regression":
        return {"C": trial.suggest_float("C", 0.01, 20.0, log=True)}
    if model_family == "ridge":
        return {"alpha": trial.suggest_float("alpha", 0.01, 50.0, log=True)}
    return {}


def tune_with_optuna(
    X_train: Any,
    y_train: np.ndarray,
    problem_type: ProblemType,
    model_family: str,
    n_trials: int = 8,
    timeout_seconds: int = 25,
    cv_folds: int = 3,
    registry: ModelAdapterRegistry | None = None,
) -> dict[str, Any]:
    """Run pruned Optuna TPE hyperparameter optimization and refit best model on full X_train."""
    reg = registry or build_default_model_registry()
    adapter = reg.get(model_family)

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
    splits = list(splitter.split(X_train, y_train))

    def objective(trial: optuna.Trial) -> float:
        params = _suggest_params(trial, model_family)
        fold_scores: list[float] = []
        for fold_idx, (tr_idx, va_idx) in enumerate(splits):
            X_tr = X_train.iloc[tr_idx] if hasattr(X_train, "iloc") else X_train[tr_idx]
            X_va = X_train.iloc[va_idx] if hasattr(X_train, "iloc") else X_train[va_idx]
            y_tr, y_va = y_train[tr_idx], y_train[va_idx]

            fitted = adapter.fit(X_tr, y_tr, problem_type=problem_type, params=params)
            preds = adapter.predict(fitted["model"], X_va)
            proba = adapter.predict_proba(fitted["model"], X_va)
            score = _score_fold(problem_type, y_va, preds, proba)
            fold_scores.append(score)

            # Report intermediate cumulative CV mean so MedianPruner can prune weak trials early
            trial.report(float(np.mean(fold_scores)), step=fold_idx)
            if trial.should_prune():
                raise optuna.TrialPruned()

        return float(np.mean(fold_scores))

    sampler = optuna.samplers.TPESampler(seed=42)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=1)
    study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner)
    study.optimize(objective, n_trials=n_trials, timeout=timeout_seconds, show_progress_bar=False)

    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    pruned = [t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]
    best_params = dict(study.best_params) if completed else {}
    best_cv_score = float(study.best_value) if completed else 0.0

    # Refit winning hyperparameter configuration on complete training set
    refit = adapter.fit(X_train, y_train, problem_type=problem_type, params=best_params)
    return {
        "model": refit["model"],
        "model_family": model_family,
        "best_params": best_params,
        "best_cv_score": round(best_cv_score, 5),
        "n_trials_completed": len(completed),
        "n_trials_pruned": len(pruned),
        "trials_history": [
            {
                "number": t.number,
                "state": t.state.name,
                "value": round(float(t.value), 5) if t.value is not None else None,
                "params": t.params,
            }
            for t in study.trials
        ],
    }
