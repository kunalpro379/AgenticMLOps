"""Stacking Meta-Ensemble ModelAdapter & Full Multi-Family/FLAML/Optuna/Ensemble Training Suite."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
from catboost import CatBoostClassifier, CatBoostRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
    StackingClassifier,
    StackingRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from xgboost import XGBClassifier, XGBRegressor

from automl.capabilities_pack import _prepare_train_test, _save_reference_snapshot
from automl.deployment.serving import AutoMLModelBundle, compute_reference_stats
from automl.evaluation.evaluator import compute_metrics, cross_validate_adapter
from automl.explainability.explainer import explain_model
from automl.ingestion.loader import load_dataframe
from automl.models.adapters import build_default_model_registry
from automl.profiling.profiler import profile_dataset
from automl.tracking.mlflow_dvc import DVCReproducibilityManager, MLflowTracker
from automl.tuning.optuna_tuner import tune_with_optuna
from core.config.settings import get_settings
from core.domain.models import ProblemType
from core.interfaces.contracts import ModelAdapter


class StackingEnsembleAdapter(ModelAdapter):
    """Meta-learning Stacking Ensemble blending LightGBM, XGBoost, CatBoost, and RandomForest."""

    @property
    def family_name(self) -> str:
        return "stacking_ensemble"

    def supports(self, problem_type: ProblemType) -> bool:
        return problem_type in (
            ProblemType.BINARY_CLASSIFICATION,
            ProblemType.MULTICLASS_CLASSIFICATION,
            ProblemType.REGRESSION,
            ProblemType.TIME_SERIES_FORECASTING,
        )

    def fit(
        self,
        X_train: Any,
        y_train: Any,
        problem_type: ProblemType,
        params: dict[str, Any] | None = None,
        time_budget: int | None = None,
    ) -> dict[str, Any]:
        is_clf = problem_type in (
            ProblemType.BINARY_CLASSIFICATION,
            ProblemType.MULTICLASS_CLASSIFICATION,
        )
        if is_clf:
            estimators = [
                ("lgbm", LGBMClassifier(n_estimators=100, learning_rate=0.07, verbose=-1, random_state=42, n_jobs=1)),
                ("xgb", XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.07, eval_metric="logloss", verbosity=0, random_state=42, n_jobs=1)),
                ("rf", RandomForestClassifier(n_estimators=100, max_depth=8, class_weight="balanced", random_state=42, n_jobs=1)),
                ("cb", CatBoostClassifier(iterations=120, depth=4, learning_rate=0.08, verbose=0, allow_writing_files=False, random_seed=42)),
            ]
            est = StackingClassifier(
                estimators=estimators,
                final_estimator=LogisticRegression(max_iter=500, random_state=42),
                cv=3,
                n_jobs=1,
            )
        else:
            estimators = [
                ("lgbm", LGBMRegressor(n_estimators=100, learning_rate=0.07, verbose=-1, random_state=42, n_jobs=1)),
                ("xgb", XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.07, verbosity=0, random_state=42, n_jobs=1)),
                ("rf", RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42, n_jobs=1)),
                ("ridge", Ridge(alpha=1.0, random_state=42)),
            ]
            est = StackingRegressor(
                estimators=estimators,
                final_estimator=Ridge(alpha=1.0, random_state=42),
                cv=3,
                n_jobs=1,
            )
        est.fit(X_train, y_train)
        return {
            "model": est,
            "best_params": {"base_learners": [n for n, _ in estimators], "meta_learner": "logistic_regression" if is_clf else "ridge"},
            "metadata": {"library": "scikit-learn+boosting_stack"},
        }

    def predict(self, model: Any, X: Any) -> Any:
        return model.predict(X)

    def predict_proba(self, model: Any, X: Any) -> Any | None:
        return model.predict_proba(X) if hasattr(model, "predict_proba") else None

    def feature_importances(self, model: Any, feature_names: list[str]) -> dict[str, float]:
        # Average normalized importances from tree base learners inside the stack
        totals = np.zeros(len(feature_names), dtype=float)
        count = 0
        for est in getattr(model, "estimators_", []):
            imp = None
            if hasattr(est, "feature_importances_"):
                imp = np.abs(np.asarray(est.feature_importances_, dtype=float))
            elif hasattr(est, "get_feature_importance"):
                imp = np.abs(np.asarray(est.get_feature_importance(), dtype=float))
            if imp is not None and len(imp) == len(feature_names) and imp.sum() > 0:
                totals += imp / imp.sum()
                count += 1
        if count == 0:
            return {}
        avg = totals / count
        pairs = sorted(zip(feature_names, avg.tolist()), key=lambda x: x[1], reverse=True)
        return {k: round(float(v), 5) for k, v in pairs}


def train_and_evaluate_full_suite(
    dataset_path: str,
    target_column: str | None = None,
    problem_type: str | None = None,
    time_budget_seconds: int = 12,
    optuna_trials: int = 5,
    enable_flaml: bool = True,
    enable_optuna: bool = True,
    enable_stacking: bool = True,
    run_id: str = "mlops_run",
    progress_cb: Callable[[int, str], None] | None = None,
) -> dict[str, Any]:
    """
    Execute the complete MLOps training, automated feature engineering, FLAML AutoML,
    Optuna pruned HPO, Stacking Meta-Ensemble, untouched holdout evaluation, latency SLA
    benchmark, SHAP explainability, MLflow tracking, and DVC reproducibility snapshot.
    Can run either inside a remote Google Colab Worker instance or in local isolated compute.
    """
    def _emit(pct: int, msg: str) -> None:
        if progress_cb:
            progress_cb(pct, msg)

    df = load_dataframe(dataset_path)
    profile = profile_dataset(df, target_column=target_column, requested_problem_type=problem_type)
    pt = ProblemType(profile["problem_type"])
    target = profile.get("target_column")

    reg = build_default_model_registry()
    if "stacking_ensemble" not in reg.names():
        reg.register(StackingEnsembleAdapter())

    split_base = _prepare_train_test(df, profile, enable_feature_engineering=False)
    split_fe = _prepare_train_test(df, profile, enable_feature_engineering=True)

    if pt in (ProblemType.BINARY_CLASSIFICATION, ProblemType.MULTICLASS_CLASSIFICATION):
        families = ["logistic_regression", "random_forest", "lightgbm", "xgboost", "catboost"]
    elif pt in (ProblemType.REGRESSION, ProblemType.TIME_SERIES_FORECASTING):
        families = ["ridge", "random_forest", "lightgbm", "xgboost", "catboost"]
    elif pt == ProblemType.CLUSTERING:
        families = ["kmeans"]
    else:
        families = ["isolation_forest"]

    candidates: list[dict[str, Any]] = []
    _emit(25, f"Training {len(families)} baseline model families ({', '.join(families)})...")

    for fam in families:
        adapter = reg.get(fam)
        cv = cross_validate_adapter(adapter, split_base["X_tr"], split_base["y_tr"], pt, cv_folds=3)
        candidates.append(
            {
                "stage": "baseline",
                "model_family": fam,
                "feature_engineering": False,
                "cv_primary_score": cv["cv_primary_score"],
                "train_primary_score": cv["train_primary_score"],
                "cv_std": cv["cv_std"],
                "best_params": cv["best_params"],
                "model": cv["model"],
                "split": split_base,
            }
        )

    candidates.sort(key=lambda x: x["cv_primary_score"], reverse=True)
    top_base = candidates[0]

    # Automated Feature Engineering round
    if pt not in (ProblemType.CLUSTERING, ProblemType.ANOMALY_DETECTION):
        _emit(45, f"Running automated feature engineering on '{top_base['model_family']}'...")
        fe_adapter = reg.get(top_base["model_family"])
        fe_cv = cross_validate_adapter(fe_adapter, split_fe["X_tr"], split_fe["y_tr"], pt, cv_folds=3)
        candidates.append(
            {
                "stage": "feature_engineering",
                "model_family": top_base["model_family"],
                "feature_engineering": True,
                "cv_primary_score": fe_cv["cv_primary_score"],
                "train_primary_score": fe_cv["train_primary_score"],
                "cv_std": fe_cv["cv_std"],
                "best_params": fe_cv["best_params"],
                "model": fe_cv["model"],
                "split": split_fe,
            }
        )

        # FLAML AutoML search
        if enable_flaml:
            _emit(60, "Running FLAML cost-frugal AutoML search...")
            fl_adapter = reg.get("flaml_automl")
            fl_cv = cross_validate_adapter(
                fl_adapter,
                split_fe["X_tr"],
                split_fe["y_tr"],
                pt,
                cv_folds=3,
                time_budget=max(5, min(12, int(time_budget_seconds * 0.45))),
            )
            candidates.append(
                {
                    "stage": "flaml_automl",
                    "model_family": "flaml_automl",
                    "feature_engineering": True,
                    "cv_primary_score": fl_cv["cv_primary_score"],
                    "train_primary_score": fl_cv["train_primary_score"],
                    "cv_std": fl_cv["cv_std"],
                    "best_params": fl_cv["best_params"],
                    "model": fl_cv["model"],
                    "split": split_fe,
                }
            )

        # Optuna Pruned HPO
        if enable_optuna:
            tune_fam = top_base["model_family"]
            _emit(72, f"Running Optuna TPE + MedianPruner HPO ({optuna_trials} trials) on '{tune_fam}'...")
            tuned = tune_with_optuna(
                X_train=split_fe["X_tr"],
                y_train=split_fe["y_tr"],
                problem_type=pt,
                model_family=tune_fam,
                n_trials=optuna_trials,
                timeout_seconds=max(8, int(time_budget_seconds * 0.5)),
            )
            candidates.append(
                {
                    "stage": "optuna_hpo",
                    "model_family": tune_fam,
                    "feature_engineering": True,
                    "cv_primary_score": tuned["best_cv_score"],
                    "train_primary_score": tuned["best_cv_score"],
                    "cv_std": 0.0,
                    "best_params": tuned["best_params"],
                    "model": tuned["model"],
                    "split": split_fe,
                }
            )

        # Stacking Meta-Ensemble
        ensemble_summary: dict[str, Any] = {"enabled": enable_stacking}
        if enable_stacking and pt != ProblemType.TIME_SERIES_FORECASTING:
            _emit(82, "Training Stacking Meta-Ensemble (LightGBM + XGBoost + CatBoost + RandomForest)...")
            stack_adapter = reg.get("stacking_ensemble")
            stack_cv = cross_validate_adapter(stack_adapter, split_fe["X_tr"], split_fe["y_tr"], pt, cv_folds=3)
            candidates.append(
                {
                    "stage": "stacking_ensemble",
                    "model_family": "stacking_ensemble",
                    "feature_engineering": True,
                    "cv_primary_score": stack_cv["cv_primary_score"],
                    "train_primary_score": stack_cv["train_primary_score"],
                    "cv_std": stack_cv["cv_std"],
                    "best_params": stack_cv["best_params"],
                    "model": stack_cv["model"],
                    "split": split_fe,
                }
            )
            ensemble_summary.update(
                {
                    "cv_primary_score": stack_cv["cv_primary_score"],
                    "base_learners": stack_cv["best_params"].get("base_learners", []),
                    "meta_learner": stack_cv["best_params"].get("meta_learner"),
                }
            )
    else:
        ensemble_summary = {"enabled": False}

    candidates.sort(key=lambda x: x["cv_primary_score"], reverse=True)
    winner = candidates[0]
    win_split = winner["split"]
    win_adapter = reg.get(winner["model_family"])

    _emit(90, f"Verifying champion candidate '{winner['model_family']}' on untouched holdout test set + SHAP...")
    X_te = win_split["X_te"]
    y_te = win_split["y_te"]

    t0 = time.perf_counter()
    if pt in (ProblemType.CLUSTERING, ProblemType.ANOMALY_DETECTION):
        holdout_metrics = {"primary_metric": profile["primary_metric"], "primary_score": winner["cv_primary_score"]}
    else:
        preds = win_adapter.predict(winner["model"], X_te)
        proba = win_adapter.predict_proba(winner["model"], X_te)
        holdout_metrics = compute_metrics(pt, y_te, preds, proba)
    infer_ms_per_row = round(((time.perf_counter() - t0) * 1000.0) / max(1, len(X_te)), 4)
    holdout_metrics["inference_latency_ms_per_row"] = infer_ms_per_row

    explanation = explain_model(
        adapter=win_adapter,
        model=winner["model"],
        X_sample=X_te,
        y_sample=y_te,
        feature_names=win_split["pipeline"].selected_features,
        problem_type=pt,
    )

    # Persist winning AutoMLModelBundle + labeled reference snapshot
    settings = get_settings()
    out_dir = settings.data_dir / "models" / f"mlops_{run_id[:12]}"
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = out_dir / f"{winner['model_family']}_bundle.joblib"
    ref_path = out_dir / "reference_train.csv"
    _save_reference_snapshot(win_split, ref_path)

    feature_schema = {
        "raw_columns": win_split["pipeline"].raw_input_columns,
        "numeric_columns": win_split["pipeline"].numeric_columns,
        "categorical_columns": win_split["pipeline"].categorical_columns,
        "engineered_features": win_split["pipeline"].engineered_feature_names,
    }
    bundle = AutoMLModelBundle(
        model_family=winner["model_family"],
        problem_type=pt.value,
        target_column=target,
        feature_pipeline=win_split["pipeline"],
        estimator=winner["model"],
        classes=win_split["classes"],
        metrics={"cv_primary_score": winner["cv_primary_score"], "holdout": holdout_metrics},
        feature_schema=feature_schema,
        reference_stats=compute_reference_stats(win_split["X_tr_raw"], target),
    )
    saved_bundle = bundle.save(bundle_path)

    # DVC Reproducibility & MLflow Tracking
    dvc_info = DVCReproducibilityManager().create_snapshot(
        run_id=run_id,
        dataset_path=dataset_path,
        model_artifact_path=saved_bundle,
        params={
            "model_family": winner["model_family"],
            "stage": winner["stage"],
            "feature_engineering": winner["feature_engineering"],
            "best_params": winner["best_params"],
        },
        metrics=holdout_metrics,
    )
    mlf = MLflowTracker().log_experiment_run(
        experiment_name=f"mlops_{Path(dataset_path).stem}",
        run_name=f"mlops_{winner['model_family']}_{run_id[:8]}",
        params={"model_family": winner["model_family"], "stage": winner["stage"], "dvc_md5": dvc_info["dataset_md5"]},
        metrics={
            "cv_primary_score": winner["cv_primary_score"],
            "train_primary_score": winner["train_primary_score"],
            "holdout_primary_score": holdout_metrics["primary_score"],
            "inference_latency_ms_per_row": infer_ms_per_row,
        },
        tags={"pipeline": "autonomous_mlops", "run_id": run_id},
        artifact_paths=[dvc_info["dvc_yaml_path"], dvc_info["metrics_path"]],
    )

    leaderboard_clean = [
        {
            "stage": c["stage"],
            "model_family": c["model_family"],
            "feature_engineering": c["feature_engineering"],
            "cv_primary_score": c["cv_primary_score"],
            "train_primary_score": c["train_primary_score"],
            "cv_std": c["cv_std"],
            "best_params": c["best_params"],
        }
        for c in candidates
    ]

    _emit(98, f"Suite complete! Champion candidate: {winner['model_family']} (Holdout={holdout_metrics['primary_score']})")
    return {
        "profile": profile,
        "leaderboard": leaderboard_clean,
        "ensemble": ensemble_summary,
        "best_model": {
            "model_family": winner["model_family"],
            "stage": winner["stage"],
            "feature_engineering": winner["feature_engineering"],
            "cv_primary_score": winner["cv_primary_score"],
            "train_primary_score": winner["train_primary_score"],
            "best_params": winner["best_params"],
            "holdout_metrics": holdout_metrics,
            "model_artifact_path": saved_bundle,
            "reference_data_path": str(ref_path.resolve()),
            "feature_schema": feature_schema,
        },
        "explainability": explanation,
        "dvc": dvc_info,
        "mlflow": mlf,
    }
