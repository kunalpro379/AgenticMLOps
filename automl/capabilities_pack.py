"""
AutoML Capability Pack: Concrete callable entrypoints and signed CapabilityManifests
registered into Capability OS so the Autonomous AutoML Agent discovers & invokes them dynamically.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sqlalchemy.orm import Session

from automl.deployment.serving import AutoMLModelBundle, compute_reference_stats
from automl.evaluation.evaluator import compute_metrics, cross_validate_adapter, diagnose_model_weaknesses
from automl.explainability.explainer import explain_model
from automl.ingestion.loader import dataset_fingerprint, duckdb_dataset_summary, load_dataframe
from automl.models.adapters import build_default_model_registry
from automl.monitoring.drift import evaluate_drift
from automl.preprocessing.pipeline import AutoMLFeaturePipeline
from automl.profiling.profiler import assess_information_sufficiency, profile_dataset
from automl.tracking.mlflow_dvc import DVCReproducibilityManager, MLflowTracker
from automl.tuning.optuna_tuner import tune_with_optuna
from automl.validation.validator import validate_dataset_with_pandera
from core.config.settings import get_settings
from core.domain.models import (
    ActorContext,
    CapabilityManifest,
    CapabilitySourceType,
    DependencySpec,
    ExecutionContext,
    ProblemType,
    ResourceLimits,
    RuntimeSpec,
    RuntimeType,
)
from modules.capabilities.service import CapabilityRegistryService


# ---------------------------------------------------------------------------
# Executable AutoML Capability Functions
# ---------------------------------------------------------------------------


def cap_ingest_dataset(dataset_path: str) -> dict[str, Any]:
    """Ingest CSV/Parquet/JSON dataset via Polars/DuckDB and return fingerprint & metadata."""
    summary = duckdb_dataset_summary(dataset_path)
    fp = dataset_fingerprint(dataset_path)
    return {
        "dataset_path": str(Path(dataset_path).resolve()),
        "dataset_name": Path(dataset_path).name,
        "sha256": fp,
        **summary,
    }


def cap_profile_and_sufficiency(
    dataset_path: str,
    target_column: str | None = None,
    problem_type: str | None = None,
) -> dict[str, Any]:
    """Profile dataset schema, classify ML problem type, detect leakage & check signal sufficiency."""
    df = load_dataframe(dataset_path)
    profile = profile_dataset(df, target_column=target_column, requested_problem_type=problem_type)
    sufficiency = assess_information_sufficiency(df, profile)
    return {"profile": profile, "sufficiency": sufficiency}


def cap_validate_pandera(
    dataset_path: str,
    target_column: str | None = None,
) -> dict[str, Any]:
    """Validate dataset schema, nulls, infinities, and IQR outliers with Pandera."""
    df = load_dataframe(dataset_path)
    return validate_dataset_with_pandera(df, target_column=target_column)


def _prepare_train_test(
    df: pd.DataFrame,
    profile: dict[str, Any],
    enable_feature_engineering: bool = False,
) -> dict[str, Any]:
    target = profile.get("target_column")
    problem_type = ProblemType(profile["problem_type"])
    drop_cols = list(
        set(profile.get("id_columns", []))
        | set(profile.get("constant_columns", []))
        | set(profile.get("leakage_columns", []))
    )

    clean_df = df.dropna(subset=[target]).copy() if target and target in df.columns else df.copy()
    if problem_type == ProblemType.TIME_SERIES_FORECASTING and profile.get("datetime_columns"):
        dt_col = profile["datetime_columns"][0]
        clean_df[dt_col] = pd.to_datetime(clean_df[dt_col], errors="coerce")
        clean_df = clean_df.sort_values(dt_col).reset_index(drop=True)
        # Add lag features cleanly before splitting chronologically
        if target:
            clean_df[f"{target}__lag1"] = clean_df[target].shift(1).bfill()
            clean_df[f"{target}__lag7"] = clean_df[target].shift(7).bfill()
            clean_df[f"{target}__roll7_mean"] = clean_df[target].rolling(7, min_periods=1).mean().shift(1).bfill()

    classes: list[Any] = []
    if target and target in clean_df.columns:
        X_raw = clean_df.drop(columns=[target])
        y_series = clean_df[target]
        if problem_type in (
            ProblemType.BINARY_CLASSIFICATION,
            ProblemType.MULTICLASS_CLASSIFICATION,
        ):
            cat = pd.Categorical(y_series)
            y_all = cat.codes.astype(int)
            classes = [c.item() if hasattr(c, "item") else c for c in cat.categories.tolist()]
        else:
            y_all = pd.to_numeric(y_series, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    else:
        X_raw = clean_df
        y_all = None

    if problem_type == ProblemType.TIME_SERIES_FORECASTING:
        split_idx = max(1, int(len(X_raw) * 0.8))
        X_tr_raw, X_te_raw = X_raw.iloc[:split_idx], X_raw.iloc[split_idx:]
        y_tr, y_te = (y_all[:split_idx], y_all[split_idx:]) if y_all is not None else (None, None)
        y_tr_orig = clean_df[target].iloc[:split_idx] if (target and target in clean_df.columns) else None
    elif y_all is not None:
        strat = y_all if problem_type in (
            ProblemType.BINARY_CLASSIFICATION,
            ProblemType.MULTICLASS_CLASSIFICATION,
        ) else None
        X_tr_raw, X_te_raw, y_tr, y_te = train_test_split(
            X_raw, y_all, test_size=0.2, random_state=42, stratify=strat
        )
        y_tr_orig = clean_df.loc[X_tr_raw.index, target] if (target and target in clean_df.columns) else None
    else:
        X_tr_raw, X_te_raw = X_raw, X_raw
        y_tr, y_te = None, None
        y_tr_orig = None

    pipeline = AutoMLFeaturePipeline(
        drop_columns=drop_cols,
        datetime_columns=profile.get("datetime_columns", []),
        enable_feature_engineering=enable_feature_engineering,
    )
    X_tr = pipeline.fit_transform(X_tr_raw, y=y_tr, problem_type=problem_type)
    X_te = pipeline.transform(X_te_raw)

    return {
        "X_tr": X_tr,
        "X_te": X_te,
        "y_tr": y_tr,
        "y_te": y_te,
        "X_tr_raw": X_tr_raw,
        "X_te_raw": X_te_raw,
        "y_tr_orig": y_tr_orig,
        "pipeline": pipeline,
        "classes": classes,
        "problem_type": problem_type,
        "target_column": target,
    }


def _save_reference_snapshot(split: dict[str, Any], ref_path: Path) -> None:
    ref_df = split["X_tr_raw"].copy()
    target = split.get("target_column")
    y_orig = split.get("y_tr_orig")
    if target and y_orig is not None:
        ref_df[target] = y_orig.values
    ref_df.to_csv(ref_path, index=False)


def cap_train_model_family(
    dataset_path: str,
    model_family: str,
    target_column: str | None = None,
    problem_type: str | None = None,
    enable_feature_engineering: bool = False,
    time_budget: int = 8,
    params: dict[str, Any] | None = None,
    context: ExecutionContext | None = None,
) -> dict[str, Any]:
    """Train & cross-validate a single ModelAdapter family, persist bundle, and log to MLflow."""
    df = load_dataframe(dataset_path)
    profile = profile_dataset(df, target_column=target_column, requested_problem_type=problem_type)
    split = _prepare_train_test(df, profile, enable_feature_engineering=enable_feature_engineering)

    reg = build_default_model_registry()
    adapter = reg.get(model_family)
    cv_res = cross_validate_adapter(
        adapter=adapter,
        X_train=split["X_tr"],
        y_train=split["y_tr"],
        problem_type=split["problem_type"],
        cv_folds=3,
        params=params,
        time_budget=time_budget,
    )

    diagnosis = diagnose_model_weaknesses(
        problem_type=split["problem_type"],
        cv_score=cv_res["cv_primary_score"],
        train_score=cv_res["train_primary_score"],
        cv_std=cv_res["cv_std"],
    )

    settings = get_settings()
    out_dir = Path(context.artifact_dir) if (context and context.artifact_dir) else (settings.data_dir / "models")
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = out_dir / f"{model_family}_{'fe' if enable_feature_engineering else 'base'}.joblib"
    ref_path = out_dir / "reference_train.csv"
    _save_reference_snapshot(split, ref_path)

    feature_schema = {
        "raw_columns": split["pipeline"].raw_input_columns,
        "numeric_columns": split["pipeline"].numeric_columns,
        "categorical_columns": split["pipeline"].categorical_columns,
        "engineered_features": split["pipeline"].engineered_feature_names,
    }
    bundle = AutoMLModelBundle(
        model_family=model_family,
        problem_type=split["problem_type"].value,
        target_column=split["target_column"],
        feature_pipeline=split["pipeline"],
        estimator=cv_res["model"],
        classes=split["classes"],
        metrics=cv_res["cv_metrics"],
        feature_schema=feature_schema,
        reference_stats=compute_reference_stats(split["X_tr_raw"], split["target_column"]),
    )
    saved_path = bundle.save(bundle_path)

    tracker = MLflowTracker()
    mlf = tracker.log_experiment_run(
        experiment_name=f"automl_{Path(dataset_path).stem}",
        run_name=f"{model_family}_{'fe' if enable_feature_engineering else 'base'}",
        params={"model_family": model_family, "feature_engineering": enable_feature_engineering, **(cv_res["best_params"] or {})},
        metrics={
            "cv_primary_score": cv_res["cv_primary_score"],
            "train_primary_score": cv_res["train_primary_score"],
            "cv_std": cv_res["cv_std"],
        },
        tags={"library": cv_res["metadata"].get("library", model_family)},
    )

    return {
        "model_family": model_family,
        "feature_engineering": enable_feature_engineering,
        "cv_primary_score": cv_res["cv_primary_score"],
        "cv_std": cv_res["cv_std"],
        "train_primary_score": cv_res["train_primary_score"],
        "cv_metrics": cv_res["cv_metrics"],
        "best_params": cv_res["best_params"],
        "diagnosis": diagnosis,
        "model_artifact_path": saved_path,
        "reference_data_path": str(ref_path.resolve()),
        "mlflow_experiment_id": mlf["experiment_id"],
        "mlflow_run_id": mlf["run_id"],
        "engineered_features_count": len(split["pipeline"].engineered_feature_names),
    }


def cap_tune_optuna(
    dataset_path: str,
    model_family: str = "lightgbm",
    target_column: str | None = None,
    problem_type: str | None = None,
    enable_feature_engineering: bool = True,
    n_trials: int = 8,
    timeout_seconds: int = 20,
    context: ExecutionContext | None = None,
) -> dict[str, Any]:
    """Run pruned Optuna hyperparameter optimization for a promising model family."""
    df = load_dataframe(dataset_path)
    profile = profile_dataset(df, target_column=target_column, requested_problem_type=problem_type)
    split = _prepare_train_test(df, profile, enable_feature_engineering=enable_feature_engineering)

    tuned = tune_with_optuna(
        X_train=split["X_tr"],
        y_train=split["y_tr"],
        problem_type=split["problem_type"],
        model_family=model_family,
        n_trials=n_trials,
        timeout_seconds=timeout_seconds,
    )

    settings = get_settings()
    out_dir = Path(context.artifact_dir) if (context and context.artifact_dir) else (settings.data_dir / "models")
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = out_dir / f"{model_family}_optuna.joblib"
    ref_path = out_dir / "reference_train.csv"
    _save_reference_snapshot(split, ref_path)

    feature_schema = {
        "raw_columns": split["pipeline"].raw_input_columns,
        "numeric_columns": split["pipeline"].numeric_columns,
        "categorical_columns": split["pipeline"].categorical_columns,
        "engineered_features": split["pipeline"].engineered_feature_names,
    }
    bundle = AutoMLModelBundle(
        model_family=model_family,
        problem_type=split["problem_type"].value,
        target_column=split["target_column"],
        feature_pipeline=split["pipeline"],
        estimator=tuned["model"],
        classes=split["classes"],
        metrics={"cv_primary_score": tuned["best_cv_score"]},
        feature_schema=feature_schema,
        reference_stats=compute_reference_stats(split["X_tr_raw"], split["target_column"]),
    )
    saved_path = bundle.save(bundle_path)

    tracker = MLflowTracker()
    mlf = tracker.log_experiment_run(
        experiment_name=f"automl_{Path(dataset_path).stem}",
        run_name=f"{model_family}_optuna_tuned",
        params={"model_family": model_family, "optimizer": "optuna_tpe", **tuned["best_params"]},
        metrics={
            "cv_primary_score": tuned["best_cv_score"],
            "n_trials_completed": tuned["n_trials_completed"],
            "n_trials_pruned": tuned["n_trials_pruned"],
        },
        tags={"optimizer": "optuna"},
    )

    return {
        "model_family": model_family,
        "optimizer": "optuna",
        "feature_engineering": enable_feature_engineering,
        "cv_primary_score": tuned["best_cv_score"],
        "best_params": tuned["best_params"],
        "n_trials_completed": tuned["n_trials_completed"],
        "n_trials_pruned": tuned["n_trials_pruned"],
        "model_artifact_path": saved_path,
        "reference_data_path": str(ref_path.resolve()),
        "mlflow_experiment_id": mlf["experiment_id"],
        "mlflow_run_id": mlf["run_id"],
    }


def cap_evaluate_and_explain(
    dataset_path: str,
    model_artifact_path: str,
    target_column: str | None = None,
    problem_type: str | None = None,
    run_id: str = "manual",
) -> dict[str, Any]:
    """Evaluate winning bundle once on untouched holdout split, compute SHAP explanations & DVC snapshot."""
    bundle = AutoMLModelBundle.load(model_artifact_path)
    df = load_dataframe(dataset_path)
    profile = profile_dataset(
        df,
        target_column=target_column or bundle.target_column,
        requested_problem_type=problem_type or bundle.problem_type,
    )
    split = _prepare_train_test(
        df,
        profile,
        enable_feature_engineering=bundle.feature_pipeline.enable_feature_engineering,
    )
    X_te = bundle.feature_pipeline.transform(split["X_te_raw"])
    y_te = split["y_te"]

    reg = build_default_model_registry()
    adapter = reg.get(bundle.model_family)

    if split["problem_type"] in (ProblemType.CLUSTERING, ProblemType.ANOMALY_DETECTION):
        holdout_metrics = bundle.metrics
    else:
        preds = adapter.predict(bundle.estimator, X_te)
        proba = adapter.predict_proba(bundle.estimator, X_te)
        holdout_metrics = compute_metrics(split["problem_type"], y_te, preds, proba)

    explanation = explain_model(
        adapter=adapter,
        model=bundle.estimator,
        X_sample=X_te,
        y_sample=y_te,
        feature_names=bundle.feature_pipeline.selected_features,
        problem_type=split["problem_type"],
    )

    bundle.metrics = {**bundle.metrics, "holdout": holdout_metrics}
    bundle.save(model_artifact_path)

    dvc_mgr = DVCReproducibilityManager()
    dvc_info = dvc_mgr.create_snapshot(
        run_id=run_id,
        dataset_path=dataset_path,
        model_artifact_path=model_artifact_path,
        params={
            "model_family": bundle.model_family,
            "problem_type": bundle.problem_type,
            "target_column": bundle.target_column,
            "feature_engineering": bundle.feature_pipeline.enable_feature_engineering,
            "selected_features": bundle.feature_pipeline.selected_features,
        },
        metrics=holdout_metrics,
    )

    tracker = MLflowTracker()
    mlf = tracker.log_experiment_run(
        experiment_name=f"automl_{Path(dataset_path).stem}",
        run_name=f"winner_{bundle.model_family}_holdout",
        params={"model_family": bundle.model_family, "dvc_dataset_md5": dvc_info["dataset_md5"]},
        metrics={k: v for k, v in holdout_metrics.items() if isinstance(v, (int, float))},
        tags={"stage": "holdout_verified", "run_id": run_id},
        artifact_paths=[dvc_info["dvc_yaml_path"], dvc_info["metrics_path"]],
    )

    return {
        "holdout_metrics": holdout_metrics,
        "explainability": explanation,
        "dvc": dvc_info,
        "mlflow": mlf,
    }


def cap_monitor_drift(
    reference_dataset_path: str,
    current_dataset_path: str,
    model_artifact_path: str | None = None,
) -> dict[str, Any]:
    """Run Evidently + statistical drift analysis comparing reference and current datasets."""
    ref_df = load_dataframe(reference_dataset_path)
    cur_df = load_dataframe(current_dataset_path)
    bundle = AutoMLModelBundle.load(model_artifact_path) if model_artifact_path else None
    return evaluate_drift(ref_df, cur_df, bundle=bundle)


# ---------------------------------------------------------------------------
# Signed AutoML Capability Manifests Registered into Capability OS
# ---------------------------------------------------------------------------


def build_automl_manifests() -> list[CapabilityManifest]:
    return [
        CapabilityManifest(
            name="automl_ingest_dataset",
            version="1.0.0",
            source=CapabilitySourceType.PYTHON,
            category="data_engineering.ingestion",
            description="Ingest CSV, Parquet, JSON, or Excel datasets using Polars and DuckDB with SHA-256 fingerprinting.",
            tags=["data", "ingestion", "polars", "duckdb", "csv", "parquet"],
            runtime=RuntimeSpec(type=RuntimeType.PYTHON, image="capability-os/ml-runtime:1.0", isolated=False),
            entrypoint="automl.capabilities_pack:cap_ingest_dataset",
            dependencies=[DependencySpec(package="polars"), DependencySpec(package="duckdb")],
            permissions=["dataset.read"],
            input_schema={
                "type": "object",
                "required": ["dataset_path"],
                "properties": {"dataset_path": {"type": "string"}},
            },
            output_schema={"type": "object"},
            limits=ResourceLimits(timeout_seconds=120, memory_mb=2048),
        ),
        CapabilityManifest(
            name="automl_profile_and_sufficiency",
            version="1.0.0",
            source=CapabilitySourceType.PYTHON,
            category="machine_learning.profiling",
            description="Profile dataset schema, detect quality issues and target leakage, identify ML problem type, and run the Information Sufficiency Gate.",
            tags=["profiling", "eda", "schema", "problem_detection", "sufficiency", "leakage"],
            runtime=RuntimeSpec(type=RuntimeType.PYTHON, image="capability-os/ml-runtime:1.0", isolated=False),
            entrypoint="automl.capabilities_pack:cap_profile_and_sufficiency",
            dependencies=[DependencySpec(package="pandas"), DependencySpec(package="scikit-learn")],
            permissions=["dataset.read"],
            input_schema={
                "type": "object",
                "required": ["dataset_path"],
                "properties": {
                    "dataset_path": {"type": "string"},
                    "target_column": {"type": ["string", "null"]},
                    "problem_type": {"type": ["string", "null"]},
                },
            },
            output_schema={"type": "object"},
            limits=ResourceLimits(timeout_seconds=180, memory_mb=2048),
        ),
        CapabilityManifest(
            name="automl_validate_pandera",
            version="1.0.0",
            source=CapabilitySourceType.PYTHON,
            category="data_engineering.validation",
            description="Validate tabular dataset integrity, nulls, infinities, and IQR outliers using Pandera dynamic DataFrameSchema.",
            tags=["validation", "pandera", "data_quality", "outliers"],
            runtime=RuntimeSpec(type=RuntimeType.PYTHON, image="capability-os/ml-runtime:1.0", isolated=False),
            entrypoint="automl.capabilities_pack:cap_validate_pandera",
            dependencies=[DependencySpec(package="pandera"), DependencySpec(package="pandas")],
            permissions=["dataset.read"],
            input_schema={
                "type": "object",
                "required": ["dataset_path"],
                "properties": {
                    "dataset_path": {"type": "string"},
                    "target_column": {"type": ["string", "null"]},
                },
            },
            output_schema={"type": "object"},
            limits=ResourceLimits(timeout_seconds=120, memory_mb=2048),
        ),
        CapabilityManifest(
            name="automl_train_model_family",
            version="1.0.0",
            source=CapabilitySourceType.PYTHON,
            category="machine_learning.training",
            description="Train and cross-validate Scikit-learn, XGBoost, LightGBM, CatBoost, or FLAML AutoML via the unified ModelAdapter interface and track in MLflow.",
            tags=[
                "automl",
                "training",
                "flaml",
                "xgboost",
                "lightgbm",
                "catboost",
                "scikit-learn",
                "classification",
                "regression",
                "forecasting",
                "mlflow",
            ],
            runtime=RuntimeSpec(type=RuntimeType.PYTHON, image="capability-os/ml-runtime:1.0", isolated=False),
            entrypoint="automl.capabilities_pack:cap_train_model_family",
            dependencies=[
                DependencySpec(package="scikit-learn"),
                DependencySpec(package="xgboost"),
                DependencySpec(package="lightgbm"),
                DependencySpec(package="catboost"),
                DependencySpec(package="flaml"),
                DependencySpec(package="mlflow"),
            ],
            permissions=["dataset.read", "model.write"],
            input_schema={
                "type": "object",
                "required": ["dataset_path", "model_family"],
                "properties": {
                    "dataset_path": {"type": "string"},
                    "model_family": {"type": "string"},
                    "target_column": {"type": ["string", "null"]},
                    "problem_type": {"type": ["string", "null"]},
                    "enable_feature_engineering": {"type": "boolean"},
                    "time_budget": {"type": "integer"},
                    "params": {"type": ["object", "null"]},
                },
            },
            output_schema={"type": "object"},
            limits=ResourceLimits(timeout_seconds=600, memory_mb=4096),
        ),
        CapabilityManifest(
            name="automl_tune_optuna",
            version="1.0.0",
            source=CapabilitySourceType.PYTHON,
            category="machine_learning.hyperparameter_tuning",
            description="Optimize hyperparameters with Optuna TPE sampler and fold-level MedianPruner for top candidate models.",
            tags=["optuna", "hpo", "hyperparameter_tuning", "pruning", "automl"],
            runtime=RuntimeSpec(type=RuntimeType.PYTHON, image="capability-os/ml-runtime:1.0", isolated=False),
            entrypoint="automl.capabilities_pack:cap_tune_optuna",
            dependencies=[DependencySpec(package="optuna"), DependencySpec(package="mlflow")],
            permissions=["dataset.read", "model.write"],
            input_schema={
                "type": "object",
                "required": ["dataset_path"],
                "properties": {
                    "dataset_path": {"type": "string"},
                    "model_family": {"type": "string"},
                    "target_column": {"type": ["string", "null"]},
                    "problem_type": {"type": ["string", "null"]},
                    "enable_feature_engineering": {"type": "boolean"},
                    "n_trials": {"type": "integer"},
                    "timeout_seconds": {"type": "integer"},
                },
            },
            output_schema={"type": "object"},
            limits=ResourceLimits(timeout_seconds=600, memory_mb=4096),
        ),
        CapabilityManifest(
            name="automl_evaluate_and_explain",
            version="1.0.0",
            source=CapabilitySourceType.PYTHON,
            category="machine_learning.evaluation",
            description="Verify winning model on untouched holdout test split, compute SHAP explanations, and create DVC + MLflow reproducibility snapshot.",
            tags=["evaluation", "holdout", "shap", "explainability", "dvc", "mlflow", "reproducibility"],
            runtime=RuntimeSpec(type=RuntimeType.PYTHON, image="capability-os/mlops-runtime:1.0", isolated=False),
            entrypoint="automl.capabilities_pack:cap_evaluate_and_explain",
            dependencies=[DependencySpec(package="shap"), DependencySpec(package="mlflow"), DependencySpec(package="dvc")],
            permissions=["dataset.read", "model.read", "artifact.create"],
            input_schema={
                "type": "object",
                "required": ["dataset_path", "model_artifact_path"],
                "properties": {
                    "dataset_path": {"type": "string"},
                    "model_artifact_path": {"type": "string"},
                    "target_column": {"type": ["string", "null"]},
                    "problem_type": {"type": ["string", "null"]},
                    "run_id": {"type": "string"},
                },
            },
            output_schema={"type": "object"},
            limits=ResourceLimits(timeout_seconds=300, memory_mb=4096),
        ),
        CapabilityManifest(
            name="automl_monitor_drift",
            version="1.0.0",
            source=CapabilitySourceType.PYTHON,
            category="machine_learning.monitoring",
            description="Detect data drift, prediction drift, and quality degradation using Evidently AI and KS/PSI tests.",
            tags=["evidently", "monitoring", "data_drift", "prediction_drift", "retraining"],
            runtime=RuntimeSpec(type=RuntimeType.PYTHON, image="capability-os/mlops-runtime:1.0", isolated=False),
            entrypoint="automl.capabilities_pack:cap_monitor_drift",
            dependencies=[DependencySpec(package="evidently"), DependencySpec(package="scipy")],
            permissions=["dataset.read", "model.read"],
            input_schema={
                "type": "object",
                "required": ["reference_dataset_path", "current_dataset_path"],
                "properties": {
                    "reference_dataset_path": {"type": "string"},
                    "current_dataset_path": {"type": "string"},
                    "model_artifact_path": {"type": ["string", "null"]},
                },
            },
            output_schema={"type": "object"},
            limits=ResourceLimits(timeout_seconds=180, memory_mb=2048),
        ),
        CapabilityManifest(
            name="automl_deploy_production_gate",
            version="1.0.0",
            source=CapabilitySourceType.INTERNAL,
            category="machine_learning.deployment",
            description="Governed production model deployment capability protected by human-in-the-loop approval policy.",
            tags=["deployment", "serving", "production", "approval"],
            runtime=RuntimeSpec(type=RuntimeType.PYTHON, image="capability-os/mlops-runtime:1.0", isolated=False),
            entrypoint="automl.capabilities_pack:cap_deploy_production_gate",
            dependencies=[],
            permissions=["model.deploy"],
            requires_approval=True,
            input_schema={
                "type": "object",
                "required": ["automl_run_id"],
                "properties": {
                    "automl_run_id": {"type": "string"},
                    "model_name": {"type": ["string", "null"]},
                },
            },
            output_schema={"type": "object"},
            limits=ResourceLimits(timeout_seconds=60, memory_mb=1024),
        ),
        CapabilityManifest(
            name="mlops_compile_colab_notebook",
            version="1.0.0",
            source=CapabilitySourceType.PYTHON,
            category="mlops.colab",
            description="Compile an autonomous 12-stage MLOps pipeline into an executable Google Colab GPU notebook (.ipynb) synced with Google Drive.",
            tags=["colab", "google", "notebook", "ipynb", "gpu", "mlops", "drive"],
            runtime=RuntimeSpec(type=RuntimeType.PYTHON, image="capability-os/mlops-runtime:1.0", isolated=False),
            entrypoint="automl.capabilities_pack:cap_compile_colab_notebook",
            dependencies=[],
            permissions=["artifact.create"],
            input_schema={
                "type": "object",
                "required": ["pipeline_run_id", "dataset_name", "problem_type"],
                "properties": {
                    "pipeline_run_id": {"type": "string"},
                    "dataset_name": {"type": "string"},
                    "target_column": {"type": ["string", "null"]},
                    "problem_type": {"type": "string"},
                },
            },
            output_schema={"type": "object"},
            limits=ResourceLimits(timeout_seconds=60, memory_mb=1024),
        ),
        CapabilityManifest(
            name="mlops_colab_remote_train",
            version="1.0.0",
            source=CapabilitySourceType.PYTHON,
            category="mlops.colab_compute",
            description="Dispatch autonomous AutoML, FLAML, Optuna HPO, and Stacking Ensemble training onto the user's paired Google Colab GPU/CPU instance.",
            tags=["colab", "gpu", "remote_compute", "mlops", "stacking", "ensemble", "flaml", "optuna"],
            runtime=RuntimeSpec(type=RuntimeType.COLAB, image="google-colab-runtime", isolated=True),
            entrypoint="automl.mlops.ensemble:train_and_evaluate_full_suite",
            dependencies=[
                DependencySpec(package="flaml"),
                DependencySpec(package="optuna"),
                DependencySpec(package="xgboost"),
                DependencySpec(package="lightgbm"),
                DependencySpec(package="catboost"),
            ],
            permissions=["dataset.read", "model.write"],
            input_schema={
                "type": "object",
                "required": ["dataset_path"],
                "properties": {
                    "dataset_path": {"type": "string"},
                    "target_column": {"type": ["string", "null"]},
                    "problem_type": {"type": ["string", "null"]},
                    "colab_session_id": {"type": ["string", "null"]},
                },
            },
            output_schema={"type": "object"},
            limits=ResourceLimits(timeout_seconds=600, memory_mb=8192),
        ),
    ]


def cap_compile_colab_notebook(
    pipeline_run_id: str,
    dataset_name: str,
    problem_type: str,
    target_column: str | None = None,
) -> dict[str, Any]:
    """Compile an executable Google Colab MLOps notebook artifact."""
    from integrations.colab.notebook_builder import build_autonomous_mlops_pipeline_notebook

    settings = get_settings()
    nb_path, _nb = build_autonomous_mlops_pipeline_notebook(
        pipeline_run_id=pipeline_run_id,
        dataset_name=dataset_name,
        target_column=target_column,
        problem_type=problem_type,
        control_plane_url=settings.public_control_plane_url,
    )
    return {"notebook_path": nb_path, "pipeline_run_id": pipeline_run_id}


def cap_deploy_production_gate(automl_run_id: str, model_name: str | None = None) -> dict[str, Any]:
    """Executed after human approval gate passes to confirm deployment readiness."""
    return {
        "approved_for_production": True,
        "automl_run_id": automl_run_id,
        "model_name": model_name,
    }


def register_builtin_automl_capabilities(
    db: Session,
    actor: ActorContext,
    registry: CapabilityRegistryService | None = None,
) -> list[dict[str, Any]]:
    """Bootstrap all AutoML capability manifests into a tenant's Capability OS registry."""
    reg = registry or CapabilityRegistryService()
    registered: list[dict[str, Any]] = []
    for manifest in build_automl_manifests():
        registered.append(reg.register(db, actor, manifest, upsert_if_exists=True))
    return registered
