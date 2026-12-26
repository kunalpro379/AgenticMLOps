"""Serializable AutoMLModelBundle, Live Prediction Serving & Batch Scoring Pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from automl.models.adapters import build_default_model_registry
from automl.preprocessing.pipeline import AutoMLFeaturePipeline
from core.config.settings import get_settings
from core.domain.models import ActorContext, ProblemType
from core.exceptions.errors import NotFoundError, ValidationError
from infrastructure.database.models import AutoMLRunORM, DeployedModelORM
from modules.security.service import AuditService


@dataclass
class AutoMLModelBundle:
    """Self-contained production artifact packaging pipeline + estimator + label mapping + schema."""

    model_family: str
    problem_type: str
    target_column: str | None
    feature_pipeline: AutoMLFeaturePipeline
    estimator: Any
    classes: list[Any] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    feature_schema: dict[str, Any] = field(default_factory=dict)
    reference_stats: dict[str, Any] = field(default_factory=dict)

    def save(self, path: str | Path) -> str:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, p)
        return str(p.resolve())

    @classmethod
    def load(cls, path: str | Path) -> AutoMLModelBundle:
        return joblib.load(path)

    def predict_records(self, records: list[dict[str, Any]]) -> dict[str, Any]:
        if not records:
            raise ValidationError("Prediction payload must contain at least one record")
        df_in = pd.DataFrame(records)
        X_trans = self.feature_pipeline.transform(df_in)
        adapter = build_default_model_registry().get(self.model_family)
        raw_preds = adapter.predict(self.estimator, X_trans)
        proba = adapter.predict_proba(self.estimator, X_trans)

        preds_out: list[Any] = []
        for p in np.asarray(raw_preds).ravel().tolist():
            if self.classes and isinstance(p, (int, np.integer)) and 0 <= int(p) < len(self.classes):
                val = self.classes[int(p)]
                preds_out.append(val.item() if hasattr(val, "item") else val)
            else:
                preds_out.append(round(float(p), 6) if isinstance(p, (float, np.floating)) else p)

        probas_out: list[dict[str, float]] | None = None
        if proba is not None:
            probas_out = []
            arr = np.asarray(proba)
            for row in arr:
                labels = [str(c) for c in self.classes] if len(self.classes) == len(row) else [str(i) for i in range(len(row))]
                probas_out.append({lbl: round(float(val), 5) for lbl, val in zip(labels, row)})

        return {
            "count": len(preds_out),
            "predictions": preds_out,
            "probabilities": probas_out,
            "model_family": self.model_family,
            "problem_type": self.problem_type,
        }


def compute_reference_stats(df: pd.DataFrame, target_column: str | None) -> dict[str, Any]:
    stats: dict[str, Any] = {"row_count": len(df), "columns": {}}
    for col in df.columns:
        if col == target_column:
            continue
        s = df[col]
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            clean = s.dropna()
            if len(clean) > 0:
                stats["columns"][col] = {
                    "type": "numeric",
                    "mean": round(float(clean.mean()), 5),
                    "std": round(float(clean.std(ddof=0)), 5),
                    "min": round(float(clean.min()), 5),
                    "max": round(float(clean.max()), 5),
                    "quantiles": [round(float(clean.quantile(q)), 5) for q in (0.1, 0.25, 0.5, 0.75, 0.9)],
                    "null_ratio": round(float(s.isna().mean()), 4),
                }
        else:
            vc = s.fillna("__missing__").astype(str).value_counts(normalize=True).head(20).to_dict()
            stats["columns"][col] = {
                "type": "categorical",
                "distribution": {str(k): round(float(v), 5) for k, v in vc.items()},
                "null_ratio": round(float(s.isna().mean()), 4),
            }
    return stats


class ModelServingService:
    """Manages governed deployment, live online inference, and batch scoring of trained models."""

    def __init__(self) -> None:
        self._audit = AuditService()
        self._bundle_cache: dict[str, AutoMLModelBundle] = {}

    def deploy_from_run(
        self,
        db: Session,
        actor: ActorContext,
        run_id: str,
        model_name: str | None = None,
        version: str = "1.0.0",
    ) -> dict[str, Any]:
        run = (
            db.query(AutoMLRunORM)
            .filter(AutoMLRunORM.id == run_id, AutoMLRunORM.tenant_id == actor.tenant_id)
            .first()
        )
        if run is None:
            raise NotFoundError(f"AutoML run '{run_id}' not found")
        best = run.best_model_json or {}
        artifact_path = best.get("model_artifact_path")
        if not artifact_path or not Path(artifact_path).exists():
            raise ValidationError("AutoML run does not have a trained model artifact ready for deployment")

        bundle = AutoMLModelBundle.load(artifact_path)
        clean_name = model_name or f"{Path(run.dataset_name).stem}_{best.get('model_family', 'model')}"
        deployed = DeployedModelORM(
            tenant_id=actor.tenant_id,
            automl_run_id=run.id,
            name=clean_name,
            version=version,
            problem_type=bundle.problem_type,
            target_column=bundle.target_column,
            model_family=bundle.model_family,
            model_artifact_path=artifact_path,
            reference_data_path=best.get("reference_data_path"),
            feature_schema_json=bundle.feature_schema,
            reference_stats_json=bundle.reference_stats,
            metrics_json=bundle.metrics,
            status="active",
            endpoint_path="",
        )
        db.add(deployed)
        db.flush()
        deployed.endpoint_path = f"/api/v1/models/{deployed.id}/predict"
        run.status = "DEPLOYED"
        db.flush()

        self._bundle_cache[deployed.id] = bundle
        self._audit.record(
            db,
            actor,
            action="model.deployed",
            resource_type="deployed_model",
            resource_id=deployed.id,
            details={
                "automl_run_id": run.id,
                "model_family": deployed.model_family,
                "endpoint": deployed.endpoint_path,
            },
        )
        return self.serialize_deployed(deployed)

    def predict(
        self,
        db: Session,
        tenant_id: str,
        model_id: str,
        records: list[dict[str, Any]],
    ) -> dict[str, Any]:
        row = (
            db.query(DeployedModelORM)
            .filter(DeployedModelORM.id == model_id, DeployedModelORM.tenant_id == tenant_id)
            .first()
        )
        if row is None:
            raise NotFoundError(f"Deployed model '{model_id}' not found")
        if row.status != "active":
            raise ValidationError(f"Model '{model_id}' is not active (status={row.status})")

        bundle = self._bundle_cache.get(model_id)
        if bundle is None:
            bundle = AutoMLModelBundle.load(row.model_artifact_path)
            self._bundle_cache[model_id] = bundle

        result = bundle.predict_records(records)
        row.prediction_count += len(records)
        db.flush()
        result["model_id"] = row.id
        result["model_name"] = row.name
        result["version"] = row.version
        return result

    def list_models(self, db: Session, tenant_id: str) -> list[dict[str, Any]]:
        rows = (
            db.query(DeployedModelORM)
            .filter(DeployedModelORM.tenant_id == tenant_id)
            .order_by(DeployedModelORM.created_at.desc())
            .all()
        )
        return [self.serialize_deployed(r) for r in rows]

    @staticmethod
    def serialize_deployed(row: DeployedModelORM) -> dict[str, Any]:
        return {
            "id": row.id,
            "tenant_id": row.tenant_id,
            "automl_run_id": row.automl_run_id,
            "name": row.name,
            "version": row.version,
            "problem_type": row.problem_type,
            "target_column": row.target_column,
            "model_family": row.model_family,
            "status": row.status,
            "stage": getattr(row, "stage", "champion"),
            "traffic_weight": getattr(row, "traffic_weight", 1.0),
            "rollback_parent_id": getattr(row, "rollback_parent_id", None),
            "endpoint_path": row.endpoint_path,
            "metrics": row.metrics_json,
            "feature_schema": row.feature_schema_json,
            "prediction_count": row.prediction_count,
            "created_at": row.created_at.isoformat() if row.created_at else None,
        }
