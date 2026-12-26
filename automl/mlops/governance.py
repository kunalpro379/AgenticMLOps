"""MLOps Feature Store, Model Quality Gate, Champion-vs-Challenger Evaluator, and Canary Rollout/Rollback Router."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from automl.deployment.serving import AutoMLModelBundle, ModelServingService
from core.config.settings import get_settings
from core.domain.models import ActorContext
from core.exceptions.errors import NotFoundError, ValidationError
from infrastructure.database.models import AutoMLRunORM, DeployedModelORM, FeatureSetORM
from modules.security.service import AuditService


class FeatureStoreService:
    """Versioned Feature Store catalog tracking engineered feature sets and dataset SHA-256 lineage."""

    def register_feature_set(
        self,
        db: Session,
        tenant_id: str,
        name: str,
        dataset_sha256: str,
        feature_schema: dict[str, Any],
    ) -> dict[str, Any]:
        existing_count = (
            db.query(FeatureSetORM)
            .filter(FeatureSetORM.tenant_id == tenant_id, FeatureSetORM.name == name)
            .count()
        )
        version = f"1.{existing_count}.0"
        fs = FeatureSetORM(
            tenant_id=tenant_id,
            name=name,
            version=version,
            dataset_sha256=dataset_sha256,
            raw_columns_json=feature_schema.get("raw_columns", []),
            engineered_features_json=feature_schema.get("engineered_features", []),
            transformations_json={
                "numeric_columns": feature_schema.get("numeric_columns", []),
                "categorical_columns": feature_schema.get("categorical_columns", []),
            },
        )
        db.add(fs)
        db.flush()
        return self.serialize(fs)

    def list_feature_sets(self, db: Session, tenant_id: str) -> list[dict[str, Any]]:
        rows = (
            db.query(FeatureSetORM)
            .filter(FeatureSetORM.tenant_id == tenant_id)
            .order_by(FeatureSetORM.created_at.desc())
            .all()
        )
        return [self.serialize(r) for r in rows]

    @staticmethod
    def serialize(fs: FeatureSetORM) -> dict[str, Any]:
        return {
            "id": fs.id,
            "name": fs.name,
            "version": fs.version,
            "dataset_sha256": fs.dataset_sha256,
            "raw_columns": fs.raw_columns_json,
            "engineered_features": fs.engineered_features_json,
            "transformations": fs.transformations_json,
            "created_at": fs.created_at.isoformat() if fs.created_at else None,
        }


class ModelQualityGate:
    """Automated enterprise quality gate verifying accuracy, overfitting, inference latency SLA, and lineage."""

    def evaluate(
        self,
        best_model: dict[str, Any],
        explainability: dict[str, Any],
        dvc_info: dict[str, Any],
        mlflow_info: dict[str, Any],
        min_score: float | None = None,
        max_overfit_gap: float | None = None,
        max_latency_ms: float = 50.0,
    ) -> dict[str, Any]:
        settings = get_settings()
        min_sc = min_score if min_score is not None else settings.mlops_min_quality_score
        max_gap = max_overfit_gap if max_overfit_gap is not None else settings.mlops_max_overfit_gap

        holdout = best_model.get("holdout_metrics", {})
        primary_score = float(holdout.get("primary_score", 0.0))
        train_score = float(best_model.get("train_primary_score", primary_score))
        cv_score = float(best_model.get("cv_primary_score", primary_score))
        overfit_gap = round(max(0.0, train_score - cv_score), 5)
        latency_ms = float(holdout.get("inference_latency_ms_per_row", 1.0))

        checks = [
            {
                "name": "minimum_holdout_quality",
                "passed": primary_score >= min_sc,
                "observed": primary_score,
                "threshold": f">= {min_sc}",
            },
            {
                "name": "overfitting_guard",
                "passed": overfit_gap <= max_gap,
                "observed": overfit_gap,
                "threshold": f"<= {max_gap}",
            },
            {
                "name": "inference_latency_sla",
                "passed": latency_ms <= max_latency_ms,
                "observed": latency_ms,
                "threshold": f"<= {max_latency_ms} ms/row",
            },
            {
                "name": "explainability_and_lineage",
                "passed": bool(explainability.get("top_features")) and bool(dvc_info.get("dvc_yaml_path")) and bool(mlflow_info.get("run_id")),
                "observed": f"SHAP={len(explainability.get('top_features', []))} drivers, MLflow+DVC present",
                "threshold": "Required",
            },
        ]
        overall = all(c["passed"] for c in checks)
        failed_names = [c["name"] for c in checks if not c["passed"]]
        return {
            "passed": overall,
            "checks": checks,
            "failed_checks": failed_names,
            "summary": "All MLOps quality gates passed" if overall else f"Quality gate failed: {', '.join(failed_names)}",
        }


class ChampionChallengerManager:
    """Compares a newly trained Challenger model against the active Production Champion."""

    def compare(
        self,
        db: Session,
        tenant_id: str,
        dataset_stem: str,
        problem_type: str,
        challenger_score: float,
        min_lift: float | None = None,
    ) -> dict[str, Any]:
        settings = get_settings()
        lift_req = min_lift if min_lift is not None else settings.mlops_challenger_min_lift

        champion = (
            db.query(DeployedModelORM)
            .filter(
                DeployedModelORM.tenant_id == tenant_id,
                DeployedModelORM.status == "active",
                DeployedModelORM.stage == "champion",
                DeployedModelORM.problem_type == problem_type,
                DeployedModelORM.name.like(f"{dataset_stem}%"),
            )
            .order_by(DeployedModelORM.created_at.desc())
            .first()
        )
        if champion is None:
            return {
                "has_existing_champion": False,
                "champion_model_id": None,
                "champion_score": None,
                "challenger_score": round(challenger_score, 5),
                "lift": None,
                "decision": "PROMOTE_FIRST_CHAMPION",
                "reason": "No existing production champion for this dataset; challenger eligible for initial deployment.",
            }

        champ_metrics = champion.metrics_json or {}
        champ_holdout = champ_metrics.get("holdout", champ_metrics)
        champ_score = float(champ_holdout.get("primary_score", champ_metrics.get("cv_primary_score", 0.0)))
        lift = round(challenger_score - champ_score, 5)

        if lift >= lift_req:
            decision = "PROMOTE_CANARY"
            reason = f"Challenger beats champion by +{lift:.4f} (threshold +{lift_req:.4f}); ready for Canary rollout."
        elif lift >= -0.01:
            decision = "SHADOW_EVAL"
            reason = f"Challenger within parity of champion (delta={lift:+.4f}); eligible for Shadow evaluation."
        else:
            decision = "KEEP_CHAMPION"
            reason = f"Incumbent champion outperforms challenger (delta={lift:+.4f}); retaining current champion."

        return {
            "has_existing_champion": True,
            "champion_model_id": champion.id,
            "champion_name": champion.name,
            "champion_score": round(champ_score, 5),
            "challenger_score": round(challenger_score, 5),
            "lift": lift,
            "decision": decision,
            "reason": reason,
        }


class CanaryRolloutRouter:
    """Manages Canary/Shadow deployments, weighted live traffic routing, promotion, and 1-click Rollback."""

    def __init__(self) -> None:
        self._serving = ModelServingService()
        self._audit = AuditService()

    def deploy_with_strategy(
        self,
        db: Session,
        actor: ActorContext,
        automl_run_id: str,
        model_name: str,
        strategy: str = "canary",
        champion_model_id: str | None = None,
        canary_weight: float = 0.20,
    ) -> dict[str, Any]:
        existing_versions = (
            db.query(DeployedModelORM)
            .filter(DeployedModelORM.tenant_id == actor.tenant_id, DeployedModelORM.name == model_name)
            .count()
        )
        version = f"1.{existing_versions}.0"
        deployed_dict = self._serving.deploy_from_run(
            db=db,
            actor=actor,
            run_id=automl_run_id,
            model_name=model_name,
            version=version,
        )
        row = db.query(DeployedModelORM).filter(DeployedModelORM.id == deployed_dict["id"]).first()
        assert row is not None

        if champion_model_id and strategy == "canary":
            champ = db.query(DeployedModelORM).filter(DeployedModelORM.id == champion_model_id).first()
            row.stage = "canary"
            row.traffic_weight = max(0.05, min(0.5, float(canary_weight)))
            row.rollback_parent_id = champion_model_id
            if champ:
                champ.traffic_weight = round(1.0 - row.traffic_weight, 4)
        elif champion_model_id and strategy == "shadow":
            row.stage = "shadow"
            row.traffic_weight = 0.0
            row.rollback_parent_id = champion_model_id
        else:
            row.stage = "champion"
            row.traffic_weight = 1.0
            row.rollback_parent_id = champion_model_id
            if champion_model_id:
                champ = db.query(DeployedModelORM).filter(DeployedModelORM.id == champion_model_id).first()
                if champ:
                    champ.stage = "archived"
                    champ.status = "retired"
                    champ.traffic_weight = 0.0
        db.flush()

        self._audit.record(
            db,
            actor,
            action=f"model.rollout_{row.stage}",
            resource_type="deployed_model",
            resource_id=row.id,
            details={"strategy": strategy, "traffic_weight": row.traffic_weight, "parent": champion_model_id},
        )
        return self.serialize_model(row)

    def promote_to_champion(self, db: Session, actor: ActorContext, model_id: str) -> dict[str, Any]:
        target = (
            db.query(DeployedModelORM)
            .filter(DeployedModelORM.id == model_id, DeployedModelORM.tenant_id == actor.tenant_id)
            .first()
        )
        if target is None:
            raise NotFoundError(f"Model '{model_id}' not found")

        # Archive any current active champions in the same model family/name group
        prev_champs = (
            db.query(DeployedModelORM)
            .filter(
                DeployedModelORM.tenant_id == actor.tenant_id,
                DeployedModelORM.id != target.id,
                DeployedModelORM.stage == "champion",
                DeployedModelORM.problem_type == target.problem_type,
            )
            .all()
        )
        for ch in prev_champs:
            if not target.rollback_parent_id:
                target.rollback_parent_id = ch.id
            ch.stage = "archived"
            ch.status = "retired"
            ch.traffic_weight = 0.0

        target.stage = "champion"
        target.status = "active"
        target.traffic_weight = 1.0
        db.flush()

        self._audit.record(
            db,
            actor,
            action="model.promoted_to_champion",
            resource_type="deployed_model",
            resource_id=target.id,
            details={"rollback_parent_id": target.rollback_parent_id},
        )
        return self.serialize_model(target)

    def rollback(self, db: Session, actor: ActorContext, model_id: str) -> dict[str, Any]:
        current = (
            db.query(DeployedModelORM)
            .filter(DeployedModelORM.id == model_id, DeployedModelORM.tenant_id == actor.tenant_id)
            .first()
        )
        if current is None:
            raise NotFoundError(f"Model '{model_id}' not found")
        if not current.rollback_parent_id:
            raise ValidationError(f"Model '{model_id}' has no previous champion recorded for rollback")

        parent = (
            db.query(DeployedModelORM)
            .filter(DeployedModelORM.id == current.rollback_parent_id, DeployedModelORM.tenant_id == actor.tenant_id)
            .first()
        )
        if parent is None:
            raise NotFoundError(f"Rollback parent model '{current.rollback_parent_id}' not found")

        current.stage = "archived"
        current.status = "retired"
        current.traffic_weight = 0.0

        parent.stage = "champion"
        parent.status = "active"
        parent.traffic_weight = 1.0
        db.flush()

        self._audit.record(
            db,
            actor,
            action="model.rolled_back",
            resource_type="deployed_model",
            resource_id=parent.id,
            details={"retired_model_id": current.id, "restored_champion_id": parent.id},
        )
        return {
            "rolled_back_from": current.id,
            "restored_champion": self.serialize_model(parent),
        }

    def route_canary_prediction(
        self,
        db: Session,
        tenant_id: str,
        model_id: str,
        records: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Route prediction across Champion + active Canary weighted by traffic_weight."""
        primary = (
            db.query(DeployedModelORM)
            .filter(DeployedModelORM.id == model_id, DeployedModelORM.tenant_id == tenant_id)
            .first()
        )
        if primary is None:
            raise NotFoundError(f"Model '{model_id}' not found")

        canary = (
            db.query(DeployedModelORM)
            .filter(
                DeployedModelORM.tenant_id == tenant_id,
                DeployedModelORM.rollback_parent_id == primary.id,
                DeployedModelORM.status == "active",
                DeployedModelORM.stage == "canary",
            )
            .first()
        )

        chosen = primary
        if canary is not None and random.random() < float(canary.traffic_weight):
            chosen = canary

        pred = self._serving.predict(db, tenant_id, chosen.id, records)
        pred["routed_stage"] = chosen.stage
        pred["traffic_weight"] = chosen.traffic_weight
        pred["canary_active"] = canary is not None
        return pred

    @staticmethod
    def serialize_model(row: DeployedModelORM) -> dict[str, Any]:
        base = ModelServingService.serialize_deployed(row)
        base["stage"] = row.stage
        base["traffic_weight"] = row.traffic_weight
        base["rollback_parent_id"] = row.rollback_parent_id
        return base
