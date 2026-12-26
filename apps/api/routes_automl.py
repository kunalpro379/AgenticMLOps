"""Autonomous AutoML Studio, Dataset Upload, Model Serving & Evidently Drift Monitoring endpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, File, Response, UploadFile, status
from sqlalchemy.orm import Session

from apps.api.deps import get_actor_context, get_db
from apps.api.schemas import (
    AutoMLDeployRequest,
    AutoMLRunCreateRequest,
    DriftMonitorRequest,
    ModelPredictRequest,
)
from automl.agent.orchestrator import AutonomousAutoMLAgent
from automl.deployment.serving import ModelServingService
from automl.ingestion.loader import ensure_sample_datasets, load_dataframe
from automl.monitoring.drift import DriftMonitoringService
from core.config.settings import get_settings
from core.domain.models import ActorContext, ActorRole, ExecutionStatus
from core.exceptions.errors import NotFoundError, PolicyDeniedError, ValidationError
from infrastructure.database.models import DeployedModelORM
from modules.execution.service import ExecutionManager

router = APIRouter(prefix="/api/v1", tags=["Autonomous AutoML & Model Serving"])

_agent = AutonomousAutoMLAgent()
_serving = ModelServingService()
_drift = DriftMonitoringService()
_exec_mgr = ExecutionManager()


@router.get("/automl/datasets")
def list_datasets(
    _actor: ActorContext = Depends(get_actor_context),
) -> dict[str, Any]:
    settings = get_settings()
    samples = ensure_sample_datasets()
    datasets: list[dict[str, Any]] = []

    for name, path_str in samples.items():
        p = Path(path_str)
        if p.exists():
            df = load_dataframe(p)
            datasets.append(
                {
                    "name": name,
                    "filename": p.name,
                    "path": str(p.resolve()),
                    "source": "sample",
                    "rows": len(df),
                    "columns": list(df.columns),
                }
            )

    uploads_dir = settings.data_dir / "uploads"
    if uploads_dir.exists():
        for p in sorted(uploads_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in (".csv", ".parquet", ".json"):
                try:
                    df = load_dataframe(p)
                    datasets.append(
                        {
                            "name": p.stem,
                            "filename": p.name,
                            "path": str(p.resolve()),
                            "source": "uploaded",
                            "rows": len(df),
                            "columns": list(df.columns),
                        }
                    )
                except Exception:
                    pass
    return {"datasets": datasets}


@router.post("/automl/datasets/upload", status_code=status.HTTP_201_CREATED)
async def upload_dataset(
    file: UploadFile = File(...),
    actor: ActorContext = Depends(get_actor_context),
) -> dict[str, Any]:
    if actor.actor_role == ActorRole.VIEWER:
        raise PolicyDeniedError("Viewer role cannot upload datasets")
    if not file.filename:
        raise ValidationError("Uploaded file missing filename")
    safe_name = Path(file.filename).name
    ext = Path(safe_name).suffix.lower()
    if ext not in (".csv", ".parquet", ".json", ".jsonl"):
        raise ValidationError(f"Unsupported dataset format '{ext}'. Upload CSV, Parquet, or JSON.")

    settings = get_settings()
    dest = settings.data_dir / "uploads" / safe_name
    dest.parent.mkdir(parents=True, exist_ok=True)
    content = await file.read()
    dest.write_bytes(content)

    df = load_dataframe(dest)
    return {
        "filename": safe_name,
        "path": str(dest.resolve()),
        "rows": len(df),
        "columns": list(df.columns),
        "size_bytes": len(content),
    }


@router.post("/automl/runs", status_code=status.HTTP_201_CREATED)
def launch_automl_run(
    body: AutoMLRunCreateRequest,
    db: Session = Depends(get_db),
    actor: ActorContext = Depends(get_actor_context),
) -> dict[str, Any]:
    if actor.actor_role == ActorRole.VIEWER:
        raise PolicyDeniedError("Viewer role cannot launch AutoML runs")
    return _agent.run(
        db=db,
        actor=actor,
        dataset_path=body.dataset_path,
        target_column=body.target_column,
        problem_type=body.problem_type,
        time_budget_seconds=body.time_budget_seconds,
        optuna_trials=body.optuna_trials,
        enable_flaml=body.enable_flaml,
        enable_optuna=body.enable_optuna,
        auto_deploy=body.auto_deploy,
        use_prefect=body.use_prefect,
    )


@router.get("/automl/runs")
def list_automl_runs(
    db: Session = Depends(get_db),
    actor: ActorContext = Depends(get_actor_context),
) -> dict[str, Any]:
    runs = _agent.list_runs(db, actor.tenant_id)
    return {"count": len(runs), "runs": runs}


@router.get("/automl/runs/{run_id}")
def get_automl_run(
    run_id: str,
    db: Session = Depends(get_db),
    actor: ActorContext = Depends(get_actor_context),
) -> dict[str, Any]:
    run = _agent.get_run(db, actor.tenant_id, run_id)
    if run is None:
        raise NotFoundError(f"AutoML run '{run_id}' not found")
    return run


@router.post("/automl/runs/{run_id}/deploy")
def deploy_automl_model(
    run_id: str,
    body: AutoMLDeployRequest,
    response: Response,
    db: Session = Depends(get_db),
    actor: ActorContext = Depends(get_actor_context),
) -> dict[str, Any]:
    if actor.actor_role == ActorRole.VIEWER:
        raise PolicyDeniedError("Viewer role cannot deploy models")

    # Enforce Capability OS production deployment approval gate unless admin/approver
    if not body.bypass_approval or actor.actor_role not in (ActorRole.ADMIN, ActorRole.APPROVER):
        gate = _exec_mgr.execute_capability(
            db=db,
            actor=actor,
            capability_id_or_name="automl_deploy_production_gate",
            inputs={"automl_run_id": run_id, "model_name": body.model_name},
        )
        if gate["status"] == ExecutionStatus.WAITING_APPROVAL.value:
            response.status_code = status.HTTP_202_ACCEPTED
            return {
                "status": "AWAITING_APPROVAL",
                "approval_id": gate.get("approval_id"),
                "execution_id": gate["execution_id"],
                "message": "Production deployment requires human approval from an approver or admin.",
            }

    deployed = _serving.deploy_from_run(
        db=db, actor=actor, run_id=run_id, model_name=body.model_name, version=body.version
    )
    return {"status": "DEPLOYED", "deployed_model": deployed}


# ---- Live Model Serving & Drift Monitoring ----


@router.get("/models")
def list_deployed_models(
    db: Session = Depends(get_db),
    actor: ActorContext = Depends(get_actor_context),
) -> dict[str, Any]:
    models = _serving.list_models(db, actor.tenant_id)
    return {"count": len(models), "models": models}


@router.post("/models/{model_id}/predict")
def predict_online(
    model_id: str,
    body: ModelPredictRequest,
    db: Session = Depends(get_db),
    actor: ActorContext = Depends(get_actor_context),
) -> dict[str, Any]:
    return _serving.predict(db, actor.tenant_id, model_id, body.records)


@router.post("/models/{model_id}/predict/batch")
def predict_batch(
    model_id: str,
    body: ModelPredictRequest,
    db: Session = Depends(get_db),
    actor: ActorContext = Depends(get_actor_context),
) -> dict[str, Any]:
    res = _serving.predict(db, actor.tenant_id, model_id, body.records)
    res["mode"] = "batch"
    return res


@router.post("/models/{model_id}/monitor/drift")
def monitor_model_drift(
    model_id: str,
    body: DriftMonitorRequest,
    db: Session = Depends(get_db),
    actor: ActorContext = Depends(get_actor_context),
) -> dict[str, Any]:
    records = body.current_records
    if body.simulate_drift and not records and not body.current_dataset_path:
        # Generate a realistic covariate-shifted production batch from reference data for demo/testing
        model = (
            db.query(DeployedModelORM)
            .filter(DeployedModelORM.id == model_id, DeployedModelORM.tenant_id == actor.tenant_id)
            .first()
        )
        if model is None:
            raise NotFoundError(f"Deployed model '{model_id}' not found")
        ref_df = load_dataframe(model.reference_data_path)
        shifted = ref_df.sample(n=min(120, len(ref_df)), random_state=99).copy()
        for col in shifted.select_dtypes(include=[np.number]).columns:
            if col == model.target_column:
                continue
            std = float(shifted[col].std(ddof=0) or 1.0)
            shifted[col] = shifted[col] + 2.75 * std
        records = shifted.to_dict(orient="records")

    def _retrain_cb(db: Session, actor: ActorContext, dataset_path: str, target_column: str | None, problem_type: str | None):
        return _agent.run(
            db=db,
            actor=actor,
            dataset_path=dataset_path,
            target_column=target_column,
            problem_type=problem_type,
            time_budget_seconds=10,
            optuna_trials=4,
            enable_flaml=False,
            enable_optuna=True,
            auto_deploy=False,
        )

    return _drift.monitor_deployed_model(
        db=db,
        actor=actor,
        model_id=model_id,
        current_records=records,
        current_dataset_path=body.current_dataset_path,
        auto_retrain=body.auto_retrain,
        retrain_callback=_retrain_cb if body.auto_retrain else None,
    )


@router.get("/models/{model_id}/drift-reports")
def list_drift_reports(
    model_id: str,
    db: Session = Depends(get_db),
    actor: ActorContext = Depends(get_actor_context),
) -> dict[str, Any]:
    reports = _drift.list_reports(db, actor.tenant_id, model_id)
    return {"count": len(reports), "reports": reports}
