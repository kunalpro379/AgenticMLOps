"""FastAPI /api/v1 endpoints for Google OAuth2, Google Colab Compute Instances, and 12-Stage Autonomous MLOps."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import APIRouter, Depends, Header, Query, Request, Response, status
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from apps.api.deps import get_actor_context, get_db
from apps.api.schemas import ModelPredictRequest
from automl.ingestion.loader import load_dataframe
from automl.mlops.governance import CanaryRolloutRouter, FeatureStoreService
from automl.mlops.pipeline_orchestrator import AutonomousMLOpsPipeline
from automl.monitoring.drift import DriftMonitoringService
from core.domain.models import ActorContext, ActorRole
from core.exceptions.errors import NotFoundError, PolicyDeniedError
from infrastructure.database.models import ColabJobORM, ColabSessionORM, DeployedModelORM, MLOpsPipelineRunORM
from infrastructure.database.session import DatabaseManager
from integrations.colab.session_manager import (
    ColabSessionManager,
    start_simulated_colab_worker,
    stop_simulated_colab_worker,
)
from modules.security.google_oauth import GoogleOAuthService

router = APIRouter(prefix="/api/v1", tags=["Google OAuth, Colab Compute & Autonomous MLOps"])

_oauth = GoogleOAuthService()
_colab = ColabSessionManager()
_features = FeatureStoreService()
_canary = CanaryRolloutRouter()
_drift = DriftMonitoringService()


# ---- Request Schemas ----


class GoogleLocalConnectRequest(BaseModel):
    email: str
    name: str = ""
    access_token: str | None = None


class ColabSessionCreateRequest(BaseModel):
    instance_name: str = "colab-gpu-t4"
    accelerator_type: str = "GPU"
    control_plane_url: str | None = None
    user_email: str | None = None


class ColabRegisterRequest(BaseModel):
    gpu_name: str = "Tesla T4"
    gpu_memory_gb: float = 15.0
    ram_gb: float = 12.7
    python_version: str = "3.12"
    hostname: str = "colab-vm"
    drive_mounted: bool = True


class ColabProgressRequest(BaseModel):
    progress_pct: int = 0
    log_line: str = ""


class ColabJobResultRequest(BaseModel):
    status: str = "SUCCEEDED"
    result: dict[str, Any] | None = None
    logs: str = ""
    error_message: str | None = None


class ColabSimulateWorkerRequest(BaseModel):
    pair_token: str
    gpu_name: str = "Tesla T4 (Colab GPU)"
    gpu_memory_gb: float = 15.0


class MLOpsPipelineCreateRequest(BaseModel):
    dataset_path: str
    target_column: str | None = None
    problem_type: str | None = None
    execution_target: str = "colab_remote"  # colab_remote | colab_notebook | local
    colab_session_id: str | None = None
    rollout_strategy: str = "canary"  # canary | shadow | direct
    canary_weight: float = 0.20
    time_budget_seconds: int = 12
    optuna_trials: int = 5
    enable_flaml: bool = True
    enable_optuna: bool = True
    enable_stacking: bool = True
    auto_deploy: bool = True
    async_mode: bool = False


class SelfHealRequest(BaseModel):
    simulate_drift: bool = True
    execution_target: str = "colab_remote"
    colab_session_id: str | None = None
    rollout_strategy: str = "canary"


# ---- Google OAuth 2.0 Endpoints ----


@router.get("/auth/google/login")
def google_oauth_login(
    redirect_uri: str | None = Query(default=None),
    actor: ActorContext = Depends(get_actor_context),
) -> dict[str, Any]:
    return _oauth.create_authorization_url(actor, redirect_uri=redirect_uri)


@router.get("/auth/google/callback")
def google_oauth_callback(
    code: str = Query(...),
    state: str = Query(...),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    return _oauth.exchange_code_and_create_session(db, code=code, state=state)


@router.post("/auth/google/connect-local", status_code=status.HTTP_201_CREATED)
def google_connect_local(
    body: GoogleLocalConnectRequest,
    db: Session = Depends(get_db),
    actor: ActorContext = Depends(get_actor_context),
) -> dict[str, Any]:
    return _oauth.connect_local_google_account(
        db=db,
        actor=actor,
        email=body.email,
        name=body.name,
        access_token=body.access_token,
    )


@router.get("/auth/google/session")
def get_google_session(
    db: Session = Depends(get_db),
    actor: ActorContext = Depends(get_actor_context),
) -> dict[str, Any]:
    sess = _oauth.get_active_session(db, actor.tenant_id)
    return {
        "connected": sess is not None,
        "oauth_configured": _oauth.is_oauth_configured(),
        "session": _oauth.serialize(sess) if sess else None,
    }


@router.post("/auth/google/logout")
def google_logout(
    db: Session = Depends(get_db),
    actor: ActorContext = Depends(get_actor_context),
) -> dict[str, Any]:
    return _oauth.logout(db, actor)


# ---- Google Colab Compute Fleet & Remote Worker Bridge ----


@router.post("/colab/sessions", status_code=status.HTTP_201_CREATED)
def create_colab_session(
    body: ColabSessionCreateRequest,
    db: Session = Depends(get_db),
    actor: ActorContext = Depends(get_actor_context),
) -> dict[str, Any]:
    if actor.actor_role == ActorRole.VIEWER:
        raise PolicyDeniedError("Viewer role cannot provision Colab runtime sessions")
    return _colab.create_session(
        db=db,
        actor=actor,
        instance_name=body.instance_name,
        accelerator_type=body.accelerator_type,
        control_plane_url=body.control_plane_url,
        user_email=body.user_email,
    )


@router.get("/colab/sessions")
def list_colab_sessions(
    db: Session = Depends(get_db),
    actor: ActorContext = Depends(get_actor_context),
) -> dict[str, Any]:
    sessions = _colab.list_sessions(db, actor.tenant_id)
    return {"count": len(sessions), "sessions": sessions}


@router.get("/colab/sessions/{session_id}/bootstrap.ipynb")
def download_colab_bootstrap_notebook(
    session_id: str,
    db: Session = Depends(get_db),
) -> FileResponse:
    sess = db.query(ColabSessionORM).filter(ColabSessionORM.id == session_id).first()
    if sess is None or not sess.bootstrap_notebook_path or not Path(sess.bootstrap_notebook_path).exists():
        raise NotFoundError(f"Bootstrap notebook for Colab session '{session_id}' not found")
    return FileResponse(
        path=sess.bootstrap_notebook_path,
        media_type="application/x-ipynb+json",
        filename=Path(sess.bootstrap_notebook_path).name,
    )


@router.post("/colab/sessions/{session_id}/register")
def register_colab_worker(
    session_id: str,
    body: ColabRegisterRequest,
    pair_token: str = Header(..., alias="X-Colab-Pair-Token"),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    return _colab.register_instance(db, session_id, pair_token, body.model_dump())


@router.post("/colab/sessions/{session_id}/heartbeat")
def colab_worker_heartbeat(
    session_id: str,
    body: dict[str, Any],
    pair_token: str = Header(..., alias="X-Colab-Pair-Token"),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    return _colab.heartbeat(db, session_id, pair_token, telemetry=body)


@router.get("/colab/sessions/{session_id}/next-job")
def colab_worker_poll_job(
    session_id: str,
    pair_token: str = Header(..., alias="X-Colab-Pair-Token"),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    job = _colab.lease_next_job(db, session_id, pair_token)
    return {"job": job}


@router.post("/colab/sessions/{session_id}/jobs/{job_id}/progress")
def colab_worker_job_progress(
    session_id: str,
    job_id: str,
    body: ColabProgressRequest,
    pair_token: str = Header(..., alias="X-Colab-Pair-Token"),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    return _colab.update_job_progress(db, session_id, pair_token, job_id, body.progress_pct, body.log_line)


@router.post("/colab/sessions/{session_id}/jobs/{job_id}/result")
def colab_worker_job_result(
    session_id: str,
    job_id: str,
    body: ColabJobResultRequest,
    pair_token: str = Header(..., alias="X-Colab-Pair-Token"),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    return _colab.complete_job(
        db=db,
        session_id=session_id,
        pair_token=pair_token,
        job_id=job_id,
        status=body.status,
        result=body.result,
        logs=body.logs,
        error_message=body.error_message,
    )


@router.get("/colab/jobs")
def list_colab_jobs(
    session_id: str | None = Query(default=None),
    db: Session = Depends(get_db),
    actor: ActorContext = Depends(get_actor_context),
) -> dict[str, Any]:
    jobs = _colab.list_jobs(db, actor.tenant_id, session_id=session_id)
    return {"count": len(jobs), "jobs": jobs}


@router.post("/colab/sessions/{session_id}/simulate-worker")
def start_simulated_colab_runtime(
    session_id: str,
    body: ColabSimulateWorkerRequest,
    request: Request,
    actor: ActorContext = Depends(get_actor_context),
) -> dict[str, Any]:
    if actor.actor_role == ActorRole.VIEWER:
        raise PolicyDeniedError("Viewer role cannot start Colab workers")
    info = start_simulated_colab_worker(
        db_manager=request.app.state.db_manager,
        session_id=session_id,
        pair_token=body.pair_token,
        gpu_name=body.gpu_name,
        gpu_memory_gb=body.gpu_memory_gb,
    )
    return {"connected": True, "session": info}


@router.post("/colab/sessions/{session_id}/stop-worker")
def stop_simulated_colab_runtime(
    session_id: str,
    actor: ActorContext = Depends(get_actor_context),
) -> dict[str, Any]:
    if actor.actor_role == ActorRole.VIEWER:
        raise PolicyDeniedError("Viewer role cannot stop Colab workers")
    stop_simulated_colab_worker(session_id)
    return {"stopped": True, "session_id": session_id}


# ---- 12-Stage Autonomous MLOps Pipeline, Feature Store & Canary/Rollback ----


@router.post("/mlops/runs", status_code=status.HTTP_201_CREATED)
def launch_mlops_pipeline(
    body: MLOpsPipelineCreateRequest,
    response: Response,
    request: Request,
    db: Session = Depends(get_db),
    actor: ActorContext = Depends(get_actor_context),
) -> dict[str, Any]:
    if actor.actor_role == ActorRole.VIEWER:
        raise PolicyDeniedError("Viewer role cannot launch Autonomous MLOps pipelines")
    pipeline = AutonomousMLOpsPipeline(db_manager=request.app.state.db_manager)

    if body.async_mode:
        queued = pipeline.create_queued_run(
            db=db,
            actor=actor,
            dataset_path=body.dataset_path,
            target_column=body.target_column,
            problem_type=body.problem_type,
            execution_target=body.execution_target,
            colab_session_id=body.colab_session_id,
            rollout_strategy=body.rollout_strategy,
        )
        db.commit()
        pipeline.run_in_background_thread(
            actor=actor,
            run_id=queued["id"],
            dataset_path=body.dataset_path,
            target_column=body.target_column,
            problem_type=body.problem_type,
            execution_target=body.execution_target,
            colab_session_id=body.colab_session_id,
            rollout_strategy=body.rollout_strategy,
            canary_weight=body.canary_weight,
            time_budget_seconds=body.time_budget_seconds,
            optuna_trials=body.optuna_trials,
            enable_flaml=body.enable_flaml,
            enable_optuna=body.enable_optuna,
            enable_stacking=body.enable_stacking,
            auto_deploy=body.auto_deploy,
        )
        response.status_code = status.HTTP_202_ACCEPTED
        queued["stream_url"] = f"/api/v1/mlops/runs/{queued['id']}/stream"
        return queued

    return pipeline.run(
        db=db,
        actor=actor,
        dataset_path=body.dataset_path,
        target_column=body.target_column,
        problem_type=body.problem_type,
        execution_target=body.execution_target,
        colab_session_id=body.colab_session_id,
        rollout_strategy=body.rollout_strategy,
        canary_weight=body.canary_weight,
        time_budget_seconds=body.time_budget_seconds,
        optuna_trials=body.optuna_trials,
        enable_flaml=body.enable_flaml,
        enable_optuna=body.enable_optuna,
        enable_stacking=body.enable_stacking,
        auto_deploy=body.auto_deploy,
    )


@router.get("/mlops/runs/{run_id}/stream")
async def stream_mlops_pipeline_progress(
    run_id: str,
    request: Request,
    actor: ActorContext = Depends(get_actor_context),
) -> StreamingResponse:
    """
    Real-time Server-Sent Events (SSE) stream emitting:
      - `stage_update`: every stage transition across the 12-stage MLOps graph
      - `colab_progress`: live 0-100% progress, GPU telemetry, and incremental Colab console logs
      - `done`: final serialized MLOpsPipelineRun once terminal state is reached
    """
    db_mgr: DatabaseManager = request.app.state.db_manager
    terminal = {
        "COMPLETED",
        "DEPLOYED",
        "READY_IN_COLAB",
        "AWAITING_APPROVAL",
        "QUALITY_GATE_FAILED",
        "CHAMPION_RETAINED",
        "REJECTED_INSUFFICIENT_DATA",
        "FAILED",
    }

    async def event_generator():
        sent_stages = 0
        last_colab_pct = -1
        sent_log_len = 0
        last_status = ""
        ticks = 0

        while ticks < 1200:  # up to ~10 minutes at 0.5s intervals
            ticks += 1
            with db_mgr.session() as db:
                row = (
                    db.query(MLOpsPipelineRunORM)
                    .filter(MLOpsPipelineRunORM.id == run_id, MLOpsPipelineRunORM.tenant_id == actor.tenant_id)
                    .first()
                )
                if row is None:
                    yield f"event: error\ndata: {json.dumps({'message': 'Run not found'})}\n\n"
                    return

                stages = row.stages_json or []
                if len(stages) > sent_stages or row.status != last_status:
                    new_stages = stages[sent_stages:]
                    sent_stages = len(stages)
                    last_status = row.status
                    stage_pct = min(95, int((sent_stages / 10.0) * 100)) if row.status not in terminal else 100
                    payload = {
                        "run_id": row.id,
                        "status": row.status,
                        "current_stage": row.current_stage,
                        "overall_pct": stage_pct,
                        "new_stages": new_stages,
                        "total_stages_done": sent_stages,
                    }
                    yield f"event: stage_update\ndata: {json.dumps(payload, default=str)}\n\n"

                if row.colab_job_id:
                    job = db.query(ColabJobORM).filter(ColabJobORM.id == row.colab_job_id).first()
                    if job is not None:
                        logs = job.logs_text or ""
                        if job.progress_pct != last_colab_pct or len(logs) > sent_log_len:
                            new_logs = logs[sent_log_len:]
                            sent_log_len = len(logs)
                            last_colab_pct = job.progress_pct
                            sess = (
                                db.query(ColabSessionORM)
                                .filter(ColabSessionORM.id == job.colab_session_id)
                                .first()
                            )
                            colab_evt = {
                                "job_id": job.id,
                                "status": job.status,
                                "progress_pct": job.progress_pct,
                                "new_logs": new_logs,
                                "gpu_name": sess.gpu_name if sess else None,
                                "gpu_memory_gb": sess.gpu_memory_gb if sess else None,
                            }
                            yield f"event: colab_progress\ndata: {json.dumps(colab_evt, default=str)}\n\n"

                if row.status in terminal:
                    final_payload = AutonomousMLOpsPipeline.serialize_run(row)
                    yield f"event: done\ndata: {json.dumps(final_payload, default=str)}\n\n"
                    return

            await asyncio.sleep(0.35)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/colab/jobs/{job_id}/stream")
async def stream_colab_job_logs(
    job_id: str,
    request: Request,
    actor: ActorContext = Depends(get_actor_context),
) -> StreamingResponse:
    """Real-time SSE stream of an individual Colab GPU job's progress percentage and console logs."""
    db_mgr: DatabaseManager = request.app.state.db_manager

    async def gen():
        sent_len = 0
        last_pct = -1
        for _ in range(1200):
            with db_mgr.session() as db:
                job = (
                    db.query(ColabJobORM)
                    .filter(ColabJobORM.id == job_id, ColabJobORM.tenant_id == actor.tenant_id)
                    .first()
                )
                if job is None:
                    yield f"event: error\ndata: {json.dumps({'message': 'Job not found'})}\n\n"
                    return
                logs = job.logs_text or ""
                if job.progress_pct != last_pct or len(logs) > sent_len:
                    delta = logs[sent_len:]
                    sent_len = len(logs)
                    last_pct = job.progress_pct
                    yield (
                        f"event: colab_progress\ndata: "
                        f"{json.dumps({'job_id': job.id, 'status': job.status, 'progress_pct': job.progress_pct, 'new_logs': delta})}\n\n"
                    )
                if job.status in ("SUCCEEDED", "FAILED"):
                    yield f"event: done\ndata: {json.dumps(ColabSessionManager.serialize_job(job), default=str)}\n\n"
                    return
            await asyncio.sleep(0.35)

    return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@router.get("/mlops/runs")
def list_mlops_runs(
    request: Request,
    db: Session = Depends(get_db),
    actor: ActorContext = Depends(get_actor_context),
) -> dict[str, Any]:
    runs = AutonomousMLOpsPipeline(db_manager=request.app.state.db_manager).list_runs(db, actor.tenant_id)
    return {"count": len(runs), "runs": runs}


@router.get("/mlops/runs/{run_id}")
def get_mlops_run(
    run_id: str,
    request: Request,
    db: Session = Depends(get_db),
    actor: ActorContext = Depends(get_actor_context),
) -> dict[str, Any]:
    run = AutonomousMLOpsPipeline(db_manager=request.app.state.db_manager).get_run(db, actor.tenant_id, run_id)
    if run is None:
        raise NotFoundError(f"MLOps pipeline run '{run_id}' not found")
    return run


@router.get("/mlops/runs/{run_id}/notebook.ipynb")
def download_mlops_pipeline_notebook(
    run_id: str,
    db: Session = Depends(get_db),
) -> FileResponse:
    row = db.query(MLOpsPipelineRunORM).filter(MLOpsPipelineRunORM.id == run_id).first()
    if row is None or not row.notebook_path or not Path(row.notebook_path).exists():
        raise NotFoundError(f"Compiled Colab notebook for MLOps run '{run_id}' not found")
    return FileResponse(
        path=row.notebook_path,
        media_type="application/x-ipynb+json",
        filename=Path(row.notebook_path).name,
    )


@router.get("/mlops/feature-sets")
def list_feature_sets(
    db: Session = Depends(get_db),
    actor: ActorContext = Depends(get_actor_context),
) -> dict[str, Any]:
    items = _features.list_feature_sets(db, actor.tenant_id)
    return {"count": len(items), "feature_sets": items}


@router.post("/mlops/models/{model_id}/predict-canary")
def predict_with_canary_routing(
    model_id: str,
    body: ModelPredictRequest,
    db: Session = Depends(get_db),
    actor: ActorContext = Depends(get_actor_context),
) -> dict[str, Any]:
    return _canary.route_canary_prediction(db, actor.tenant_id, model_id, body.records)


@router.post("/mlops/models/{model_id}/promote")
def promote_canary_model(
    model_id: str,
    db: Session = Depends(get_db),
    actor: ActorContext = Depends(get_actor_context),
) -> dict[str, Any]:
    if actor.actor_role not in (ActorRole.ADMIN, ActorRole.APPROVER):
        raise PolicyDeniedError("Only approver or admin role can promote Canary models to 100% Champion")
    return _canary.promote_to_champion(db, actor, model_id)


@router.post("/mlops/models/{model_id}/rollback")
def rollback_deployed_model(
    model_id: str,
    db: Session = Depends(get_db),
    actor: ActorContext = Depends(get_actor_context),
) -> dict[str, Any]:
    if actor.actor_role not in (ActorRole.ADMIN, ActorRole.APPROVER, ActorRole.ENGINEER):
        raise PolicyDeniedError("Insufficient permission to trigger production rollback")
    return _canary.rollback(db, actor, model_id)


@router.post("/mlops/models/{model_id}/self-heal")
def trigger_autonomous_self_healing_retrain(
    model_id: str,
    body: SelfHealRequest,
    request: Request,
    db: Session = Depends(get_db),
    actor: ActorContext = Depends(get_actor_context),
) -> dict[str, Any]:
    """Closed-loop Evidently drift detection that automatically launches a 12-stage MLOps pipeline on Colab."""
    if actor.actor_role == ActorRole.VIEWER:
        raise PolicyDeniedError("Viewer role cannot trigger self-healing retraining")

    model = (
        db.query(DeployedModelORM)
        .filter(DeployedModelORM.id == model_id, DeployedModelORM.tenant_id == actor.tenant_id)
        .first()
    )
    if model is None:
        raise NotFoundError(f"Deployed model '{model_id}' not found")

    ref_df = load_dataframe(model.reference_data_path)
    shifted = ref_df.sample(n=min(120, len(ref_df)), random_state=101).copy()
    if body.simulate_drift:
        for col in shifted.select_dtypes(include=[np.number]).columns:
            if col == model.target_column:
                continue
            std = float(shifted[col].std(ddof=0) or 1.0)
            shifted[col] = shifted[col] + 2.6 * std

    pipeline = AutonomousMLOpsPipeline(db_manager=request.app.state.db_manager)

    def _mlops_retrain_cb(db: Session, actor: ActorContext, dataset_path: str, target_column: str | None, problem_type: str | None):
        return pipeline.run(
            db=db,
            actor=actor,
            dataset_path=dataset_path,
            target_column=target_column,
            problem_type=problem_type,
            execution_target=body.execution_target,
            colab_session_id=body.colab_session_id,
            rollout_strategy=body.rollout_strategy,
            time_budget_seconds=10,
            optuna_trials=4,
            enable_flaml=False,
            enable_optuna=True,
            enable_stacking=True,
            auto_deploy=True,
            triggered_by="drift_self_heal",
        )

    return _drift.monitor_deployed_model(
        db=db,
        actor=actor,
        model_id=model_id,
        current_records=shifted.to_dict(orient="records"),
        auto_retrain=True,
        retrain_callback=_mlops_retrain_cb,
    )
