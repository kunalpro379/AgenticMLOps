"""
Capability OS Colab Session Manager, Remote Job Queue, Live Colab Worker Client,
and `ColabExecutionRuntime` (`RuntimeType.COLAB`) integrated into Capability OS RuntimeFactory.
"""

from __future__ import annotations

import hashlib
import platform
import secrets
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from automl.capabilities_pack import cap_train_model_family, cap_tune_optuna
from automl.ingestion.loader import load_dataframe
from core.config.settings import get_settings
from core.domain.models import (
    ActorContext,
    CapabilityManifest,
    ExecutionContext,
    ExecutionRequest,
    ExecutionResult,
    ExecutionStatus,
    RuntimeType,
)
from core.events.bus import DomainEvent, get_event_bus
from core.exceptions.errors import ConflictError, NotFoundError, PolicyDeniedError
from core.interfaces.contracts import ExecutionRuntime, PreparedEnvironment
from infrastructure.database.models import ColabJobORM, ColabSessionORM
from infrastructure.database.session import DatabaseManager
from integrations.colab.drive_sync import GoogleDriveSyncClient
from integrations.colab.notebook_builder import build_colab_worker_bootstrap_notebook
from modules.security.google_oauth import GoogleOAuthService
from modules.security.service import AuditService


def _hash_token(raw: str) -> str:
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class ColabSessionManager:
    """Manages user-owned Google Colab instances, pairing tokens, heartbeats, and remote job queues."""

    def __init__(self) -> None:
        self._oauth = GoogleOAuthService()
        self._drive = GoogleDriveSyncClient()
        self._audit = AuditService()
        self._bus = get_event_bus()

    def create_session(
        self,
        db: Session,
        actor: ActorContext,
        instance_name: str = "colab-gpu-t4",
        accelerator_type: str = "GPU",
        control_plane_url: str | None = None,
        user_email: str | None = None,
    ) -> dict[str, Any]:
        settings = get_settings()
        gsess = self._oauth.get_active_session(db, actor.tenant_id)
        email = user_email or (gsess.email if gsess else f"{actor.actor_id}@google-colab.user")

        raw_pair_token = f"cos_colab_{secrets.token_urlsafe(24)}"
        sess = ColabSessionORM(
            tenant_id=actor.tenant_id,
            google_session_id=gsess.id if gsess else None,
            user_email=email,
            instance_name=instance_name,
            pair_token_hash=_hash_token(raw_pair_token),
            accelerator_type=accelerator_type.upper(),
            status="awaiting_connection",
        )
        db.add(sess)
        db.flush()

        cp_url = (control_plane_url or settings.public_control_plane_url).rstrip("/")
        nb_path, _nb = build_colab_worker_bootstrap_notebook(
            session_id=sess.id,
            pair_token=raw_pair_token,
            control_plane_url=cp_url,
            instance_name=instance_name,
            accelerator=accelerator_type,
            user_email=email,
        )
        sess.bootstrap_notebook_path = nb_path

        # Sync bootstrap notebook to user's Google Drive if live OAuth token is present
        access_token = None
        folder_id = None
        if gsess and gsess.encrypted_tokens:
            tokens = self._oauth.decrypt_tokens(gsess)
            access_token = tokens.get("access_token")
            folder_id = gsess.drive_folder_id

        sync_info = self._drive.sync_notebook_for_colab(nb_path, access_token=access_token, folder_id=folder_id)
        if sync_info.get("synced"):
            sess.drive_file_id = sync_info.get("file_id")
            if gsess and sync_info.get("folder_id"):
                gsess.drive_folder_id = sync_info["folder_id"]
        sess.colab_launch_url = sync_info.get("colab_url")
        db.flush()

        self._audit.record(
            db,
            actor,
            action="colab.session_created",
            resource_type="colab_session",
            resource_id=sess.id,
            details={"instance_name": instance_name, "user_email": email, "accelerator": accelerator_type},
        )
        out = self.serialize_session(sess)
        out["pair_token"] = raw_pair_token  # Shown once upon creation for Colab pairing
        out["drive_sync"] = sync_info
        out["colab_bootstrap_snippet"] = (
            f"# Paste into Google Colab cell:\n"
            f"!curl -sSL {cp_url}/api/v1/colab/sessions/{sess.id}/bootstrap.ipynb -o worker.ipynb\n"
            f"# Or upload the downloaded .ipynb and run with SESSION_ID='{sess.id}'"
        )
        return out

    def verify_pair_token(self, db: Session, session_id: str, pair_token: str) -> ColabSessionORM:
        sess = db.query(ColabSessionORM).filter(ColabSessionORM.id == session_id).first()
        if sess is None:
            raise NotFoundError(f"Colab session '{session_id}' not found")
        if _hash_token(pair_token) != sess.pair_token_hash:
            raise PolicyDeniedError("Invalid Colab session pair token")
        return sess

    def register_instance(
        self,
        db: Session,
        session_id: str,
        pair_token: str,
        hardware: dict[str, Any],
    ) -> dict[str, Any]:
        sess = self.verify_pair_token(db, session_id, pair_token)
        sess.gpu_name = str(hardware.get("gpu_name", "CPU"))
        sess.gpu_memory_gb = float(hardware.get("gpu_memory_gb", 0.0))
        sess.ram_gb = float(hardware.get("ram_gb", 0.0))
        sess.python_version = str(hardware.get("python_version", ""))
        sess.telemetry_json = hardware
        sess.status = "connected"
        sess.last_heartbeat_at = datetime.now(timezone.utc)
        db.flush()
        self._bus.publish(
            DomainEvent(
                event_type="colab.instance_connected",
                tenant_id=sess.tenant_id,
                resource_id=sess.id,
                payload={"gpu_name": sess.gpu_name, "user_email": sess.user_email},
            )
        )
        return self.serialize_session(sess)

    def heartbeat(
        self,
        db: Session,
        session_id: str,
        pair_token: str,
        telemetry: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        sess = self.verify_pair_token(db, session_id, pair_token)
        sess.last_heartbeat_at = datetime.now(timezone.utc)
        if sess.status in ("awaiting_connection", "disconnected"):
            sess.status = "connected"
        if telemetry:
            sess.telemetry_json = {**(sess.telemetry_json or {}), **telemetry}
        db.flush()
        return {"session_id": sess.id, "status": sess.status, "heartbeat": sess.last_heartbeat_at.isoformat()}

    def enqueue_job(
        self,
        db: Session,
        tenant_id: str,
        colab_session_id: str,
        job_type: str,
        payload: dict[str, Any],
        pipeline_run_id: str | None = None,
    ) -> ColabJobORM:
        sess = (
            db.query(ColabSessionORM)
            .filter(ColabSessionORM.id == colab_session_id, ColabSessionORM.tenant_id == tenant_id)
            .first()
        )
        if sess is None:
            raise NotFoundError(f"Colab session '{colab_session_id}' not found")
        job = ColabJobORM(
            tenant_id=tenant_id,
            colab_session_id=colab_session_id,
            pipeline_run_id=pipeline_run_id,
            job_type=job_type,
            status="QUEUED",
            progress_pct=0,
            payload_json=payload,
        )
        db.add(job)
        db.flush()
        return job

    def lease_next_job(self, db: Session, session_id: str, pair_token: str) -> dict[str, Any] | None:
        sess = self.verify_pair_token(db, session_id, pair_token)
        sess.last_heartbeat_at = datetime.now(timezone.utc)
        job = (
            db.query(ColabJobORM)
            .filter(ColabJobORM.colab_session_id == sess.id, ColabJobORM.status == "QUEUED")
            .order_by(ColabJobORM.created_at.asc())
            .first()
        )
        if job is None:
            if sess.status == "busy":
                sess.status = "connected"
            db.flush()
            return None
        job.status = "RUNNING"
        job.started_at = datetime.now(timezone.utc)
        job.progress_pct = 5
        sess.status = "busy"
        db.flush()
        return self.serialize_job(job)

    def update_job_progress(
        self,
        db: Session,
        session_id: str,
        pair_token: str,
        job_id: str,
        progress_pct: int,
        log_line: str = "",
    ) -> dict[str, Any]:
        sess = self.verify_pair_token(db, session_id, pair_token)
        job = (
            db.query(ColabJobORM)
            .filter(ColabJobORM.id == job_id, ColabJobORM.colab_session_id == sess.id)
            .first()
        )
        if job is None:
            raise NotFoundError(f"Colab job '{job_id}' not found")
        job.progress_pct = max(0, min(100, int(progress_pct)))
        if log_line:
            job.logs_text = (job.logs_text + "\n" + log_line).strip()
        sess.last_heartbeat_at = datetime.now(timezone.utc)
        db.flush()
        return self.serialize_job(job)

    def complete_job(
        self,
        db: Session,
        session_id: str,
        pair_token: str,
        job_id: str,
        status: str,
        result: dict[str, Any] | None = None,
        logs: str = "",
        error_message: str | None = None,
    ) -> dict[str, Any]:
        sess = self.verify_pair_token(db, session_id, pair_token)
        job = (
            db.query(ColabJobORM)
            .filter(ColabJobORM.id == job_id, ColabJobORM.colab_session_id == sess.id)
            .first()
        )
        if job is None:
            raise NotFoundError(f"Colab job '{job_id}' not found")
        job.status = status
        job.progress_pct = 100 if status == "SUCCEEDED" else job.progress_pct
        job.result_json = result
        if logs:
            job.logs_text = logs
        job.error_message = error_message
        job.finished_at = datetime.now(timezone.utc)
        sess.status = "connected"
        sess.last_heartbeat_at = datetime.now(timezone.utc)
        db.flush()
        self._bus.publish(
            DomainEvent(
                event_type=f"colab.job_{status.lower()}",
                tenant_id=sess.tenant_id,
                resource_id=job.id,
                payload={"session_id": sess.id, "pipeline_run_id": job.pipeline_run_id},
            )
        )
        return self.serialize_job(job)

    def get_active_connected_session(self, db: Session, tenant_id: str, session_id: str | None = None) -> ColabSessionORM | None:
        q = db.query(ColabSessionORM).filter(ColabSessionORM.tenant_id == tenant_id)
        if session_id:
            return q.filter(ColabSessionORM.id == session_id).first()
        return (
            q.filter(ColabSessionORM.status.in_(["connected", "busy"]))
            .order_by(ColabSessionORM.last_heartbeat_at.desc())
            .first()
        )

    def list_sessions(self, db: Session, tenant_id: str) -> list[dict[str, Any]]:
        rows = (
            db.query(ColabSessionORM)
            .filter(ColabSessionORM.tenant_id == tenant_id)
            .order_by(ColabSessionORM.created_at.desc())
            .all()
        )
        return [self.serialize_session(r) for r in rows]

    def list_jobs(self, db: Session, tenant_id: str, session_id: str | None = None, limit: int = 30) -> list[dict[str, Any]]:
        q = db.query(ColabJobORM).filter(ColabJobORM.tenant_id == tenant_id)
        if session_id:
            q = q.filter(ColabJobORM.colab_session_id == session_id)
        rows = q.order_by(ColabJobORM.created_at.desc()).limit(limit).all()
        return [self.serialize_job(r) for r in rows]

    @staticmethod
    def serialize_session(s: ColabSessionORM) -> dict[str, Any]:
        return {
            "session_id": s.id,
            "tenant_id": s.tenant_id,
            "user_email": s.user_email,
            "instance_name": s.instance_name,
            "accelerator_type": s.accelerator_type,
            "gpu_name": s.gpu_name,
            "gpu_memory_gb": s.gpu_memory_gb,
            "ram_gb": s.ram_gb,
            "python_version": s.python_version,
            "status": s.status,
            "bootstrap_notebook_path": s.bootstrap_notebook_path,
            "drive_file_id": s.drive_file_id,
            "colab_launch_url": s.colab_launch_url,
            "telemetry": s.telemetry_json,
            "last_heartbeat_at": s.last_heartbeat_at.isoformat() if s.last_heartbeat_at else None,
            "created_at": s.created_at.isoformat() if s.created_at else None,
        }

    @staticmethod
    def serialize_job(j: ColabJobORM) -> dict[str, Any]:
        return {
            "job_id": j.id,
            "colab_session_id": j.colab_session_id,
            "pipeline_run_id": j.pipeline_run_id,
            "job_type": j.job_type,
            "status": j.status,
            "progress_pct": j.progress_pct,
            "payload": j.payload_json,
            "result": j.result_json,
            "logs": j.logs_text,
            "error_message": j.error_message,
            "created_at": j.created_at.isoformat() if j.created_at else None,
            "started_at": j.started_at.isoformat() if j.started_at else None,
            "finished_at": j.finished_at.isoformat() if j.finished_at else None,
        }


class LocalColabWorkerAgent:
    """
    Runs the exact Colab Worker polling/execution loop in a background thread against DatabaseManager.
    Used both for live interactive evaluation when a user clicks 'Connect Simulated Colab GPU Instance'
    in the dashboard and for automated end-to-end tests of the Colab remote execution protocol.
    """

    def __init__(self, db_manager: DatabaseManager, session_id: str, pair_token: str) -> None:
        self._db_mgr = db_manager
        self._session_id = session_id
        self._pair_token = pair_token
        self._mgr = ColabSessionManager()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self, gpu_name: str = "Tesla T4 (Colab Runtime)", gpu_memory_gb: float = 15.0) -> dict[str, Any]:
        hw = {
            "gpu_name": gpu_name,
            "gpu_memory_gb": gpu_memory_gb,
            "ram_gb": 12.7,
            "python_version": platform.python_version(),
            "runtime_env": "google_colab_bridge",
            "drive_mounted": True,
        }
        with self._db_mgr.session() as db:
            info = self._mgr.register_instance(db, self._session_id, self._pair_token, hw)

        self._thread = threading.Thread(target=self._loop, daemon=True, name=f"colab-worker-{self._session_id[:8]}")
        self._thread.start()
        return info

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                job = None
                with self._db_mgr.session() as db:
                    job = self._mgr.lease_next_job(db, self._session_id, self._pair_token)
                if job is not None:
                    self._execute_leased_job(job)
            except Exception:
                pass
            self._stop_event.wait(0.25)

    def _execute_leased_job(self, job: dict[str, Any]) -> None:
        from automl.mlops.ensemble import train_and_evaluate_full_suite

        payload = job.get("payload", {})
        logs: list[str] = []

        def _prog(pct: int, msg: str) -> None:
            logs.append(msg)
            try:
                with self._db_mgr.session() as db:
                    self._mgr.update_job_progress(db, self._session_id, self._pair_token, job["job_id"], pct, msg)
            except Exception:
                pass

        try:
            _prog(15, f"[Colab Runtime {self._session_id[:8]}] Executing AutoML + FLAML + Optuna + Stacking Ensemble")
            suite_result = train_and_evaluate_full_suite(
                dataset_path=payload["dataset_path"],
                target_column=payload.get("target_column"),
                problem_type=payload.get("problem_type"),
                time_budget_seconds=int(payload.get("time_budget_seconds", 12)),
                optuna_trials=int(payload.get("optuna_trials", 4)),
                enable_flaml=bool(payload.get("enable_flaml", True)),
                enable_optuna=bool(payload.get("enable_optuna", True)),
                enable_stacking=bool(payload.get("enable_stacking", True)),
                run_id=job.get("pipeline_run_id") or job["job_id"],
                progress_cb=_prog,
            )
            suite_result["executed_on"] = "google_colab_instance"
            suite_result["colab_session_id"] = self._session_id
            with self._db_mgr.session() as db:
                self._mgr.complete_job(
                    db,
                    self._session_id,
                    self._pair_token,
                    job["job_id"],
                    status="SUCCEEDED",
                    result=suite_result,
                    logs="\n".join(logs),
                )
        except Exception as exc:
            with self._db_mgr.session() as db:
                self._mgr.complete_job(
                    db,
                    self._session_id,
                    self._pair_token,
                    job["job_id"],
                    status="FAILED",
                    error_message=str(exc),
                    logs="\n".join(logs + [f"ERROR: {exc}"]),
                )


class ColabExecutionRuntime(ExecutionRuntime):
    """Capability OS ExecutionRuntime (`RuntimeType.COLAB`) dispatching jobs onto a connected Google Colab instance."""

    def __init__(self, db_manager: DatabaseManager | None = None) -> None:
        self._db_mgr = db_manager
        self._mgr = ColabSessionManager()

    def runtime_type(self) -> RuntimeType:
        return RuntimeType.COLAB

    def prepare(self, manifest: CapabilityManifest, context: ExecutionContext) -> PreparedEnvironment:
        return PreparedEnvironment(
            runtime_type=RuntimeType.COLAB,
            working_dir=context.working_dir or "/content/capability_os",
            artifact_dir=context.artifact_dir or "/content/drive/MyDrive/CapabilityOS_MLOps",
            image="google-colab-runtime",
        )

    def execute(self, request: ExecutionRequest, env: PreparedEnvironment) -> ExecutionResult:
        t0 = time.perf_counter()
        from infrastructure.database.session import get_db_manager

        db_mgr = self._db_mgr or get_db_manager()
        session_id = request.inputs.get("colab_session_id")
        with db_mgr.session() as db:
            sess = self._mgr.get_active_connected_session(db, request.tenant_id, session_id=session_id)
            if sess is None:
                return ExecutionResult(
                    execution_id=request.execution_id,
                    status=ExecutionStatus.FAILED,
                    error={"type": "ColabNotConnected", "message": "No connected Google Colab instance found for tenant"},
                )
            job = self._mgr.enqueue_job(
                db=db,
                tenant_id=request.tenant_id,
                colab_session_id=sess.id,
                job_type=request.capability_name,
                payload=request.inputs,
            )
            job_id = job.id

        deadline = time.monotonic() + float(request.timeout)
        while time.monotonic() < deadline:
            with db_mgr.session() as db:
                row = db.query(ColabJobORM).filter(ColabJobORM.id == job_id).first()
                if row and row.status == "SUCCEEDED":
                    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    return ExecutionResult(
                        execution_id=request.execution_id,
                        status=ExecutionStatus.SUCCEEDED,
                        output=row.result_json or {},
                        metrics={"duration_ms": elapsed_ms, "runtime": "colab", "colab_job_id": job_id},
                        logs=(row.logs_text or "").splitlines(),
                    )
                if row and row.status == "FAILED":
                    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    return ExecutionResult(
                        execution_id=request.execution_id,
                        status=ExecutionStatus.FAILED,
                        metrics={"duration_ms": elapsed_ms, "runtime": "colab", "colab_job_id": job_id},
                        logs=(row.logs_text or "").splitlines(),
                        error={"type": "ColabJobError", "message": row.error_message or "Remote Colab job failed"},
                    )
            time.sleep(0.25)

        return ExecutionResult(
            execution_id=request.execution_id,
            status=ExecutionStatus.TIMED_OUT,
            error={"type": "TimeoutError", "message": f"Colab job {job_id} timed out after {request.timeout}s"},
        )

    def terminate(self, execution_id: str) -> bool:
        return False


# Registry of live local Colab worker simulators keyed by session_id
_ACTIVE_SIMULATED_WORKERS: dict[str, LocalColabWorkerAgent] = {}


def start_simulated_colab_worker(
    db_manager: DatabaseManager,
    session_id: str,
    pair_token: str,
    gpu_name: str = "Tesla T4 (Colab GPU)",
    gpu_memory_gb: float = 15.0,
) -> dict[str, Any]:
    if session_id in _ACTIVE_SIMULATED_WORKERS:
        _ACTIVE_SIMULATED_WORKERS[session_id].stop()
    worker = LocalColabWorkerAgent(db_manager=db_manager, session_id=session_id, pair_token=pair_token)
    info = worker.start(gpu_name=gpu_name, gpu_memory_gb=gpu_memory_gb)
    _ACTIVE_SIMULATED_WORKERS[session_id] = worker
    return info


def stop_simulated_colab_worker(session_id: str) -> None:
    worker = _ACTIVE_SIMULATED_WORKERS.pop(session_id, None)
    if worker:
        worker.stop()
