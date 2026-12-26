"""
End-to-End 12-Stage Fully Autonomous MLOps Pipeline Orchestrator (LangGraph StateGraph).

Supports executing the complete ML engineering & training lifecycle on:
  1. `colab_remote`   — Live paired Google Colab GPU/CPU instance (user logged in with Google)
  2. `colab_notebook` — Compiled self-contained 12-stage .ipynb synced to user's Google Drive / Colab
  3. `local`          — Local isolated sandbox compute runtime
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph
from sqlalchemy.orm import Session

from automl.capabilities_pack import register_builtin_automl_capabilities
from automl.ingestion.loader import dataset_fingerprint, duckdb_dataset_summary, load_dataframe
from automl.mlops.ensemble import train_and_evaluate_full_suite
from automl.mlops.governance import (
    CanaryRolloutRouter,
    ChampionChallengerManager,
    FeatureStoreService,
    ModelQualityGate,
)
from automl.profiling.profiler import assess_information_sufficiency, profile_dataset
from automl.validation.validator import validate_dataset_with_pandera
from core.config.settings import get_settings
from core.domain.models import ActorContext, ActorRole, ExecutionStatus
from infrastructure.database.models import AutoMLRunORM, ColabJobORM, MLOpsPipelineRunORM
from infrastructure.database.session import DatabaseManager
from integrations.colab.drive_sync import GoogleDriveSyncClient
from integrations.colab.notebook_builder import build_autonomous_mlops_pipeline_notebook
from integrations.colab.session_manager import ColabSessionManager
from modules.execution.service import ExecutionManager
from modules.memory.service import MemoryService
from modules.security.google_oauth import GoogleOAuthService
from modules.security.service import AuditService


class MLOpsState(TypedDict, total=False):
    pipeline_run_id: str
    dataset_path: str
    target_column: str | None
    requested_problem_type: str | None
    execution_target: str
    colab_session_id: str | None
    rollout_strategy: str
    canary_weight: float
    time_budget_seconds: int
    optuna_trials: int
    enable_flaml: bool
    enable_optuna: bool
    enable_stacking: bool
    auto_deploy: bool
    triggered_by: str

    dataset_sha256: str
    ingestion: dict[str, Any]
    profile: dict[str, Any]
    sufficiency: dict[str, Any]
    validation: dict[str, Any]
    feature_set: dict[str, Any]
    notebook_path: str | None
    colab_launch_url: str | None
    drive_sync: dict[str, Any]
    colab_job_id: str | None
    suite_result: dict[str, Any]
    quality_gate: dict[str, Any]
    champion_comparison: dict[str, Any]
    automl_run_id: str | None
    deployment: dict[str, Any]
    status: str
    current_stage: str
    stages: list[dict[str, Any]]
    error_message: str | None


def _record_stage(state: MLOpsState, name: str, status: str, summary: str, details: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    stages = list(state.get("stages", []))
    stages.append(
        {
            "order": len(stages) + 1,
            "stage": name,
            "status": status,
            "summary": summary,
            "details": details or {},
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    )
    return stages


class AutonomousMLOpsPipeline:
    """Full 12-stage autonomous MLOps orchestrator leveraging user Google Colab instances."""

    def __init__(self, db_manager: DatabaseManager | None = None) -> None:
        self._db_mgr = db_manager
        self._colab = ColabSessionManager()
        self._oauth = GoogleOAuthService()
        self._drive = GoogleDriveSyncClient()
        self._feature_store = FeatureStoreService()
        self._quality_gate = ModelQualityGate()
        self._champ_mgr = ChampionChallengerManager()
        self._canary = CanaryRolloutRouter()
        self._exec_mgr = ExecutionManager()
        self._memory = MemoryService()
        self._audit = AuditService()

    def create_queued_run(
        self,
        db: Session,
        actor: ActorContext,
        dataset_path: str,
        target_column: str | None = None,
        problem_type: str | None = None,
        execution_target: str = "colab_remote",
        colab_session_id: str | None = None,
        rollout_strategy: str = "canary",
        triggered_by: str = "manual",
    ) -> dict[str, Any]:
        """Create a QUEUED MLOpsPipelineRunORM immediately for non-blocking background execution."""
        register_builtin_automl_capabilities(db, actor)
        row = MLOpsPipelineRunORM(
            tenant_id=actor.tenant_id,
            project_id=actor.project_id,
            colab_session_id=colab_session_id,
            dataset_name=Path(dataset_path).name,
            dataset_uri=str(Path(dataset_path).resolve()),
            target_column=target_column,
            problem_type=problem_type,
            execution_target=execution_target,
            rollout_strategy=rollout_strategy,
            triggered_by=triggered_by,
            status="QUEUED",
            current_stage="queued_for_execution",
            stages_json=[],
        )
        db.add(row)
        db.flush()
        return self.serialize_run(row)

    def run_in_background_thread(
        self,
        actor: ActorContext,
        run_id: str,
        dataset_path: str,
        target_column: str | None = None,
        problem_type: str | None = None,
        execution_target: str = "colab_remote",
        colab_session_id: str | None = None,
        rollout_strategy: str = "canary",
        canary_weight: float = 0.20,
        time_budget_seconds: int = 12,
        optuna_trials: int = 5,
        enable_flaml: bool = True,
        enable_optuna: bool = True,
        enable_stacking: bool = True,
        auto_deploy: bool = True,
        triggered_by: str = "manual",
    ) -> None:
        """Spawn a background daemon thread executing the 12-stage pipeline with live DB/SSE progress."""
        import threading

        assert self._db_mgr is not None, "DatabaseManager required for background execution"

        def _worker():
            with self._db_mgr.session() as bg_db:
                try:
                    self.run(
                        db=bg_db,
                        actor=actor,
                        dataset_path=dataset_path,
                        target_column=target_column,
                        problem_type=problem_type,
                        execution_target=execution_target,
                        colab_session_id=colab_session_id,
                        rollout_strategy=rollout_strategy,
                        canary_weight=canary_weight,
                        time_budget_seconds=time_budget_seconds,
                        optuna_trials=optuna_trials,
                        enable_flaml=enable_flaml,
                        enable_optuna=enable_optuna,
                        enable_stacking=enable_stacking,
                        auto_deploy=auto_deploy,
                        triggered_by=triggered_by,
                        existing_run_id=run_id,
                    )
                except Exception:
                    # Error status is already recorded on MLOpsPipelineRunORM inside run()
                    pass

        t = threading.Thread(target=_worker, daemon=True, name=f"mlops-bg-{run_id[:8]}")
        t.start()

    def run(
        self,
        db: Session,
        actor: ActorContext,
        dataset_path: str,
        target_column: str | None = None,
        problem_type: str | None = None,
        execution_target: str = "colab_remote",
        colab_session_id: str | None = None,
        rollout_strategy: str = "canary",
        canary_weight: float = 0.20,
        time_budget_seconds: int = 12,
        optuna_trials: int = 5,
        enable_flaml: bool = True,
        enable_optuna: bool = True,
        enable_stacking: bool = True,
        auto_deploy: bool = True,
        triggered_by: str = "manual",
        existing_run_id: str | None = None,
    ) -> dict[str, Any]:
        register_builtin_automl_capabilities(db, actor)

        row: MLOpsPipelineRunORM | None = None
        if existing_run_id:
            row = db.query(MLOpsPipelineRunORM).filter(MLOpsPipelineRunORM.id == existing_run_id).first()
        if row is None:
            row = MLOpsPipelineRunORM(
                tenant_id=actor.tenant_id,
                project_id=actor.project_id,
                colab_session_id=colab_session_id,
                dataset_name=Path(dataset_path).name,
                dataset_uri=str(Path(dataset_path).resolve()),
                target_column=target_column,
                problem_type=problem_type,
                execution_target=execution_target,
                rollout_strategy=rollout_strategy,
                triggered_by=triggered_by,
                status="RUNNING",
                current_stage="data_contract_and_versioning",
            )
            db.add(row)
        else:
            row.status = "RUNNING"
            row.current_stage = "data_contract_and_versioning"
        db.commit()

        graph = self._build_graph(db, actor, run_row_id=row.id)
        initial: MLOpsState = {
            "pipeline_run_id": row.id,
            "dataset_path": str(Path(dataset_path).resolve()),
            "target_column": target_column,
            "requested_problem_type": problem_type,
            "execution_target": execution_target,
            "colab_session_id": colab_session_id,
            "rollout_strategy": rollout_strategy,
            "canary_weight": canary_weight,
            "time_budget_seconds": time_budget_seconds,
            "optuna_trials": optuna_trials,
            "enable_flaml": enable_flaml,
            "enable_optuna": enable_optuna,
            "enable_stacking": enable_stacking,
            "auto_deploy": auto_deploy,
            "triggered_by": triggered_by,
            "stages": [],
            "status": "RUNNING",
        }

        try:
            final = graph.invoke(initial)
        except Exception as exc:
            row = db.query(MLOpsPipelineRunORM).filter(MLOpsPipelineRunORM.id == row.id).first() or row
            row.status = "FAILED"
            row.error_message = str(exc)
            row.finished_at = datetime.now(timezone.utc)
            db.commit()
            raise

        row = db.query(MLOpsPipelineRunORM).filter(MLOpsPipelineRunORM.id == row.id).first() or row
        profile = final.get("profile", {})
        row.target_column = profile.get("target_column") or target_column
        row.problem_type = profile.get("problem_type") or problem_type
        row.status = final.get("status", "COMPLETED")
        row.current_stage = final.get("current_stage", "completed")
        row.stages_json = final.get("stages", [])
        row.automl_run_id = final.get("automl_run_id")
        row.colab_session_id = final.get("colab_session_id") or colab_session_id
        row.colab_job_id = final.get("colab_job_id")
        row.feature_set_id = (final.get("feature_set") or {}).get("id")
        row.ensemble_json = (final.get("suite_result") or {}).get("ensemble", {})
        row.quality_gate_json = final.get("quality_gate", {})
        row.champion_comparison_json = final.get("champion_comparison", {})
        row.deployment_json = final.get("deployment", {})
        row.notebook_path = final.get("notebook_path")
        row.colab_launch_url = final.get("colab_launch_url")
        row.drive_sync_json = final.get("drive_sync", {})
        row.error_message = final.get("error_message")
        row.finished_at = datetime.now(timezone.utc)
        db.commit()

        self._audit.record(
            db,
            actor,
            action="mlops.pipeline_finished",
            resource_type="mlops_pipeline_run",
            resource_id=row.id,
            outcome=row.status.lower(),
            details={
                "execution_target": row.execution_target,
                "rollout_strategy": row.rollout_strategy,
                "status": row.status,
                "colab_session_id": row.colab_session_id,
            },
        )
        return self.serialize_run(row)

    def _build_graph(self, db: Session, actor: ActorContext, run_row_id: str):
        def _checkpoint(current_stage: str, stages: list[dict[str, Any]], **extras: Any) -> None:
            """Flush and commit live stage progress immediately so SSE streams observe updates in real time."""
            r = db.query(MLOpsPipelineRunORM).filter(MLOpsPipelineRunORM.id == run_row_id).first()
            if r is not None:
                r.current_stage = current_stage
                r.stages_json = list(stages)
                for k, v in extras.items():
                    if hasattr(r, k) and v is not None:
                        setattr(r, k, v)
                db.commit()

        def s1_data_contract(state: MLOpsState) -> MLOpsState:
            sha = dataset_fingerprint(state["dataset_path"])
            summary = duckdb_dataset_summary(state["dataset_path"])
            stages = _record_stage(
                state,
                "1_data_contract_and_versioning",
                "PASSED",
                f"Fingerprinted {Path(state['dataset_path']).name} ({summary['row_count']} rows, SHA-256={sha[:12]}).",
                {"sha256": sha, **summary},
            )
            _checkpoint("2_profile_and_sufficiency", stages)
            return {
                "dataset_sha256": sha,
                "ingestion": summary,
                "current_stage": "2_profile_and_sufficiency",
                "stages": stages,
            }

        def s2_profile_and_validate(state: MLOpsState) -> MLOpsState:
            df = load_dataframe(state["dataset_path"])
            profile = profile_dataset(
                df,
                target_column=state.get("target_column"),
                requested_problem_type=state.get("requested_problem_type"),
            )
            sufficiency = assess_information_sufficiency(df, profile)
            validation = validate_dataset_with_pandera(df, target_column=profile.get("target_column"))

            stages = _record_stage(
                state,
                "2_profile_and_sufficiency_gate",
                "PASSED" if sufficiency["sufficient"] else "REJECTED",
                f"Problem={profile['problem_type']}, Target={profile.get('target_column')}, Signal={sufficiency['signal_score']}.",
                {"sufficient": sufficiency["sufficient"], "quality_issues": len(profile.get("quality_issues", []))},
            )
            stages = _record_stage(
                {"stages": stages},
                "3_pandera_data_validation",
                "PASSED" if validation["passed"] else "WARN",
                f"Pandera validated {validation['row_count']} rows / {validation['column_count']} cols.",
                {"passed": validation["passed"], "warnings": validation["warnings"]},
            )
            _checkpoint(
                "4_colab_notebook_and_feature_store",
                stages,
                target_column=profile.get("target_column"),
                problem_type=profile.get("problem_type"),
            )
            return {
                "profile": profile,
                "sufficiency": sufficiency,
                "validation": validation,
                "current_stage": "4_colab_notebook_and_feature_store",
                "stages": stages,
            }

        def route_sufficiency(state: MLOpsState) -> str:
            return "abort_insufficient" if not state["sufficiency"].get("sufficient", False) else "compile_colab_notebook"

        def s_abort_insufficient(state: MLOpsState) -> MLOpsState:
            msg = "; ".join(state["sufficiency"].get("reasons", ["Dataset lacks learnable signal"]))
            return {"status": "REJECTED_INSUFFICIENT_DATA", "current_stage": "halted_sufficiency", "error_message": msg}

        def s4_compile_colab_notebook(state: MLOpsState) -> MLOpsState:
            settings = get_settings()
            gsess = self._oauth.get_active_session(db, actor.tenant_id)
            user_email = gsess.email if gsess else f"{actor.actor_id}@google-colab.user"

            nb_path, _nb = build_autonomous_mlops_pipeline_notebook(
                pipeline_run_id=state["pipeline_run_id"],
                dataset_name=Path(state["dataset_path"]).name,
                target_column=state["profile"].get("target_column"),
                problem_type=state["profile"]["problem_type"],
                control_plane_url=settings.public_control_plane_url,
                time_budget_seconds=state["time_budget_seconds"],
                optuna_trials=state["optuna_trials"],
                user_email=user_email,
            )

            access_token = None
            folder_id = None
            if gsess and gsess.encrypted_tokens:
                tokens = self._oauth.decrypt_tokens(gsess)
                access_token = tokens.get("access_token")
                folder_id = gsess.drive_folder_id

            drive_sync = self._drive.sync_notebook_for_colab(nb_path, access_token=access_token, folder_id=folder_id)
            stages = _record_stage(
                state,
                "4_colab_notebook_compilation_and_drive_sync",
                "PASSED",
                f"Compiled executable Colab .ipynb ({Path(nb_path).name}); Drive sync mode={drive_sync.get('mode')}.",
                {"notebook_path": nb_path, "colab_url": drive_sync.get("colab_url"), "mode": drive_sync.get("mode")},
            )
            _checkpoint(
                "5_compute_dispatch",
                stages,
                notebook_path=nb_path,
                colab_launch_url=drive_sync.get("colab_url"),
                drive_sync_json=drive_sync,
            )
            return {
                "notebook_path": nb_path,
                "colab_launch_url": drive_sync.get("colab_url"),
                "drive_sync": drive_sync,
                "current_stage": "5_compute_dispatch",
                "stages": stages,
            }

        def route_execution_target(state: MLOpsState) -> str:
            if state["execution_target"] == "colab_notebook":
                return "export_colab_only"
            return "dispatch_compute"

        def s_export_colab_only(state: MLOpsState) -> MLOpsState:
            stages = _record_stage(
                state,
                "5_colab_notebook_ready",
                "WAITING_USER_COLAB",
                "Notebook compiled and ready to execute in user's Google Colab instance.",
                {"colab_url": state.get("colab_launch_url"), "notebook_path": state.get("notebook_path")},
            )
            return {"status": "READY_IN_COLAB", "current_stage": "ready_in_colab", "stages": stages}

        def s5_dispatch_compute(state: MLOpsState) -> MLOpsState:
            target = state["execution_target"]
            colab_job_id: str | None = None
            chosen_session_id = state.get("colab_session_id")
            suite_result: dict[str, Any] | None = None
            executed_where = "local_isolated_runtime"

            if target == "colab_remote":
                sess = self._colab.get_active_connected_session(db, actor.tenant_id, session_id=chosen_session_id)
                if sess is not None and self._db_mgr is not None:
                    chosen_session_id = sess.id
                    job_payload = {
                        "dataset_path": state["dataset_path"],
                        "target_column": state["profile"].get("target_column"),
                        "problem_type": state["profile"]["problem_type"],
                        "time_budget_seconds": state["time_budget_seconds"],
                        "optuna_trials": state["optuna_trials"],
                        "enable_flaml": state["enable_flaml"],
                        "enable_optuna": state["enable_optuna"],
                        "enable_stacking": state["enable_stacking"],
                    }
                    job = self._colab.enqueue_job(
                        db=db,
                        tenant_id=actor.tenant_id,
                        colab_session_id=sess.id,
                        job_type="mlops_autonomous_suite",
                        payload=job_payload,
                        pipeline_run_id=state["pipeline_run_id"],
                    )
                    colab_job_id = job.id
                    # Persist colab_job_id immediately so SSE streams live Colab % & logs!
                    _checkpoint(
                        "6_running_on_google_colab",
                        state["stages"],
                        colab_session_id=sess.id,
                        colab_job_id=colab_job_id,
                    )

                    # Poll for user's Colab instance to finish the job
                    deadline = time.monotonic() + max(90.0, float(state["time_budget_seconds"]) * 8.0)
                    while time.monotonic() < deadline:
                        with self._db_mgr.session() as poll_db:
                            jrow = poll_db.query(ColabJobORM).filter(ColabJobORM.id == colab_job_id).first()
                            if jrow and jrow.status == "SUCCEEDED" and jrow.result_json:
                                suite_result = jrow.result_json
                                executed_where = f"google_colab_instance ({sess.gpu_name})"
                                break
                            if jrow and jrow.status == "FAILED":
                                raise RuntimeError(f"Colab remote job failed: {jrow.error_message}")
                        time.sleep(0.25)

                    if suite_result is None:
                        raise RuntimeError("Timed out waiting for remote Google Colab instance to complete job")

            if suite_result is None:
                suite_result = train_and_evaluate_full_suite(
                    dataset_path=state["dataset_path"],
                    target_column=state["profile"].get("target_column"),
                    problem_type=state["profile"]["problem_type"],
                    time_budget_seconds=state["time_budget_seconds"],
                    optuna_trials=state["optuna_trials"],
                    enable_flaml=state["enable_flaml"],
                    enable_optuna=state["enable_optuna"],
                    enable_stacking=state["enable_stacking"],
                    run_id=state["pipeline_run_id"],
                )

            # Register engineered feature set in Feature Store
            best = suite_result["best_model"]
            fs = self._feature_store.register_feature_set(
                db=db,
                tenant_id=actor.tenant_id,
                name=f"{Path(state['dataset_path']).stem}_features",
                dataset_sha256=state["dataset_sha256"],
                feature_schema=best.get("feature_schema", {}),
            )

            # Record corresponding AutoMLRunORM for full unified lineage with ModelServingService
            automl_row = AutoMLRunORM(
                tenant_id=actor.tenant_id,
                project_id=actor.project_id,
                dataset_name=Path(state["dataset_path"]).name,
                dataset_uri=state["dataset_path"],
                target_column=state["profile"].get("target_column"),
                problem_type=state["profile"]["problem_type"],
                status="COMPLETED",
                profile_json=state["profile"],
                sufficiency_json=state["sufficiency"],
                validation_json=state["validation"],
                leaderboard_json=suite_result["leaderboard"],
                best_model_json=best,
                explainability_json=suite_result["explainability"],
                mlflow_experiment_id=suite_result["mlflow"].get("experiment_id"),
                mlflow_run_id=suite_result["mlflow"].get("run_id"),
                dvc_manifest_path=suite_result["dvc"].get("dvc_yaml_path"),
                finished_at=datetime.now(timezone.utc),
            )
            db.add(automl_row)
            db.flush()

            stages = _record_stage(
                state,
                "5_feature_store_registration",
                "PASSED",
                f"Registered FeatureSet '{fs['name']}@{fs['version']}' ({len(fs['engineered_features'])} engineered features).",
                {"feature_set_id": fs["id"], "version": fs["version"]},
            )
            stages = _record_stage(
                {"stages": stages},
                "6_compute_training_hpo_and_stacking",
                "PASSED",
                f"Executed on {executed_where}. Trained {len(suite_result['leaderboard'])} models incl. FLAML, Optuna & Stacking Ensemble. Winner={best['model_family']} (Holdout={best['holdout_metrics']['primary_score']}).",
                {
                    "executed_on": executed_where,
                    "colab_job_id": colab_job_id,
                    "winner": best["model_family"],
                    "holdout_score": best["holdout_metrics"]["primary_score"],
                },
            )
            _checkpoint("7_quality_gate_and_champion_eval", stages, feature_set_id=fs["id"], automl_run_id=automl_row.id)
            return {
                "colab_session_id": chosen_session_id,
                "colab_job_id": colab_job_id,
                "feature_set": fs,
                "suite_result": suite_result,
                "automl_run_id": automl_row.id,
                "current_stage": "7_quality_gate_and_champion_eval",
                "stages": stages,
            }

        def s7_quality_and_champion(state: MLOpsState) -> MLOpsState:
            suite = state["suite_result"]
            best = suite["best_model"]
            qg = self._quality_gate.evaluate(
                best_model=best,
                explainability=suite["explainability"],
                dvc_info=suite["dvc"],
                mlflow_info=suite["mlflow"],
            )
            champ_cmp = self._champ_mgr.compare(
                db=db,
                tenant_id=actor.tenant_id,
                dataset_stem=Path(state["dataset_path"]).stem,
                problem_type=state["profile"]["problem_type"],
                challenger_score=float(best["holdout_metrics"]["primary_score"]),
            )
            stages = _record_stage(
                state,
                "7_model_quality_gate",
                "PASSED" if qg["passed"] else "FAILED",
                qg["summary"],
                qg,
            )
            stages = _record_stage(
                {"stages": stages},
                "8_champion_vs_challenger",
                "PASSED",
                f"Decision={champ_cmp['decision']}: {champ_cmp['reason']}",
                champ_cmp,
            )
            _checkpoint("9_governed_canary_rollout", stages, quality_gate_json=qg, champion_comparison_json=champ_cmp)
            return {
                "quality_gate": qg,
                "champion_comparison": champ_cmp,
                "current_stage": "9_governed_canary_rollout",
                "stages": stages,
            }

        def s9_rollout_and_finalize(state: MLOpsState) -> MLOpsState:
            qg = state["quality_gate"]
            cmp_res = state["champion_comparison"]
            best = state["suite_result"]["best_model"]
            stages = list(state["stages"])

            if not qg["passed"]:
                stages = _record_stage(
                    {"stages": stages},
                    "9_governed_canary_rollout",
                    "BLOCKED",
                    "Blocked rollout because Model Quality Gate did not pass.",
                    {"failed_checks": qg["failed_checks"]},
                )
                return {
                    "status": "QUALITY_GATE_FAILED",
                    "current_stage": "quality_gate_failed",
                    "stages": stages,
                    "deployment": {"deployed": False, "reason": qg["summary"]},
                }

            if cmp_res["decision"] == "KEEP_CHAMPION":
                stages = _record_stage(
                    {"stages": stages},
                    "9_governed_canary_rollout",
                    "SKIPPED",
                    cmp_res["reason"],
                    cmp_res,
                )
                return {
                    "status": "CHAMPION_RETAINED",
                    "current_stage": "champion_retained",
                    "stages": stages,
                    "deployment": {"deployed": False, "reason": cmp_res["reason"]},
                }

            deployment: dict[str, Any] = {"deployed": False}
            final_status = "COMPLETED"

            if state.get("auto_deploy", True):
                # Enforce Capability OS human approval policy gate for non-admin/non-approver roles
                if actor.actor_role not in (ActorRole.ADMIN, ActorRole.APPROVER):
                    gate = self._exec_mgr.execute_capability(
                        db=db,
                        actor=actor,
                        capability_id_or_name="automl_deploy_production_gate",
                        inputs={"automl_run_id": state["automl_run_id"]},
                    )
                    if gate["status"] == ExecutionStatus.WAITING_APPROVAL.value:
                        deployment = {
                            "deployed": False,
                            "status": "AWAITING_APPROVAL",
                            "approval_id": gate.get("approval_id"),
                            "execution_id": gate["execution_id"],
                        }
                        final_status = "AWAITING_APPROVAL"
                        stages = _record_stage(
                            {"stages": stages},
                            "9_governed_canary_rollout",
                            "WAITING_APPROVAL",
                            f"Paused at Human Approval Gate ({gate.get('approval_id')}) before Canary rollout.",
                            deployment,
                        )
                        return {
                            "status": final_status,
                            "current_stage": "awaiting_approval",
                            "deployment": deployment,
                            "stages": stages,
                        }

                strategy = state["rollout_strategy"]
                if cmp_res["decision"] == "SHADOW_EVAL":
                    strategy = "shadow"
                model_name = f"{Path(state['dataset_path']).stem}_{best['model_family']}"
                deployed = self._canary.deploy_with_strategy(
                    db=db,
                    actor=actor,
                    automl_run_id=state["automl_run_id"],
                    model_name=model_name,
                    strategy=strategy,
                    champion_model_id=cmp_res.get("champion_model_id"),
                    canary_weight=state.get("canary_weight", 0.20),
                )
                deployment = {"deployed": True, **deployed}
                final_status = "DEPLOYED"
                stages = _record_stage(
                    {"stages": stages},
                    "9_governed_canary_rollout",
                    "PASSED",
                    f"Deployed '{deployed['name']}' as stage='{deployed['stage']}' (traffic_weight={deployed['traffic_weight']}) at {deployed['endpoint_path']}.",
                    {"model_id": deployed["id"], "stage": deployed["stage"], "traffic_weight": deployed["traffic_weight"]},
                )
                stages = _record_stage(
                    {"stages": stages},
                    "10_drift_monitoring_and_self_healing_armed",
                    "PASSED",
                    "Evidently drift baseline armed for continuous monitoring & autonomous Colab self-healing retraining.",
                    {"model_id": deployed["id"]},
                )

            # Save learned strategy to Agent Knowledge Memory
            self._memory.save_knowledge(
                db,
                tenant_id=actor.tenant_id,
                key=f"mlops_pipeline:{state['profile']['problem_type']}:{Path(state['dataset_path']).stem}",
                summary=(
                    f"MLOps {state['execution_target']} winner: {best['model_family']} "
                    f"(Holdout={best['holdout_metrics']['primary_score']}, QualityGate=PASSED)"
                ),
                payload={
                    "execution_target": state["execution_target"],
                    "model_family": best["model_family"],
                    "holdout_metrics": best["holdout_metrics"],
                    "rollout_strategy": state["rollout_strategy"],
                },
            )
            return {
                "status": final_status,
                "current_stage": "completed",
                "deployment": deployment,
                "stages": stages,
            }

        builder = StateGraph(MLOpsState)
        builder.add_node("data_contract", s1_data_contract)
        builder.add_node("profile_and_validate", s2_profile_and_validate)
        builder.add_node("abort_insufficient", s_abort_insufficient)
        builder.add_node("compile_colab_notebook", s4_compile_colab_notebook)
        builder.add_node("export_colab_only", s_export_colab_only)
        builder.add_node("dispatch_compute", s5_dispatch_compute)
        builder.add_node("quality_and_champion", s7_quality_and_champion)
        builder.add_node("rollout_and_finalize", s9_rollout_and_finalize)

        builder.add_edge(START, "data_contract")
        builder.add_edge("data_contract", "profile_and_validate")
        builder.add_conditional_edges(
            "profile_and_validate",
            route_sufficiency,
            {
                "abort_insufficient": "abort_insufficient",
                "compile_colab_notebook": "compile_colab_notebook",
            },
        )
        builder.add_edge("abort_insufficient", END)
        builder.add_conditional_edges(
            "compile_colab_notebook",
            route_execution_target,
            {
                "export_colab_only": "export_colab_only",
                "dispatch_compute": "dispatch_compute",
            },
        )
        builder.add_edge("export_colab_only", END)
        builder.add_edge("dispatch_compute", "quality_and_champion")
        builder.add_edge("quality_and_champion", "rollout_and_finalize")
        builder.add_edge("rollout_and_finalize", END)
        return builder.compile()

    def list_runs(self, db: Session, tenant_id: str, limit: int = 40) -> list[dict[str, Any]]:
        rows = (
            db.query(MLOpsPipelineRunORM)
            .filter(MLOpsPipelineRunORM.tenant_id == tenant_id)
            .order_by(MLOpsPipelineRunORM.created_at.desc())
            .limit(limit)
            .all()
        )
        return [self.serialize_run(r) for r in rows]

    def get_run(self, db: Session, tenant_id: str, run_id: str) -> dict[str, Any] | None:
        row = (
            db.query(MLOpsPipelineRunORM)
            .filter(MLOpsPipelineRunORM.id == run_id, MLOpsPipelineRunORM.tenant_id == tenant_id)
            .first()
        )
        return self.serialize_run(row) if row else None

    @staticmethod
    def serialize_run(row: MLOpsPipelineRunORM) -> dict[str, Any]:
        return {
            "id": row.id,
            "tenant_id": row.tenant_id,
            "automl_run_id": row.automl_run_id,
            "colab_session_id": row.colab_session_id,
            "colab_job_id": row.colab_job_id,
            "dataset_name": row.dataset_name,
            "dataset_uri": row.dataset_uri,
            "target_column": row.target_column,
            "problem_type": row.problem_type,
            "execution_target": row.execution_target,
            "rollout_strategy": row.rollout_strategy,
            "triggered_by": row.triggered_by,
            "status": row.status,
            "current_stage": row.current_stage,
            "stages": row.stages_json,
            "feature_set_id": row.feature_set_id,
            "ensemble": row.ensemble_json,
            "quality_gate": row.quality_gate_json,
            "champion_comparison": row.champion_comparison_json,
            "deployment": row.deployment_json,
            "notebook_path": row.notebook_path,
            "colab_launch_url": row.colab_launch_url,
            "drive_sync": row.drive_sync_json,
            "error_message": row.error_message,
            "created_at": row.created_at.isoformat() if row.created_at else None,
            "finished_at": row.finished_at.isoformat() if row.finished_at else None,
        }
