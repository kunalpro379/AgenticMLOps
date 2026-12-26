"""
Autonomous LangGraph AutoML Orchestrator Agent.

Operates strictly through Capability OS dynamic deferred discovery and governed execution:
  Discover -> Ingest & Profile -> Sufficiency Gate -> Pandera Validate -> Baseline CV Models ->
  Diagnose Weaknesses -> Feature Engineering & FLAML AutoML -> Optuna Pruned HPO ->
  Convergence Check -> Untouched Holdout Test + SHAP + MLflow/DVC -> Governed Approval & Deploy.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph
from sqlalchemy.orm import Session

from automl.capabilities_pack import register_builtin_automl_capabilities
from automl.deployment.serving import ModelServingService
from automl.orchestration.prefect_adapter import run_stage_with_prefect_semantics
from core.config.settings import get_settings
from core.domain.models import ActorContext, ExecutionStatus, ProblemType
from infrastructure.database.models import AutoMLRunORM
from integrations.external.sdk import CapabilityOSClient
from integrations.langgraph.bridge import LangGraphDeferredToolkit
from modules.memory.service import MemoryService
from modules.security.service import AuditService


class AutoMLAgentState(TypedDict, total=False):
    run_id: str
    dataset_path: str
    target_column: str | None
    requested_problem_type: str | None
    time_budget_seconds: int
    optuna_trials: int
    enable_flaml: bool
    enable_optuna: bool
    auto_deploy: bool
    use_prefect: bool

    # Discovered capability handles (deferred dynamic acquisition)
    discovered_capabilities: dict[str, str]

    # Intermediate ML artifacts & metrics
    ingestion: dict[str, Any]
    profile: dict[str, Any]
    sufficiency: dict[str, Any]
    validation: dict[str, Any]
    leaderboard: list[dict[str, Any]]
    diagnosis: dict[str, Any]
    best_candidate: dict[str, Any]
    holdout_metrics: dict[str, Any]
    explainability: dict[str, Any]
    dvc_info: dict[str, Any]
    mlflow_info: dict[str, Any]
    deployment: dict[str, Any]
    approval_id: str | None
    status: str
    error_message: str | None
    trace: list[dict[str, Any]]


def _trace_step(state: AutoMLAgentState, stage: str, decision: str, details: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    entries = list(state.get("trace", []))
    entries.append(
        {
            "step": len(entries) + 1,
            "stage": stage,
            "decision": decision,
            "details": details or {},
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    )
    return entries


class AutonomousAutoMLAgent:
    """Enterprise LangGraph AutoML Orchestrator built on top of Capability OS."""

    def __init__(self) -> None:
        self._memory = MemoryService()
        self._audit = AuditService()
        self._serving = ModelServingService()

    def run(
        self,
        db: Session,
        actor: ActorContext,
        dataset_path: str,
        target_column: str | None = None,
        problem_type: str | None = None,
        time_budget_seconds: int | None = None,
        optuna_trials: int | None = None,
        enable_flaml: bool = True,
        enable_optuna: bool = True,
        auto_deploy: bool = False,
        use_prefect: bool = False,
    ) -> dict[str, Any]:
        settings = get_settings()
        # Ensure built-in AutoML capabilities are registered in this tenant's registry
        register_builtin_automl_capabilities(db, actor)

        run_row = AutoMLRunORM(
            tenant_id=actor.tenant_id,
            project_id=actor.project_id,
            dataset_name=Path(dataset_path).name,
            dataset_uri=str(Path(dataset_path).resolve()),
            target_column=target_column,
            problem_type=problem_type,
            status="RUNNING",
            config_json={
                "time_budget_seconds": time_budget_seconds or settings.automl_default_time_budget,
                "optuna_trials": optuna_trials or settings.automl_default_optuna_trials,
                "enable_flaml": enable_flaml,
                "enable_optuna": enable_optuna,
                "auto_deploy": auto_deploy,
            },
        )
        db.add(run_row)
        db.flush()

        client = CapabilityOSClient(actor=actor, db=db)
        toolkit = LangGraphDeferredToolkit(client)

        graph = self._build_graph(db, actor, toolkit)
        initial_state: AutoMLAgentState = {
            "run_id": run_row.id,
            "dataset_path": str(Path(dataset_path).resolve()),
            "target_column": target_column,
            "requested_problem_type": problem_type,
            "time_budget_seconds": time_budget_seconds or settings.automl_default_time_budget,
            "optuna_trials": optuna_trials or settings.automl_default_optuna_trials,
            "enable_flaml": enable_flaml,
            "enable_optuna": enable_optuna,
            "auto_deploy": auto_deploy,
            "use_prefect": use_prefect,
            "discovered_capabilities": {},
            "leaderboard": [],
            "trace": [],
            "status": "RUNNING",
        }

        try:
            final_state = graph.invoke(initial_state)
        except Exception as exc:
            run_row.status = "FAILED"
            run_row.error_message = str(exc)
            run_row.finished_at = datetime.now(timezone.utc)
            db.flush()
            raise

        # Persist complete run report
        profile = final_state.get("profile", {})
        run_row.target_column = profile.get("target_column") or target_column
        run_row.problem_type = profile.get("problem_type") or problem_type
        run_row.status = final_state.get("status", "COMPLETED")
        run_row.profile_json = profile
        run_row.sufficiency_json = final_state.get("sufficiency", {})
        run_row.validation_json = final_state.get("validation", {})
        run_row.leaderboard_json = final_state.get("leaderboard", [])
        run_row.best_model_json = {
            **(final_state.get("best_candidate", {})),
            "holdout_metrics": final_state.get("holdout_metrics", {}),
            "deployment": final_state.get("deployment", {}),
        }
        run_row.explainability_json = final_state.get("explainability", {})
        mlf = final_state.get("mlflow_info", {})
        run_row.mlflow_experiment_id = mlf.get("experiment_id")
        run_row.mlflow_run_id = mlf.get("run_id")
        dvc = final_state.get("dvc_info", {})
        run_row.dvc_manifest_path = dvc.get("dvc_yaml_path")
        run_row.agent_trace_json = final_state.get("trace", [])
        run_row.approval_id = final_state.get("approval_id")
        run_row.error_message = final_state.get("error_message")
        run_row.finished_at = datetime.now(timezone.utc)
        db.flush()

        # Store successful autonomous strategy into Agent Knowledge Memory
        if run_row.status in ("COMPLETED", "DEPLOYED", "AWAITING_APPROVAL"):
            best = final_state.get("best_candidate", {})
            self._memory.save_knowledge(
                db,
                tenant_id=actor.tenant_id,
                key=f"automl_strategy:{run_row.problem_type}:{Path(dataset_path).stem}",
                summary=(
                    f"Best strategy for {run_row.problem_type} ({Path(dataset_path).name}): "
                    f"{best.get('model_family')} (CV={best.get('cv_primary_score')})"
                ),
                payload={
                    "problem_type": run_row.problem_type,
                    "winning_family": best.get("model_family"),
                    "feature_engineering": best.get("feature_engineering"),
                    "cv_primary_score": best.get("cv_primary_score"),
                    "holdout_metrics": final_state.get("holdout_metrics", {}),
                },
            )

        self._audit.record(
            db,
            actor,
            action="automl.run_finished",
            resource_type="automl_run",
            resource_id=run_row.id,
            outcome=run_row.status.lower(),
            details={
                "dataset": run_row.dataset_name,
                "problem_type": run_row.problem_type,
                "best_family": (final_state.get("best_candidate") or {}).get("model_family"),
            },
        )
        return self.serialize_run(run_row)

    def _build_graph(
        self,
        db: Session,
        actor: ActorContext,
        toolkit: LangGraphDeferredToolkit,
    ):
        def _discover_one(query: str, category: str) -> str:
            hits = toolkit.discover_capabilities(query=query, category=category, top_k=3)
            if not hits:
                raise RuntimeError(f"Agent could not discover permitted capability for '{query}' ({category})")
            # Load full schema on demand (deferred tool loading)
            chosen = hits[0]["name"]
            toolkit.load_capability_schema(chosen)
            return chosen

        def node_discover_and_profile(state: AutoMLAgentState) -> AutoMLAgentState:
            ingest_cap = _discover_one("ingest csv parquet duckdb dataset", "data_engineering.ingestion")
            profile_cap = _discover_one("profile schema problem type sufficiency leakage", "machine_learning.profiling")
            validate_cap = _discover_one("validate dataset pandera outliers quality", "data_engineering.validation")

            discovered = {
                **state.get("discovered_capabilities", {}),
                "ingest": ingest_cap,
                "profile": profile_cap,
                "validate": validate_cap,
            }

            ingest_exec = run_stage_with_prefect_semantics(
                "ingest_dataset",
                toolkit.execute_capability,
                ingest_cap,
                {"dataset_path": state["dataset_path"]},
                use_prefect_engine=bool(state.get("use_prefect")),
            )
            prof_exec = run_stage_with_prefect_semantics(
                "profile_and_sufficiency",
                toolkit.execute_capability,
                profile_cap,
                {
                    "dataset_path": state["dataset_path"],
                    "target_column": state.get("target_column"),
                    "problem_type": state.get("requested_problem_type"),
                },
                use_prefect_engine=bool(state.get("use_prefect")),
            )

            if prof_exec["status"] != ExecutionStatus.SUCCEEDED.value:
                raise RuntimeError(f"Profiling capability failed: {prof_exec.get('error')}")
            prof_out = prof_exec["result"]
            profile = prof_out["profile"]
            sufficiency = prof_out["sufficiency"]

            val_exec = toolkit.execute_capability(
                validate_cap,
                {
                    "dataset_path": state["dataset_path"],
                    "target_column": profile.get("target_column"),
                },
            )
            validation = val_exec["result"]

            trace = _trace_step(
                state,
                "discover_and_profile",
                f"Dynamically discovered {ingest_cap}, {profile_cap}, {validate_cap}. "
                f"Detected problem_type={profile['problem_type']}, target={profile.get('target_column')}, "
                f"signal_sufficient={sufficiency['sufficient']}.",
                {
                    "discovered": [ingest_cap, profile_cap, validate_cap],
                    "rows": profile["row_count"],
                    "quality_issues_count": len(profile.get("quality_issues", [])),
                    "sufficiency_signal": sufficiency["signal_score"],
                },
            )
            return {
                "discovered_capabilities": discovered,
                "ingestion": ingest_exec["result"],
                "profile": profile,
                "sufficiency": sufficiency,
                "validation": validation,
                "trace": trace,
            }

        def route_after_sufficiency(state: AutoMLAgentState) -> str:
            if not state["sufficiency"].get("sufficient", False):
                return "abort_insufficient"
            return "baseline_experiments"

        def node_abort_insufficient(state: AutoMLAgentState) -> AutoMLAgentState:
            reasons = state["sufficiency"].get("reasons", ["Dataset lacks learnable signal"])
            msg = "; ".join(reasons)
            trace = _trace_step(
                state,
                "sufficiency_gate_rejected",
                f"Halting autonomous training cleanly: {msg}",
                {"reasons": reasons},
            )
            return {
                "status": "REJECTED_INSUFFICIENT_DATA",
                "error_message": msg,
                "trace": trace,
            }

        def node_baseline_experiments(state: AutoMLAgentState) -> AutoMLAgentState:
            train_cap = _discover_one("train classification regression xgboost lightgbm catboost flaml", "machine_learning.training")
            discovered = {**state["discovered_capabilities"], "train": train_cap}
            pt = ProblemType(state["profile"]["problem_type"])

            if pt in (ProblemType.BINARY_CLASSIFICATION, ProblemType.MULTICLASS_CLASSIFICATION):
                families = ["logistic_regression", "random_forest", "lightgbm", "xgboost", "catboost"]
            elif pt in (ProblemType.REGRESSION, ProblemType.TIME_SERIES_FORECASTING):
                families = ["ridge", "random_forest", "lightgbm", "xgboost", "catboost"]
            elif pt == ProblemType.CLUSTERING:
                families = ["kmeans"]
            else:
                families = ["isolation_forest"]

            leaderboard = list(state.get("leaderboard", []))
            for fam in families:
                exec_res = toolkit.execute_capability(
                    train_cap,
                    {
                        "dataset_path": state["dataset_path"],
                        "model_family": fam,
                        "target_column": state["profile"].get("target_column"),
                        "problem_type": pt.value,
                        "enable_feature_engineering": False,
                    },
                )
                if exec_res["status"] == ExecutionStatus.SUCCEEDED.value:
                    out = exec_res["result"]
                    leaderboard.append(
                        {
                            "stage": "baseline",
                            "execution_id": exec_res["execution_id"],
                            **out,
                        }
                    )

            leaderboard.sort(key=lambda x: x.get("cv_primary_score", -1e9), reverse=True)
            best = leaderboard[0]
            trace = _trace_step(
                state,
                "baseline_experiments",
                f"Evaluated {len(families)} baseline families via {train_cap}. "
                f"Current leader: {best['model_family']} (CV={best['cv_primary_score']:.4f}).",
                {
                    "tested_families": families,
                    "leader": best["model_family"],
                    "leader_cv_score": best["cv_primary_score"],
                },
            )
            return {
                "discovered_capabilities": discovered,
                "leaderboard": leaderboard,
                "best_candidate": best,
                "diagnosis": best.get("diagnosis", {}),
                "trace": trace,
            }

        def route_after_baseline(state: AutoMLAgentState) -> str:
            pt = ProblemType(state["profile"]["problem_type"])
            if pt in (ProblemType.CLUSTERING, ProblemType.ANOMALY_DETECTION):
                return "holdout_and_explain"
            return "fe_and_flaml"

        def node_fe_and_flaml(state: AutoMLAgentState) -> AutoMLAgentState:
            train_cap = state["discovered_capabilities"]["train"]
            pt = ProblemType(state["profile"]["problem_type"])
            leaderboard = list(state["leaderboard"])
            prev_best = state["best_candidate"]
            leader_fam = prev_best["model_family"]

            # 1. Automated Feature Engineering experiment on the top baseline family
            fe_exec = toolkit.execute_capability(
                train_cap,
                {
                    "dataset_path": state["dataset_path"],
                    "model_family": leader_fam,
                    "target_column": state["profile"].get("target_column"),
                    "problem_type": pt.value,
                    "enable_feature_engineering": True,
                },
            )
            fe_delta = 0.0
            if fe_exec["status"] == ExecutionStatus.SUCCEEDED.value:
                fe_out = fe_exec["result"]
                fe_delta = round(fe_out["cv_primary_score"] - prev_best["cv_primary_score"], 5)
                leaderboard.append({"stage": "feature_engineering", "execution_id": fe_exec["execution_id"], **fe_out})

            # 2. FLAML AutoML cost-frugal search
            flaml_score = None
            if state.get("enable_flaml", True):
                flaml_budget = max(5, min(15, int(state.get("time_budget_seconds", 15) * 0.45)))
                flaml_exec = toolkit.execute_capability(
                    train_cap,
                    {
                        "dataset_path": state["dataset_path"],
                        "model_family": "flaml_automl",
                        "target_column": state["profile"].get("target_column"),
                        "problem_type": pt.value,
                        "enable_feature_engineering": (fe_delta >= 0),
                        "time_budget": flaml_budget,
                    },
                )
                if flaml_exec["status"] == ExecutionStatus.SUCCEEDED.value:
                    fl_out = flaml_exec["result"]
                    flaml_score = fl_out["cv_primary_score"]
                    leaderboard.append({"stage": "flaml_automl", "execution_id": flaml_exec["execution_id"], **fl_out})

            leaderboard.sort(key=lambda x: x.get("cv_primary_score", -1e9), reverse=True)
            new_best = leaderboard[0]
            trace = _trace_step(
                state,
                "feature_engineering_and_flaml",
                f"Completed automated feature engineering (delta={fe_delta:+.4f}) and FLAML AutoML search "
                f"(score={flaml_score}). Best candidate now: {new_best['model_family']} (CV={new_best['cv_primary_score']:.4f}).",
                {
                    "fe_delta": fe_delta,
                    "flaml_score": flaml_score,
                    "best_family": new_best["model_family"],
                    "best_cv_score": new_best["cv_primary_score"],
                },
            )
            return {"leaderboard": leaderboard, "best_candidate": new_best, "trace": trace}

        def node_optuna_tuning(state: AutoMLAgentState) -> AutoMLAgentState:
            if not state.get("enable_optuna", True):
                return state
            tune_cap = _discover_one("optuna hyperparameter tuning pruning optimize", "machine_learning.hyperparameter_tuning")
            discovered = {**state["discovered_capabilities"], "tune": tune_cap}

            leaderboard = list(state["leaderboard"])
            # Pick highest-scoring tunable non-FLAML model family
            tunable = [
                entry for entry in leaderboard
                if entry.get("model_family") in ("lightgbm", "xgboost", "catboost", "random_forest", "logistic_regression", "ridge")
            ]
            target_entry = tunable[0] if tunable else state["best_candidate"]
            fam = target_entry["model_family"]
            use_fe = bool(target_entry.get("feature_engineering", False))

            opt_exec = toolkit.execute_capability(
                tune_cap,
                {
                    "dataset_path": state["dataset_path"],
                    "model_family": fam,
                    "target_column": state["profile"].get("target_column"),
                    "problem_type": state["profile"]["problem_type"],
                    "enable_feature_engineering": use_fe,
                    "n_trials": int(state.get("optuna_trials", 8)),
                    "timeout_seconds": max(8, int(state.get("time_budget_seconds", 20) * 0.5)),
                },
            )
            if opt_exec["status"] == ExecutionStatus.SUCCEEDED.value:
                opt_out = opt_exec["result"]
                leaderboard.append({"stage": "optuna_hpo", "execution_id": opt_exec["execution_id"], **opt_out})

            leaderboard.sort(key=lambda x: x.get("cv_primary_score", -1e9), reverse=True)
            best = leaderboard[0]
            trace = _trace_step(
                state,
                "optuna_hyperparameter_tuning",
                f"Discovered {tune_cap} and tuned '{fam}' with Optuna TPE + MedianPruner. "
                f"Final CV champion: {best['model_family']} ({best.get('stage')}, CV={best['cv_primary_score']:.4f}).",
                {
                    "tuned_family": fam,
                    "winner": best["model_family"],
                    "winner_stage": best.get("stage"),
                    "winner_cv_score": best["cv_primary_score"],
                },
            )
            return {
                "discovered_capabilities": discovered,
                "leaderboard": leaderboard,
                "best_candidate": best,
                "trace": trace,
            }

        def node_holdout_and_explain(state: AutoMLAgentState) -> AutoMLAgentState:
            eval_cap = _discover_one("evaluate holdout shap explainability dvc mlflow", "machine_learning.evaluation")
            discovered = {**state["discovered_capabilities"], "evaluate": eval_cap}
            best = state["best_candidate"]

            eval_exec = toolkit.execute_capability(
                eval_cap,
                {
                    "dataset_path": state["dataset_path"],
                    "model_artifact_path": best["model_artifact_path"],
                    "target_column": state["profile"].get("target_column"),
                    "problem_type": state["profile"]["problem_type"],
                    "run_id": state["run_id"],
                },
            )
            eval_out = eval_exec["result"]
            trace = _trace_step(
                state,
                "holdout_explain_and_register",
                f"Verified winner '{best['model_family']}' once on untouched holdout split "
                f"({eval_out['holdout_metrics'].get('primary_metric')}="
                f"{eval_out['holdout_metrics'].get('primary_score')}), generated SHAP attributions, "
                f"and logged MLflow + DVC reproducibility snapshot.",
                {
                    "holdout_metrics": eval_out["holdout_metrics"],
                    "explain_method": eval_out["explainability"].get("method"),
                    "dvc_yaml": eval_out["dvc"].get("dvc_yaml_path"),
                    "mlflow_run_id": eval_out["mlflow"].get("run_id"),
                },
            )
            return {
                "discovered_capabilities": discovered,
                "holdout_metrics": eval_out["holdout_metrics"],
                "explainability": eval_out["explainability"],
                "dvc_info": eval_out["dvc"],
                "mlflow_info": eval_out["mlflow"],
                "status": "COMPLETED",
                "trace": trace,
            }

        def node_governed_deployment(state: AutoMLAgentState) -> AutoMLAgentState:
            if not state.get("auto_deploy", False):
                return state

            deploy_cap = _discover_one("deploy production model serving approval gate", "machine_learning.deployment")
            gate_exec = toolkit.execute_capability(
                deploy_cap,
                {"automl_run_id": state["run_id"]},
            )
            if gate_exec["status"] == ExecutionStatus.WAITING_APPROVAL.value:
                trace = _trace_step(
                    state,
                    "governed_deployment",
                    f"Deployment paused at human approval gate (approval_id={gate_exec.get('approval_id')}).",
                    {"approval_id": gate_exec.get("approval_id")},
                )
                return {
                    "status": "AWAITING_APPROVAL",
                    "approval_id": gate_exec.get("approval_id"),
                    "trace": trace,
                }

            # Persist best_model_json onto run before activating serving endpoint
            run_row = db.query(AutoMLRunORM).filter(AutoMLRunORM.id == state["run_id"]).first()
            if run_row is not None:
                run_row.best_model_json = {
                    **state["best_candidate"],
                    "holdout_metrics": state["holdout_metrics"],
                }
                db.flush()

            deployed = self._serving.deploy_from_run(db=db, actor=actor, run_id=state["run_id"])
            trace = _trace_step(
                state,
                "governed_deployment",
                f"Model deployed live at {deployed['endpoint_path']}.",
                {"deployed_model_id": deployed["id"], "endpoint": deployed["endpoint_path"]},
            )
            return {
                "status": "DEPLOYED",
                "deployment": deployed,
                "trace": trace,
            }

        builder = StateGraph(AutoMLAgentState)
        builder.add_node("discover_and_profile", node_discover_and_profile)
        builder.add_node("abort_insufficient", node_abort_insufficient)
        builder.add_node("baseline_experiments", node_baseline_experiments)
        builder.add_node("fe_and_flaml", node_fe_and_flaml)
        builder.add_node("optuna_tuning", node_optuna_tuning)
        builder.add_node("holdout_and_explain", node_holdout_and_explain)
        builder.add_node("governed_deployment", node_governed_deployment)

        builder.add_edge(START, "discover_and_profile")
        builder.add_conditional_edges(
            "discover_and_profile",
            route_after_sufficiency,
            {
                "abort_insufficient": "abort_insufficient",
                "baseline_experiments": "baseline_experiments",
            },
        )
        builder.add_edge("abort_insufficient", END)
        builder.add_conditional_edges(
            "baseline_experiments",
            route_after_baseline,
            {
                "fe_and_flaml": "fe_and_flaml",
                "holdout_and_explain": "holdout_and_explain",
            },
        )
        builder.add_edge("fe_and_flaml", "optuna_tuning")
        builder.add_edge("optuna_tuning", "holdout_and_explain")
        builder.add_edge("holdout_and_explain", "governed_deployment")
        builder.add_edge("governed_deployment", END)

        return builder.compile()

    def list_runs(self, db: Session, tenant_id: str, limit: int = 50) -> list[dict[str, Any]]:
        rows = (
            db.query(AutoMLRunORM)
            .filter(AutoMLRunORM.tenant_id == tenant_id)
            .order_by(AutoMLRunORM.created_at.desc())
            .limit(limit)
            .all()
        )
        return [self.serialize_run(r) for r in rows]

    def get_run(self, db: Session, tenant_id: str, run_id: str) -> dict[str, Any] | None:
        row = (
            db.query(AutoMLRunORM)
            .filter(AutoMLRunORM.id == run_id, AutoMLRunORM.tenant_id == tenant_id)
            .first()
        )
        return self.serialize_run(row) if row else None

    @staticmethod
    def serialize_run(row: AutoMLRunORM) -> dict[str, Any]:
        return {
            "id": row.id,
            "tenant_id": row.tenant_id,
            "project_id": row.project_id,
            "dataset_name": row.dataset_name,
            "dataset_uri": row.dataset_uri,
            "target_column": row.target_column,
            "problem_type": row.problem_type,
            "status": row.status,
            "config": row.config_json,
            "profile": row.profile_json,
            "sufficiency": row.sufficiency_json,
            "validation": row.validation_json,
            "leaderboard": row.leaderboard_json,
            "best_model": row.best_model_json,
            "explainability": row.explainability_json,
            "mlflow_experiment_id": row.mlflow_experiment_id,
            "mlflow_run_id": row.mlflow_run_id,
            "dvc_manifest_path": row.dvc_manifest_path,
            "agent_trace": row.agent_trace_json,
            "approval_id": row.approval_id,
            "error_message": row.error_message,
            "created_at": row.created_at.isoformat() if row.created_at else None,
            "finished_at": row.finished_at.isoformat() if row.finished_at else None,
        }
