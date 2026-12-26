"""End-to-end demonstration of Capability OS + Autonomous AutoML + Drift-Triggered Retraining."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from automl.agent.orchestrator import AutonomousAutoMLAgent
from automl.deployment.serving import ModelServingService
from automl.ingestion.loader import ensure_sample_datasets, load_dataframe
from automl.monitoring.drift import DriftMonitoringService
from core.domain.models import ActorContext, ActorRole, ApprovalStatus
from infrastructure.database.session import get_db_manager
from modules.approvals.service import ApprovalManager
from modules.discovery.service import HybridDiscoveryService
from modules.execution.service import ExecutionManager


def main() -> None:
    db_mgr = get_db_manager()
    tenant_id, project_id = db_mgr.bootstrap_default_tenant()
    samples = ensure_sample_datasets()

    engineer = ActorContext(tenant_id=tenant_id, project_id=project_id, actor_id="rohan@enterprise.io", actor_role=ActorRole.ENGINEER)
    approver = ActorContext(tenant_id=tenant_id, project_id=project_id, actor_id="elena@enterprise.io", actor_role=ActorRole.APPROVER)

    agent = AutonomousAutoMLAgent()
    serving = ModelServingService()
    drift_svc = DriftMonitoringService()

    print("=== 1. Testing Information Sufficiency Gate on Pure Noise ===")
    with db_mgr.session() as db:
        noise_run = agent.run(db, engineer, samples["pure_noise"], target_column="target")
        print(f"Pure noise status: {noise_run['status']} | reason: {noise_run['error_message']}")

    print("\n=== 2. Running Full Autonomous AutoML Pipeline on Customer Churn ===")
    with db_mgr.session() as db:
        churn_run = agent.run(
            db,
            engineer,
            samples["customer_churn"],
            target_column="churn",
            time_budget_seconds=12,
            optuna_trials=5,
            auto_deploy=True,
        )
        print(f"Churn run status: {churn_run['status']} | approval_id: {churn_run['approval_id']}")
        print(f"Best model: {churn_run['best_model'].get('model_family')} | Holdout: {churn_run['best_model'].get('holdout_metrics')}")
        print(f"DVC manifest: {churn_run['dvc_manifest_path']} | MLflow run: {churn_run['mlflow_run_id']}")

    print("\n=== 3. Approving Production Deployment via Governance Gate ===")
    with db_mgr.session() as db:
        if churn_run.get("approval_id"):
            req = ApprovalManager().decide(db, approver, churn_run["approval_id"], ApprovalStatus.APPROVED, "Verified SHAP & holdout ROC-AUC")
            if req.execution_id:
                ExecutionManager().resume_after_approval(db, approver, req.execution_id, approved=True)
        deployed = serving.deploy_from_run(db, approver, churn_run["id"])
        print(f"Deployed Model ID: {deployed['id']} at {deployed['endpoint_path']}")

    print("\n=== 4. Running Live Online Predictions ===")
    with db_mgr.session() as db:
        pred = serving.predict(
            db,
            tenant_id,
            deployed["id"],
            [
                {
                    "tenure_months": 4,
                    "monthly_charges": 98.5,
                    "total_charges": 390.0,
                    "support_tickets": 5,
                    "contract_type": "month_to_month",
                    "payment_method": "electronic_check",
                    "monthly_usage_gb": 14.0,
                }
            ],
        )
        print("Live prediction:", json.dumps(pred, indent=2))

    print("\n=== 5. Simulating Production Covariate Drift & Triggering Automated Retraining ===")
    df_ref = load_dataframe(samples["customer_churn"])
    df_drifted = df_ref.sample(n=120, random_state=77).copy()
    df_drifted["monthly_charges"] = df_drifted["monthly_charges"] + 75.0
    df_drifted["tenure_months"] = df_drifted["tenure_months"] + 50.0
    df_drifted["support_tickets"] = df_drifted["support_tickets"] + 8

    with db_mgr.session() as db:
        report = drift_svc.monitor_deployed_model(
            db=db,
            actor=approver,
            model_id=deployed["id"],
            current_records=df_drifted.to_dict(orient="records"),
            auto_retrain=True,
            retrain_callback=lambda **kw: agent.run(
                db=kw["db"],
                actor=kw["actor"],
                dataset_path=kw["dataset_path"],
                target_column=kw["target_column"],
                problem_type=kw["problem_type"],
                time_budget_seconds=8,
                optuna_trials=3,
                enable_flaml=False,
            ),
        )
        print(
            f"Drift detected: {report['drift_detected']} | drift_share: {report['drift_share']} | "
            f"retraining_triggered: {report['retraining_triggered']} | new_run_id: {report['retraining_run_id']}"
        )

    print("\n=== 6. Hybrid Discovery Check ===")
    with db_mgr.session() as db:
        hits = HybridDiscoveryService().search(db, engineer, query="hyperparameter tuning optuna pruning", top_k=3)
        print("Top discovered capability:", hits[0]["name"], "score:", hits[0]["discovery_score"])


if __name__ == "__main__":
    main()
