"""End-to-End Tests: Autonomous LangGraph AutoML Pipeline, Noise Rejection, Approval Gate, Live Serving & Drift Auto-Retrain."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from apps.api.main import create_app


def test_e2e_autonomous_automl_churn_approval_serving_and_drift_retraining(tmp_path):
    app = create_app(database_url=f"sqlite:///{tmp_path / 'e2e.db'}")
    with TestClient(app) as client:
        datasets = client.get("/api/v1/automl/datasets").json()["datasets"]
        by_name = {d["name"]: d["path"] for d in datasets}

        # 1. Pure noise dataset MUST be halted cleanly by Information Sufficiency Gate
        noise_resp = client.post(
            "/api/v1/automl/runs",
            headers={"X-Actor-Role": "engineer", "X-Actor-ID": "rohan@enterprise.io"},
            json={
                "dataset_path": by_name["pure_noise"],
                "target_column": "target",
                "time_budget_seconds": 8,
                "optuna_trials": 3,
            },
        )
        assert noise_resp.status_code == 201
        noise_run = noise_resp.json()
        assert noise_run["status"] == "REJECTED_INSUFFICIENT_DATA"
        assert noise_run["sufficiency"]["sufficient"] is False

        # 2. Customer Churn: Full Autonomous LangGraph Pipeline (FLAML + Optuna + Sklearn/XGB/LGBM/CatBoost + SHAP + MLflow + DVC)
        churn_resp = client.post(
            "/api/v1/automl/runs",
            headers={"X-Actor-Role": "engineer", "X-Actor-ID": "rohan@enterprise.io"},
            json={
                "dataset_path": by_name["customer_churn"],
                "target_column": "churn",
                "time_budget_seconds": 10,
                "optuna_trials": 4,
                "enable_flaml": True,
                "enable_optuna": True,
                "auto_deploy": True,
            },
        )
        assert churn_resp.status_code == 201
        churn_run = churn_resp.json()
        # Engineer role triggers human approval gate before production deployment!
        assert churn_run["status"] == "AWAITING_APPROVAL"
        assert churn_run["approval_id"] is not None
        assert churn_run["problem_type"] == "binary_classification"
        assert len(churn_run["leaderboard"]) >= 6  # baselines + FE + FLAML + Optuna
        assert churn_run["best_model"]["holdout_metrics"]["primary_score"] > 0.72
        assert len(churn_run["explainability"]["top_features"]) >= 3
        assert churn_run["mlflow_run_id"] is not None
        assert Path(churn_run["dvc_manifest_path"]).exists()

        # 3. Engineer cannot self-approve; Approver approves and activates live serving endpoint
        bad_approve = client.post(
            f"/api/v1/approvals/{churn_run['approval_id']}/decision",
            headers={"X-Actor-Role": "engineer"},
            json={"decision": "approved", "reason": "self-approve attempt"},
        )
        assert bad_approve.status_code == 403

        ok_approve = client.post(
            f"/api/v1/approvals/{churn_run['approval_id']}/decision",
            headers={"X-Actor-Role": "approver", "X-Actor-ID": "elena@enterprise.io"},
            json={"decision": "approved", "reason": "Verified ROC-AUC & SHAP drivers"},
        )
        assert ok_approve.status_code == 200
        deployed = ok_approve.json()["deployed_model"]
        model_id = deployed["id"]
        assert deployed["status"] == "active"

        # 4. Live online prediction + batch scoring
        pred_resp = client.post(
            f"/api/v1/models/{model_id}/predict",
            json={
                "records": [
                    {
                        "tenure_months": 3,
                        "monthly_charges": 102.0,
                        "total_charges": 306.0,
                        "support_tickets": 5,
                        "contract_type": "month_to_month",
                        "payment_method": "electronic_check",
                        "monthly_usage_gb": 12.0,
                    },
                    {
                        "tenure_months": 60,
                        "monthly_charges": 42.0,
                        "total_charges": 2520.0,
                        "support_tickets": 0,
                        "contract_type": "two_year",
                        "payment_method": "credit_card",
                        "monthly_usage_gb": 55.0,
                    },
                ]
            },
        )
        assert pred_resp.status_code == 200
        pred_data = pred_resp.json()
        assert pred_data["count"] == 2
        assert len(pred_data["probabilities"]) == 2

        # 5. Evidently Drift Monitoring + Automated Retraining Trigger!
        drift_resp = client.post(
            f"/api/v1/models/{model_id}/monitor/drift",
            headers={"X-Actor-Role": "admin", "X-Actor-ID": "mlops-bot"},
            json={"simulate_drift": True, "auto_retrain": True},
        )
        assert drift_resp.status_code == 200
        drift_data = drift_resp.json()
        assert drift_data["drift_detected"] is True
        assert drift_data["drift_share"] >= 0.30
        assert drift_data["retraining_triggered"] is True
        assert drift_data["retraining_run_id"] is not None

        # 6. Regression pipeline sanity check (house_prices.csv)
        reg_resp = client.post(
            "/api/v1/automl/runs",
            headers={"X-Actor-Role": "admin"},
            json={
                "dataset_path": by_name["house_prices"],
                "time_budget_seconds": 8,
                "optuna_trials": 3,
                "enable_flaml": False,
                "enable_optuna": True,
                "auto_deploy": True,
            },
        )
        assert reg_resp.status_code == 201
        reg_run = reg_resp.json()
        assert reg_run["problem_type"] == "regression"
        assert reg_run["status"] == "DEPLOYED"
        assert reg_run["best_model"]["holdout_metrics"]["r2"] > 0.80
