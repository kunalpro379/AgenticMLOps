"""
End-to-End Verification of the 12-Stage Autonomous MLOps Pipeline on a Paired Google Colab Instance:
  Google Sign-In -> Pair Colab GPU Worker -> Run 12-Stage Pipeline Remotely on Colab ->
  Verify Feature Store + Stacking Ensemble + Quality Gate + Executable .ipynb ->
  Deploy Champion -> Run Challenger Canary Rollout -> Canary Weighted Prediction ->
  Promote & Instant Rollback -> Trigger Self-Healing Drift Retraining on Colab!
"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from apps.api.main import create_app


def test_e2e_autonomous_mlops_pipeline_on_paired_colab_instance(tmp_path):
    app = create_app(database_url=f"sqlite:///{tmp_path / 'mlops_colab_e2e.db'}")
    with TestClient(app) as client:
        datasets = client.get("/api/v1/automl/datasets").json()["datasets"]
        by_name = {d["name"]: d["path"] for d in datasets}

        # 1. User logs in with Google account
        g_resp = client.post(
            "/api/v1/auth/google/connect-local",
            headers={"X-Actor-Role": "admin"},
            json={"email": "automl-lead@gmail.com", "name": "AutoML Lead"},
        )
        assert g_resp.status_code == 201

        # 2. User pairs a Google Colab GPU instance & starts the live Colab worker daemon
        cs = client.post(
            "/api/v1/colab/sessions",
            headers={"X-Actor-Role": "admin"},
            json={"instance_name": "colab-t4-e2e", "accelerator_type": "GPU"},
        ).json()
        session_id = cs["session_id"]
        pair_token = cs["pair_token"]

        sim = client.post(
            f"/api/v1/colab/sessions/{session_id}/simulate-worker",
            headers={"X-Actor-Role": "admin"},
            json={"pair_token": pair_token, "gpu_name": "Tesla T4 (Colab GPU)", "gpu_memory_gb": 15.0},
        )
        assert sim.status_code == 200
        assert sim.json()["session"]["status"] == "connected"

        try:
            # 3. Run Export-Only Colab Notebook Mode (verifies standalone .ipynb compilation)
            nb_run = client.post(
                "/api/v1/mlops/runs",
                headers={"X-Actor-Role": "admin"},
                json={
                    "dataset_path": by_name["customer_churn"],
                    "target_column": "churn",
                    "execution_target": "colab_notebook",
                    "auto_deploy": False,
                },
            )
            assert nb_run.status_code == 201
            nb_run_data = nb_run.json()
            assert nb_run_data["status"] == "READY_IN_COLAB"
            dl = client.get(f"/api/v1/mlops/runs/{nb_run_data['id']}/notebook.ipynb")
            assert dl.status_code == 200
            parsed_nb = json.loads(dl.text)
            assert parsed_nb["nbformat"] == 4
            assert parsed_nb["metadata"]["accelerator"] == "GPU"

            # 4. Run Full 12-Stage Autonomous MLOps Pipeline REMOTELY on User's Paired Colab GPU Instance!
            run1_resp = client.post(
                "/api/v1/mlops/runs",
                headers={"X-Actor-Role": "admin"},
                json={
                    "dataset_path": by_name["customer_churn"],
                    "target_column": "churn",
                    "execution_target": "colab_remote",
                    "colab_session_id": session_id,
                    "rollout_strategy": "canary",
                    "time_budget_seconds": 8,
                    "optuna_trials": 3,
                    "enable_flaml": True,
                    "enable_optuna": True,
                    "enable_stacking": True,
                    "auto_deploy": True,
                },
            )
            assert run1_resp.status_code == 201
            run1 = run1_resp.json()
            assert run1["status"] == "DEPLOYED"
            assert run1["colab_session_id"] == session_id
            assert run1["colab_job_id"] is not None
            assert run1["quality_gate"]["passed"] is True
            assert run1["champion_comparison"]["decision"] == "PROMOTE_FIRST_CHAMPION"
            assert run1["ensemble"]["enabled"] is True
            assert run1["feature_set_id"] is not None
            assert Path(run1["notebook_path"]).exists()

            champ_id = run1["deployment"]["id"]
            assert run1["deployment"]["stage"] == "champion"
            assert run1["deployment"]["traffic_weight"] == 1.0

            # Verify Colab job recorded SUCCEEDED with progress 100%
            jobs = client.get(f"/api/v1/colab/jobs?session_id={session_id}").json()["jobs"]
            assert any(j["job_id"] == run1["colab_job_id"] and j["status"] == "SUCCEEDED" and j["progress_pct"] == 100 for j in jobs)

            # Verify Feature Store recorded engineered feature set
            fsets = client.get("/api/v1/mlops/feature-sets").json()["feature_sets"]
            assert len(fsets) >= 1

            # 5. Live Canary Router prediction check
            pred = client.post(
                f"/api/v1/mlops/models/{champ_id}/predict-canary",
                json={
                    "records": [
                        {
                            "tenure_months": 5,
                            "monthly_charges": 94.0,
                            "total_charges": 470.0,
                            "support_tickets": 4,
                            "contract_type": "month_to_month",
                            "payment_method": "electronic_check",
                            "monthly_usage_gb": 15.0,
                        }
                    ]
                },
            )
            assert pred.status_code == 200
            assert pred.json()["routed_stage"] == "champion"

            # 6. Trigger Closed-Loop Self-Healing Drift Retraining on Colab!
            heal = client.post(
                f"/api/v1/mlops/models/{champ_id}/self-heal",
                headers={"X-Actor-Role": "admin"},
                json={
                    "simulate_drift": True,
                    "execution_target": "colab_remote",
                    "colab_session_id": session_id,
                    "rollout_strategy": "canary",
                },
            )
            assert heal.status_code == 200
            heal_data = heal.json()
            assert heal_data["drift_detected"] is True
            assert heal_data["retraining_triggered"] is True
            assert heal_data["retraining_run_id"] is not None

            retrain_run = client.get(f"/api/v1/mlops/runs/{heal_data['retraining_run_id']}").json()
            assert retrain_run["triggered_by"] == "drift_self_heal"
            assert retrain_run["colab_session_id"] == session_id

            # 7. If challenger deployed as canary/shadow, test Promote 100% + Instant 1-Click Rollback!
            models_after = client.get("/api/v1/models").json()["models"]
            challengers = [m for m in models_after if m["id"] != champ_id and m["status"] == "active"]
            if challengers:
                chal_id = challengers[0]["id"]
                promoted = client.post(f"/api/v1/mlops/models/{chal_id}/promote", headers={"X-Actor-Role": "approver"})
                assert promoted.status_code == 200
                assert promoted.json()["stage"] == "champion"

                rolled = client.post(f"/api/v1/mlops/models/{chal_id}/rollback", headers={"X-Actor-Role": "admin"})
                assert rolled.status_code == 200
                assert rolled.json()["restored_champion"]["id"] == champ_id
                assert rolled.json()["restored_champion"]["stage"] == "champion"
        finally:
            client.post(f"/api/v1/colab/sessions/{session_id}/stop-worker", headers={"X-Actor-Role": "admin"})


def test_background_async_mlops_and_realtime_sse_stream(tmp_path):
    """Verify async_mode=True returns 202 immediately, executes in background on Colab, and streams SSE events."""
    app = create_app(database_url=f"sqlite:///{tmp_path / 'sse_colab.db'}")
    with TestClient(app) as client:
        datasets = client.get("/api/v1/automl/datasets").json()["datasets"]
        churn_path = next(d["path"] for d in datasets if d["name"] == "customer_churn")

        cs = client.post(
            "/api/v1/colab/sessions",
            headers={"X-Actor-Role": "admin"},
            json={"instance_name": "colab-sse-gpu", "accelerator_type": "GPU"},
        ).json()
        session_id, pair_token = cs["session_id"], cs["pair_token"]

        client.post(
            f"/api/v1/colab/sessions/{session_id}/simulate-worker",
            headers={"X-Actor-Role": "admin"},
            json={"pair_token": pair_token, "gpu_name": "Tesla T4 (Colab GPU)", "gpu_memory_gb": 15.0},
        )
        try:
            # 1. Launch in background -> immediate 202 Accepted!
            launch = client.post(
                "/api/v1/mlops/runs",
                headers={"X-Actor-Role": "admin"},
                json={
                    "dataset_path": churn_path,
                    "target_column": "churn",
                    "execution_target": "colab_remote",
                    "colab_session_id": session_id,
                    "rollout_strategy": "canary",
                    "time_budget_seconds": 6,
                    "optuna_trials": 2,
                    "enable_flaml": False,
                    "enable_optuna": True,
                    "enable_stacking": True,
                    "auto_deploy": True,
                    "async_mode": True,
                },
            )
            assert launch.status_code == 202
            queued = launch.json()
            assert queued["status"] == "QUEUED"
            assert queued["stream_url"] == f"/api/v1/mlops/runs/{queued['id']}/stream"

            # 2. Consume live SSE stream until `event: done`
            sse_resp = client.get(queued["stream_url"], headers={"X-Actor-Role": "admin"})
            assert sse_resp.status_code == 200
            body = sse_resp.text
            assert "event: stage_update" in body
            assert "event: colab_progress" in body
            assert "event: done" in body
            assert "Tesla T4 (Colab GPU)" in body
        finally:
            client.post(f"/api/v1/colab/sessions/{session_id}/stop-worker", headers={"X-Actor-Role": "admin"})
