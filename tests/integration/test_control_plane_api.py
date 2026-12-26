"""Integration tests for FastAPI /api/v1 Control Plane, Workflows, Approvals, OpenAPI Import & SSE."""

from __future__ import annotations

from fastapi.testclient import TestClient

from apps.api.main import create_app


def test_control_plane_api_full_lifecycle(tmp_path):
    app = create_app(database_url=f"sqlite:///{tmp_path / 'integration.db'}")
    with TestClient(app) as client:
        # 1. Health & pre-registered AutoML capabilities
        assert client.get("/api/v1/health").status_code == 200
        caps = client.get("/api/v1/capabilities").json()
        assert caps["count"] >= 8

        # 2. Hybrid discovery
        disc = client.post(
            "/api/v1/discovery/search",
            json={"query": "pandera data validation outliers", "top_k": 3},
        )
        assert disc.status_code == 200
        assert disc.json()["results"][0]["name"] == "automl_validate_pandera"

        # 3. Connect OpenAPI source & auto-discover capabilities
        src = client.post(
            "/api/v1/sources/connect",
            json={
                "name": "billing_api",
                "source_type": "openapi",
                "config": {
                    "spec": {
                        "openapi": "3.0.3",
                        "info": {"title": "Billing", "version": "1.0.0"},
                        "servers": [{"url": "https://billing.example.com"}],
                        "paths": {"/invoices": {"get": {"operationId": "listInvoices", "summary": "List invoices"}}},
                    }
                },
            },
        )
        assert src.status_code == 201
        assert len(src.json()["discovered_capabilities"]) == 1

        # 4. Compose & execute multi-step DAG workflow (ingest -> profile + validate in parallel)
        ds = client.get("/api/v1/automl/datasets").json()["datasets"]
        churn_path = next(d["path"] for d in ds if d["name"] == "customer_churn")

        wf = client.post(
            "/api/v1/workflows",
            json={
                "name": "data-quality-dag",
                "dag": {
                    "nodes": [
                        {"id": "ingest", "capability": "automl_ingest_dataset", "inputs": {"dataset_path": "$inputs.dataset_path"}},
                        {
                            "id": "profile",
                            "capability": "automl_profile_and_sufficiency",
                            "depends_on": ["ingest"],
                            "inputs": {"dataset_path": "$steps.ingest.output.dataset_path"},
                        },
                        {
                            "id": "validate",
                            "capability": "automl_validate_pandera",
                            "depends_on": ["ingest"],
                            "inputs": {"dataset_path": "$steps.ingest.output.dataset_path"},
                        },
                    ]
                },
            },
        )
        assert wf.status_code == 201
        wf_id = wf.json()["id"]

        run = client.post(f"/api/v1/workflows/{wf_id}/run", json={"inputs": {"dataset_path": churn_path}})
        assert run.status_code == 200
        run_data = run.json()
        assert run_data["status"] == "SUCCEEDED"
        assert run_data["outputs"]["profile"]["profile"]["problem_type"] == "binary_classification"
        assert run_data["outputs"]["validate"]["validator"] == "pandera"

        # 5. Idempotency key on executions + SSE stream
        ex1 = client.post(
            "/api/v1/executions",
            headers={"Idempotency-Key": "idem-unique-1"},
            json={"capability": "automl_ingest_dataset", "inputs": {"dataset_path": churn_path}},
        ).json()
        ex2 = client.post(
            "/api/v1/executions",
            headers={"Idempotency-Key": "idem-unique-1"},
            json={"capability": "automl_ingest_dataset", "inputs": {"dataset_path": churn_path}},
        ).json()
        assert ex1["execution_id"] == ex2["execution_id"]

        sse = client.get(f"/api/v1/executions/{ex1['execution_id']}/stream")
        assert sse.status_code == 200
        assert "event: status" in sse.text

        # 6. Observability & audit logs
        obs = client.get("/api/v1/observability/metrics").json()
        assert obs["executions"]["total"] >= 4
        logs = client.get("/api/v1/audit-logs").json()
        assert logs["count"] >= 4
