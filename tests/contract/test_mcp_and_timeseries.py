"""Contract & Integration tests for Capability OS MCP Server, Time-Series Forecasting, and Prefect 3 Adapter."""

from __future__ import annotations

from automl.agent.orchestrator import AutonomousAutoMLAgent
from automl.ingestion.loader import ensure_sample_datasets
from automl.orchestration.prefect_adapter import run_stage_with_prefect_semantics
from core.domain.models import ActorContext, ActorRole
from infrastructure.database.session import DatabaseManager
from integrations.mcp.server import create_capability_os_mcp_server


def test_mcp_server_instantiates_with_registered_tools():
    server = create_capability_os_mcp_server()
    assert server is not None
    assert server.name == "capability-os"


def test_prefect_adapter_retry_semantics():
    attempts = {"n": 0}

    def flaky():
        attempts["n"] += 1
        if attempts["n"] < 2:
            raise RuntimeError("transient glitch")
        return {"ok": True}

    res = run_stage_with_prefect_semantics("flaky_stage", flaky, retries=2, use_prefect_engine=False)
    assert res == {"ok": True}
    assert attempts["n"] == 2


def test_autonomous_time_series_forecasting_pipeline(tmp_path):
    db_mgr = DatabaseManager(f"sqlite:///{tmp_path / 'ts.db'}")
    db_mgr.create_tables()
    tenant_id, project_id = db_mgr.bootstrap_default_tenant()
    actor = ActorContext(tenant_id=tenant_id, project_id=project_id, actor_id="ts-eng", actor_role=ActorRole.ADMIN)
    samples = ensure_sample_datasets()

    with db_mgr.session() as db:
        run = AutonomousAutoMLAgent().run(
            db=db,
            actor=actor,
            dataset_path=samples["daily_sales_forecast"],
            target_column="daily_sales",
            time_budget_seconds=8,
            optuna_trials=3,
            enable_flaml=False,
            enable_optuna=True,
            auto_deploy=False,
        )
        assert run["problem_type"] == "time_series_forecasting"
        assert run["status"] == "COMPLETED"
        assert run["best_model"]["holdout_metrics"]["r2"] > 0.65
