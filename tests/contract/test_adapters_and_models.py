"""Contract tests verifying all 6 CapabilityAdapters, Isolated Subprocess Sandbox, and all ModelAdapters."""

from __future__ import annotations

import numpy as np
import pandas as pd

from automl.models.adapters import build_default_model_registry
from core.domain.models import (
    CapabilityManifest,
    CapabilitySourceType,
    ExecutionContext,
    ExecutionRequest,
    ExecutionStatus,
    ProblemType,
    RuntimeSpec,
    RuntimeType,
    ActorRole,
)
from modules.adapters.factory import build_default_adapter_factory
from modules.runtimes.factory import build_default_runtime_factory


def test_all_six_capability_adapters_registered_and_discover():
    factory = build_default_adapter_factory()
    assert set(factory.supported_sources()) == {"python", "internal", "mcp", "openapi", "cli", "sdk"}

    # OpenAPI discovery contract
    openapi_adapter = factory.get(CapabilitySourceType.OPENAPI)
    openapi_caps = openapi_adapter.discover(
        {
            "name": "crm",
            "spec": {
                "openapi": "3.0.3",
                "info": {"title": "CRM API", "version": "1.0.0"},
                "servers": [{"url": "https://api.example.com"}],
                "paths": {
                    "/customers/{id}": {
                        "get": {
                            "operationId": "getCustomer",
                            "summary": "Fetch customer record",
                            "parameters": [{"name": "id", "in": "path", "required": True, "schema": {"type": "string"}}],
                        }
                    }
                },
            },
        }
    )
    assert len(openapi_caps) == 1
    assert openapi_caps[0].runtime.type == RuntimeType.API
    assert openapi_adapter.validate(openapi_caps[0]).valid

    # MCP discovery & local stub contract
    mcp_adapter = factory.get(CapabilitySourceType.MCP)
    mcp_caps = mcp_adapter.discover(
        {
            "name": "analytics",
            "tools": [{"name": "run_sql", "description": "Execute read-only SQL", "inputSchema": {"type": "object"}}],
        }
    )
    assert len(mcp_caps) == 1
    ctx = ExecutionContext(execution_id="ex1", tenant_id="t1", actor_id="a1", actor_role=ActorRole.AGENT)
    out = mcp_adapter.execute(mcp_caps[0], {"query": "SELECT 1"}, ctx)
    assert out["mcp_tool"] == "run_sql"

    # CLI allowlisted execution contract
    cli_adapter = factory.get(CapabilitySourceType.CLI)
    cli_caps = cli_adapter.discover(
        {"commands": [{"name": "cli_echo", "binary": "echo", "description": "Safe echo"}]}
    )
    cli_out = cli_adapter.execute(cli_caps[0], {"args": ["capability_os_ok"]}, ctx)
    assert cli_out["stdout"] == "capability_os_ok"


def test_python_subprocess_sandbox_isolation_executes_cleanly(tmp_path):
    runtimes = build_default_runtime_factory()
    py_rt = runtimes.get(RuntimeType.PYTHON)
    manifest = CapabilityManifest(
        name="isolated_ingest_test",
        version="1.0.0",
        source=CapabilitySourceType.PYTHON,
        category="data_engineering.ingestion",
        description="Isolated subprocess test",
        runtime=RuntimeSpec(type=RuntimeType.PYTHON, isolated=True),
        entrypoint="automl.capabilities_pack:cap_ingest_dataset",
    )
    csv_file = tmp_path / "mini.csv"
    pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]}).to_csv(csv_file, index=False)

    ctx = ExecutionContext(
        execution_id="exec_sandbox_1",
        tenant_id="tenant_test",
        actor_id="tester",
        actor_role=ActorRole.ENGINEER,
        working_dir=str(tmp_path),
        artifact_dir=str(tmp_path),
    )
    env = py_rt.prepare(manifest, ctx)
    res = py_rt.execute(
        ExecutionRequest(
            execution_id="exec_sandbox_1",
            tenant_id="tenant_test",
            capability_id="cap_1",
            capability_name=manifest.name,
            version="1.0.0",
            manifest=manifest,
            inputs={"dataset_path": str(csv_file)},
            timeout=30,
            context=ctx,
        ),
        env,
    )
    assert res.status == ExecutionStatus.SUCCEEDED
    assert res.metrics["isolated"] is True
    assert res.output["row_count"] == 3


def test_all_model_adapters_conform_to_contract():
    reg = build_default_model_registry()
    rng = np.random.default_rng(123)
    X = pd.DataFrame({"f1": rng.normal(size=100), "f2": rng.normal(size=100)})
    y = (X["f1"] * 1.5 - X["f2"] > 0).astype(int).to_numpy()

    for family in ("logistic_regression", "random_forest", "xgboost", "lightgbm", "catboost"):
        adapter = reg.get(family)
        assert adapter.supports(ProblemType.BINARY_CLASSIFICATION)
        fitted = adapter.fit(X, y, ProblemType.BINARY_CLASSIFICATION)
        preds = adapter.predict(fitted["model"], X[:10])
        proba = adapter.predict_proba(fitted["model"], X[:10])
        imps = adapter.feature_importances(fitted["model"], list(X.columns))
        assert len(preds) == 10
        assert proba is not None and proba.shape == (10, 2)
        assert len(imps) == 2
