# Capability OS — Universal Agent Capability Platform (UACP) & Autonomous AutoML Engineering Platform

> **Core Principle:** *The Agent decides WHAT to do. The Capability Platform decides HOW to discover, validate, govern, and execute it.*

**Capability OS** is an enterprise-grade **Universal Agent Capability Platform (UACP)** with clean **Control Plane vs. Data Plane** separation, paired with a flagship **Autonomous AutoML & ML Engineering Agent** powered by LangGraph, FLAML, Optuna, Scikit-learn, XGBoost, LightGBM, CatBoost, Polars, DuckDB, Pandera, SHAP, MLflow, DVC, Prefect 3, and Evidently AI.

---

## Key Capabilities

### 1. Universal Agent Capability Platform (UACP)
- **Control Plane (`apps/api`, `modules/`):** Multi-tenant Capability Registry with immutable semver versions & SHA-256 provenance digests, Hybrid Semantic + Keyword Discovery Engine (strictly permission-filtered before ranking), Approved Package Catalog & Dependency Resolver with CycloneDX SBOM generation, RBAC/ABAC Policy Engine, Fernet-encrypted Credential Vault, Human Approval Gates, Immutable Audit Trail, Operational & Agent Knowledge Memory, Telemetry, and Usage Billing.
- **Universal Adapters (`modules/adapters/`):** `PythonAdapter`, `InternalToolAdapter`, `MCPAdapter`, `OpenAPIAdapter` (imports OpenAPI 3.x specs automatically), `CLIAdapter` (allowlisted binaries only), and `SDKAdapter`.
- **Isolated Data Plane (`modules/runtimes/`, `apps/worker/`):** Isolated Python Subprocess Sandbox (`resource.setrlimit` + stripped env + hard timeouts), Container Runtime boundary, MCP, SSRF-hardened OpenAPI/REST, CLI, and Workflow runtimes.
- **Capability Composition (`modules/composition/`, `modules/workflows/`):** Kahn cycle detection, parallel topological waves, `$inputs.*` / `$steps.<id>.output.*` data bindings, concurrent wave execution, and checkpoint persistence.
- **Framework Independence:** REST + SSE `/api/v1` API, Python `CapabilityOSClient` SDK, `LangGraphDeferredToolkit`, and an official **Model Context Protocol (MCP) Server** (`integrations/mcp/server.py`).

### 2. Autonomous AutoML & ML Engineering Platform (`automl/`)
- **Data Ingestion & Profiling:** Polars / Pandas / DuckDB multi-format ingestion, automatic target & ML problem classification (Binary/Multiclass Classification, Regression, Clustering, Anomaly Detection, Time-Series Forecasting), target leakage detection, and an **Information Sufficiency Gate** that halts cleanly on pure-noise or degenerate datasets.
- **Validation & Feature Engineering:** Pandera dynamic schema validation + leakage-free `AutoMLFeaturePipeline` (imputation, datetime decomposition, skew log1p, ordinal + frequency encoding, numeric ratios/interactions, mutual-information feature selection).
- **Unified `ModelAdapter` Backends:** Scikit-learn (`logistic_regression`, `ridge`, `random_forest`, `extra_trees`, `gradient_boosting`, `kmeans`, `isolation_forest`), XGBoost, LightGBM, CatBoost, **FLAML AutoML**, and **Optuna** TPE hyperparameter tuning with fold-level `MedianPruner`.
- **Autonomous LangGraph Experimentation Loop (`automl/agent/orchestrator.py`):** Dynamically discovers ML capabilities from Capability OS (deferred loading), runs baselines, diagnoses weaknesses, engineers features, runs FLAML & Optuna, verifies once on an untouched holdout test split, computes **SHAP** attributions, logs to **MLflow**, creates **DVC** reproducibility manifests (`dvc.yaml`, `params.yaml`, `dataset.dvc`), respects human approval gates, serves live REST/batch predictions, and monitors **Evidently** covariate/prediction drift with automated retraining triggers.

---

## Documentation Suite (`docs/`)

Full enterprise documentation is available in [`docs/README.md`](./docs/README.md):
- **Business Docs:** [`BRD.md`](./docs/business/BRD.md) · [`PRD.md`](./docs/business/PRD.md) · [`business_case.md`](./docs/business/business_case.md)
- **Concept Docs:** [`vision_and_architecture_philosophy.md`](./docs/concepts/vision_and_architecture_philosophy.md) · [`deferred_discovery_and_capability_os.md`](./docs/concepts/deferred_discovery_and_capability_os.md) · [`autonomous_experimentation_loop.md`](./docs/concepts/autonomous_experimentation_loop.md)
- **Technical Docs:** [`HLD.md`](./docs/technical/HLD.md) · [`LLD.md`](./docs/technical/LLD.md) · [`database_erd_and_schema.md`](./docs/technical/database_erd_and_schema.md) · [`api_specification.md`](./docs/technical/api_specification.md) · [`security_architecture.md`](./docs/technical/security_architecture.md) · [`deployment_and_operations.md`](./docs/technical/deployment_and_operations.md)
- **Governance & Delivery:** [`SOW.md`](./docs/sow/SOW.md) · [`SOP-001`](./docs/sops/SOP-001-capability-onboarding.md) – [`SOP-005`](./docs/sops/SOP-005-security-audit-and-incident-response.md) · [`implementation_plan.md`](./docs/implementation_plan.md)

---

## Quickstart

```bash
# 1. Start the Control Plane API & Model Serving Server
.venv/bin/uvicorn apps.api.main:app --host 0.0.0.0 --port 8000

# 2. Run the Autonomous AutoML CLI directly
.venv/bin/python -m automl.agent.cli --auto-deploy

# 3. Run the End-to-End Platform Demo Script
.venv/bin/python scripts/run_demo_pipeline.py

# 4. Run the Full Automated Verification Suite (Unit, Integration, Contract, Security, E2E)
.venv/bin/pytest -v

# 5. Start the React + TypeScript Enterprise Dashboard (dev mode)
cd apps/dashboard && npm run dev
```
