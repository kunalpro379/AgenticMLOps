# Master Implementation Plan — Capability OS & Autonomous AutoML Platform

**Document ID:** PLAN-UACP-001  
**Version:** 1.0

---

## Phase 1 — Core Foundation (Control Plane, Persistence & Governance)
- [x] Enterprise repository layout (`apps/`, `core/`, `modules/`, `integrations/`, `automl/`, `infrastructure/`, `migrations/`, `tests/`, `deployment/`, `docs/`).
- [ ] Core domain models, enums, execution state machine, exceptions, domain event bus, Pydantic settings, and ABC contracts (`CapabilityAdapter`, `ExecutionRuntime`, `CapabilityRepository`, `ModelAdapter`).
- [ ] SQLAlchemy 2.0 ORM covering all 22 tables (Tenants, Users, Projects, Agents, Sources, Capabilities, Versions, Schemas, Dependencies, Permissions, Connections, Executions, Events, Artifacts, Policies, Approvals, AuditLogs, Workflows, WorkflowRuns, Memory, Billing, AutoMLRuns, DeployedModels, DriftReports) + Alembic migration + PostgreSQL RLS migration SQL.
- [ ] Capability Registry Service with immutable semver versioning and SHA-256 manifest signing/verification.
- [ ] RBAC + ABAC PolicyEngine, Tenant Isolation enforcement, Fernet-encrypted CredentialManager, Human ApprovalManager, and Immutable AuditService.

## Phase 2 — Hybrid Discovery, Adapters & Deferred Loading
- [ ] Hybrid Discovery Engine: TF-IDF cosine semantic similarity + BM25/token keyword scoring + category boost + live Operational Memory reliability/latency ranking, strictly gated by tenant & RBAC/ABAC policy filtering.
- [ ] `AdapterFactory` + 6 source adapters: `PythonAdapter`, `InternalToolAdapter`, `MCPAdapter`, `OpenAPIAdapter` (imports OpenAPI 3.x specs automatically), `CLIAdapter` (allowlisted commands), `SDKAdapter`.
- [ ] `DependencyResolver`: Approved package catalog, version compatibility checks, SBOM generation, runtime image mapping.

## Phase 3 — Execution Engine, Isolated Runtimes & DAG Composition
- [ ] `ExecutionManager`: Full state lifecycle (`PENDING → VALIDATING → WAITING_APPROVAL → QUEUED → PREPARING → RUNNING → SUCCEEDED | FAILED | CANCELLED | TIMED_OUT | REJECTED`), idempotency keys, bounded retries, logs, artifact persistence, usage billing, operational memory feedback.
- [ ] `RuntimeFactory`: Isolated Python Subprocess Sandbox Runtime (stripped env, `resource.setrlimit`, timeout), Docker Container Runtime, MCP Runtime, OpenAPI/REST Runtime (with SSRF/egress domain guard), CLI Runtime, Workflow Runtime.
- [ ] DAG `CapabilityComposer` & `WorkflowExecutor`: Kahn cycle detection, JSONPath node I/O bindings, schema compatibility checks, concurrent wave execution, checkpointing, approval gate pauses.

## Phase 4 — Autonomous AutoML Capability Pack
- [ ] Multi-format Ingestion (`Pandas` / `Polars` / `DuckDB`).
- [ ] Data Profiler + Problem/Target Classifier + **Information Sufficiency & Leakage Gate**.
- [ ] Pandera Dynamic Schema Validator & Data Quality Auditor.
- [ ] Automated Preprocessor, Feature Engineer (datetime, ratios, interactions, skew handling), and Feature Selector.
- [ ] Unified `ModelAdapter` + implementations: `SklearnModelAdapter` (LogReg/RF/ET/GB/Ridge/KMeans/IsolationForest), `XGBoostModelAdapter`, `LightGBMModelAdapter`, `CatBoostModelAdapter`, `FLAMLModelAdapter`, `OptunaTunerAdapter` (pruned HPO), `TimeSeriesModelAdapter`.
- [ ] Evaluation Engine (stratified/k-fold CV, untouched holdout test evaluation, error slicing) + SHAP / Permutation Explainability.
- [ ] MLflow Experiment Tracking & Model Registry + DVC Reproducibility Manifest Generator (`dvc.yaml`, `params.yaml`, dataset SHA-256).
- [ ] Prefect 3 Flow/Task Orchestration Adapter.
- [ ] Live FastAPI Prediction & Batch Scoring Service + Evidently / Statistical Drift Monitor with Automated Retraining Trigger.

## Phase 5 — Autonomous Agent Integration, MCP Server & Enterprise UI
- [ ] Framework-independent `CapabilityOSClient` Agent SDK + `LangGraphAdapter` deferred discovery toolkit.
- [ ] Autonomous LangGraph AutoML Orchestrator (`StateGraph`): Discover → Profile → Sufficiency Gate → Validate → Engineer → Baseline → Diagnose → Tune (FLAML/Optuna) → Converge → Holdout + SHAP → MLflow/DVC → Approval → Deploy → Monitor → Auto-Retrain.
- [ ] Capability OS MCP Server (`integrations/mcp/server.py`) exposing platform tools over Model Context Protocol.
- [ ] FastAPI `/api/v1` API (all Control Plane + AutoML + Model Serving + SSE endpoints) & React + TypeScript Enterprise Dashboard.
- [ ] Dockerfiles, `docker-compose.yml`, Kubernetes manifests, and Terraform config.

## Phase 6 — Comprehensive Automated Verification
- [ ] Unit tests (Manifest signing, Discovery ranking, Dependency resolver, DAG compiler, Policy engine, AutoML sufficiency/profiling).
- [ ] Integration tests (Full FastAPI `/api/v1` API, OpenAPI source import, Workflow DAG execution, Approvals).
- [ ] Contract tests (All 6 CapabilityAdapters & all ModelAdapters conform strictly to interface contracts).
- [ ] Security tests (Tenant isolation escape attempts, RBAC/ABAC denial, SSRF egress blocking, manifest immutability, secret non-leakage).
- [ ] E2E tests (Complete Autonomous AutoML Agent run on Customer Churn Classification, Housing Regression, Pure Noise Rejection, Live Prediction Serving, and Drifted Batch → Automated Retraining trigger!).
