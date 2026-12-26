# Statement of Work (SOW)

**Document ID:** SOW-UACP-2026-01  
**Project Name:** Capability OS — Universal Agent Capability Platform (UACP) & Autonomous AutoML Engineering Platform  
**Effective Date:** December 26, 2026  
**Delivery Model:** Full-Lifecycle Architecture, Implementation, Verification & Operational Enablement

---

## 1. Purpose & Scope of Work

This Statement of Work defines the engineering deliverables, architectural milestones, technical standards, and acceptance criteria for building **Capability OS**—an enterprise-grade Universal Agent Capability Platform—together with its flagship **Autonomous AutoML & ML Engineering Agent** and **Enterprise Management Dashboard**.

### 1.1 In-Scope Deliverables
1. **Enterprise Documentation Suite:** BRD, PRD, Business Case, Concept Docs, HLD, LLD, Database ERD/Schema, API Spec, Security Architecture, Deployment Guide, SOW, 5 Operational SOPs, and Master Implementation Plan.
2. **UACP Control Plane:** Multi-tenant Registry, Immutable Signed Capability Manifests, Hybrid Semantic + Keyword Discovery Engine, Dependency Resolver, RBAC/ABAC Policy Engine, Credential Vault, Human Approval Manager, DAG Composition & Workflow Engine, Operational/Knowledge Memory, Telemetry, Usage Metering, and FastAPI `/api/v1` API with SSE streaming.
3. **UACP Execution Data Plane & Adapters:** `AdapterFactory` (`PythonAdapter`, `InternalToolAdapter`, `MCPAdapter`, `OpenAPIAdapter`, `CLIAdapter`, `SDKAdapter`), `RuntimeFactory` (Isolated Python Subprocess Sandbox, Docker Container Runtime, MCP Runtime, API Runtime, CLI Runtime, Prefect/Workflow Runtime), plus a Capability OS MCP Server and LangGraph/Python Agent SDK.
4. **Autonomous AutoML Capability Pack & LangGraph Orchestrator:**
   - Ingestion (Pandas/Polars/DuckDB), Profiling & Problem/Target Detection, Information Sufficiency & Leakage Gate, Pandera Validation.
   - Automated Preprocessing, Feature Engineering & Feature Selection.
   - Unified `ModelAdapter` supporting Scikit-learn, XGBoost, LightGBM, CatBoost, FLAML AutoML, Optuna HPO with trial pruning, and Time-Series Forecasting.
   - Cross-Validation, Untouched Holdout Test Verification, Error Analysis & SHAP Explainability.
   - MLflow Experiment Tracking & Model Registry, DVC Reproducibility Manifests, Prefect Workflow Adapter.
   - Live REST & Batch Model Serving plus Evidently/Statistical Drift Detection with Automated Retraining Trigger.
5. **Enterprise Management Dashboard:** React + TypeScript + Vite web application providing full interactive control over Capability Discovery, AutoML Studio, DAG Workflows, Model Serving, Drift Monitoring, Approvals, and Audit Logs.
6. **Production Deployment Artifacts:** Dockerfiles, `docker-compose.yml`, Kubernetes manifests, NetworkPolicy, HPA, and Terraform skeleton.
7. **Automated Verification Suite:** Unit, Integration, Contract, Security (Tenant Isolation & Policy Enforcement), and End-to-End Autonomous AutoML + Drift Retraining tests.

### 1.2 Out-of-Scope (Future Phase Extensions)
- Multi-region active-active cloud cluster provisioning against live customer cloud accounts.
- Unstructured GPU vision/LLM fine-tuning cluster scheduling (adapter interface is provided for seamless plug-in).

---

## 2. Milestones & Acceptance Criteria

| Milestone | Deliverable | Objective Acceptance Criteria |
| :--- | :--- | :--- |
| **M1: Governance & Design Blueprint** | Complete `docs/` suite (BRD, PRD, Concept, HLD, LLD, DB, API, Security, SOW, SOPs, Plan) | Every architectural requirement, ERD table, API endpoint, and security invariant is documented and cross-linked. |
| **M2: UACP Core Control Plane** | Registry, Persistence, Security/RBAC/ABAC, Approvals, Audit, Credentials, Memory | Multi-tenant CRUD passes unit & security isolation tests; immutable manifest SHA-256 verification enforced; unauthorized roles denied with audit entry. |
| **M3: Discovery, Adapters, Runtimes & Composition** | Hybrid Discovery, 6 Adapters, Isolated Runtimes, DAG Compiler & Concurrent Executor | Deferred discovery filters by permission before ranking; isolated subprocess sandbox executes with timeout & clean env; DAG detects cycles and executes parallel branches with checkpoints. |
| **M4: AutoML Capability Pack** | All ML capabilities + `ModelAdapter` backends (FLAML, Optuna, Sklearn, XGBoost, LightGBM, CatBoost, SHAP, MLflow, DVC, Evidently, Prefect) | Every capability registered via signed manifest; sufficiency gate rejects pure-noise data; FLAML & Optuna produce tracked MLflow runs & DVC manifests. |
| **M5: Autonomous LangGraph Agent & MCP** | Autonomous ML Orchestrator Agent + MCP Server + SDK | Agent autonomously runs Discover → Profile → Validate → Engineer → Baseline → Diagnose → Tune → Holdout → SHAP → Register → Approval → Deploy → Monitor → Auto-Retrain on real datasets. |
| **M6: Full API, React Dashboard & Deployment** | FastAPI `/api/v1`, Live Serving, React+TS UI, Docker/K8s/Terraform | React dashboard compiles cleanly with `tsc` & `vite build`; all `/api/v1` endpoints respond according to OpenAPI contract; Docker/K8s configs validated. |
| **M7: Final Sign-Off & QA** | Comprehensive `pytest` suite (Unit, Integration, Contract, Security, E2E) | 100% test pass rate across all test suites with real end-to-end ML pipeline execution verified. |

---

## 3. Roles & Responsibilities (RACI)

| Workstream | Platform Lead | ML Engineering | Security / Compliance | SRE / DevOps |
| :--- | :---: | :---: | :---: | :---: |
| Control Plane & Discovery | **R/A** | C | C | I |
| AutoML Capabilities & Agent | C | **R/A** | I | I |
| RBAC/ABAC, Approvals & Audit | C | I | **R/A** | C |
| Docker/K8s/Observability | C | I | C | **R/A** |

---

## 4. Assumptions & Risk Mitigation

| Risk | Severity | Mitigation |
| :--- | :---: | :--- |
| Dependency version conflicts across ML libraries (FLAML/Optuna/Evidently/MLflow/Prefect) | High | Isolated `uv` virtual environment with pinned compatible version ranges and graceful adapter fallbacks. |
| Untrusted tool inputs attempting privilege escalation | Critical | Permission-first discovery, immutable manifests, sandboxed subprocess execution, and automated security test suite. |
| Overfitting or meaningless AutoML models on noisy datasets | High | Mandatory Information Sufficiency Gate + untouched holdout test evaluation + human approval gate before production deployment. |
