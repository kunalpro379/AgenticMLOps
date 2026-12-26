# Product Requirements Document (PRD)

**Document ID:** PRD-UACP-001  
**Version:** 1.0  
**Product:** Capability OS + Autonomous AutoML Agent Studio

---

## 1. Product Overview

**Capability OS** is delivered as an integrated enterprise product consisting of four cohesive surfaces:
1. **Capability Control Plane API (FastAPI `/api/v1`)** — Registry, Hybrid Discovery, Dependency Resolver, Policy & Approval Engine, Execution Orchestrator, Workflow DAG Engine, Memory & Telemetry, and Live Model Serving.
2. **Execution Data Plane & Adapters** — Isolated Python sandbox runtime, Container runtime, MCP client/server runtime, OpenAPI/REST runtime, CLI runtime, and Prefect/DAG Workflow runtime.
3. **Autonomous AutoML Agent & ML Capability Pack** — LangGraph-powered autonomous ML orchestrator + framework-independent SDK operating strictly via dynamic discovery over modular AutoML capabilities (Ingestion, Profiling, Pandera Validation, Feature Engineering, FLAML, Optuna, Sklearn/XGBoost/LightGBM/CatBoost, SHAP, MLflow, DVC, Serving, Evidently Drift Monitoring).
4. **Enterprise Management Dashboard (React + TypeScript)** — Unified operational console for capability discovery, manifest inspection, autonomous AutoML experiment studio, DAG workflows, model serving & drift testing, approvals, and audit trails.

---

## 2. Target User Personas & Core Journeys

### Persona A: Platform Engineer ("Maya")
- Registers new Python, MCP, OpenAPI, or CLI capabilities via YAML manifests.
- Verifies dependency compatibility and security policies before publishing immutable versions.
- Monitors execution throughput, worker health, and operational memory metrics.

### Persona B: Applied ML Scientist ("Rohan")
- Uploads a tabular dataset (e.g., Customer Churn, Credit Risk, Demand Forecast) into AutoML Studio.
- Launches an autonomous experiment with a time/trial budget and target metric.
- Watches the agent dynamically discover capabilities, profile data, detect issues, compare algorithms, run FLAML + Optuna tuning, verify holdout test performance, and generate SHAP explainability.
- Reviews the winning model card, approves deployment, tests live predictions, and inspects drift monitoring reports.

### Persona C: Enterprise Security Admin ("Elena")
- Defines RBAC/ABAC policies restricting which tenants/roles can execute `model.deploy` or external network capabilities.
- Reviews pending human approval requests for production model promotions.
- Audits every execution, approval decision, and policy evaluation via immutable audit logs.

---

## 3. Functional Requirements Breakdown

### 3.1 Capability Registry & Lifecycle
| ID | Requirement | Priority |
| :--- | :--- | :--- |
| FR-REG-01 | Register capabilities with structured YAML/JSON manifests specifying `name`, `version`, `source`, `category`, `runtime`, `dependencies`, `permissions`, `input_schema`, `output_schema`, `limits`. | P0 |
| FR-REG-02 | Publish immutable capability versions (`POST /api/v1/capabilities/{id}/versions`) with SHA-256 provenance hash verification. | P0 |
| FR-REG-03 | Connect external sources (`POST /api/v1/sources/connect`) including MCP servers, OpenAPI 3.x specs, Python packages, and CLI registries. | P0 |
| FR-REG-04 | Soft-delete/deprecate capabilities without breaking historical execution audit references. | P1 |

### 3.2 Hybrid Discovery & Deferred Tool Loading
| ID | Requirement | Priority |
| :--- | :--- | :--- |
| FR-DIS-01 | Execute hybrid search combining keyword scoring and semantic vector similarity over descriptions, categories, and tags (`POST /api/v1/discovery/search`). | P0 |
| FR-DIS-02 | Strictly filter search results by tenant scope, RBAC/ABAC permissions, runtime availability, and status (`ACTIVE`) BEFORE ranking. | P0 |
| FR-DIS-03 | Rank candidates by weighted composite score: semantic relevance, exact match, schema compatibility, historical reliability (success rate), and latency. | P0 |
| FR-DIS-04 | Support deferred tool loading in the Agent SDK: agents search with natural-language intent and load only the top-K matching capability schemas on demand. | P0 |

### 3.3 Dependency Resolution & Isolated Execution
| ID | Requirement | Priority |
| :--- | :--- | :--- |
| FR-EXE-01 | Resolve dependencies against an approved package catalog, detect version conflicts, and select an approved runtime image/environment (`POST /api/v1/dependencies/resolve`). | P0 |
| FR-EXE-02 | Execute capabilities asynchronously or synchronously via unified `ExecutionRequest` → `ExecutionResult` contract with states `PENDING → VALIDATING → QUEUED → PREPARING → RUNNING → SUCCEEDED | FAILED | CANCELLED | TIMED_OUT | REJECTED`. | P0 |
| FR-EXE-03 | Support idempotency keys (`Idempotency-Key` header or payload field), bounded retries, cancellation (`POST /api/v1/executions/{id}/cancel`), live log retrieval, and SSE streaming. | P0 |
| FR-EXE-04 | Isolate Python capability execution in a dedicated sandboxed subprocess (or Docker container runtime when enabled) with timeout and memory limits; never run untrusted user code in-process. | P0 |

### 3.4 Capability Composition & Workflows
| ID | Requirement | Priority |
| :--- | :--- | :--- |
| FR-WFL-01 | Define multi-step capability DAGs (`POST /api/v1/workflows`) with explicit node dependencies and input/output bindings. | P0 |
| FR-WFL-02 | Validate DAGs at compile time: detect cycles, verify referenced capabilities exist, and validate inter-node schema compatibility. | P0 |
| FR-WFL-03 | Execute independent DAG branches concurrently, persist per-node checkpoints, support failure recovery, and pause on human approval gates. | P0 |

### 3.5 Autonomous AutoML Agent & ML Lifecycle
| ID | Requirement | Priority |
| :--- | :--- | :--- |
| FR-ML-01 | Automatically detect target column (when not provided), feature types, problem type (binary classification, multiclass classification, regression, clustering, anomaly detection, time-series forecasting), and primary evaluation metric. | P0 |
| FR-ML-02 | Compute an **Information Sufficiency Score** (row count, target entropy/variance, baseline signal vs. dummy predictor, leakage flags) and halt cleanly with actionable diagnostics if a dataset lacks learnable signal. | P0 |
| FR-ML-03 | Perform automated Pandera schema validation, missing-value imputation, categorical encoding, scaling, datetime/interaction feature engineering, and feature selection. | P0 |
| FR-ML-04 | Train and cross-validate multiple model families through unified `ModelAdapter` backends: Logistic/Ridge/RandomForest/ExtraTrees (Sklearn), XGBoost, LightGBM, CatBoost, FLAML AutoML, and Optuna hyperparameter optimization with trial pruning. | P0 |
| FR-ML-05 | Implement an autonomous LangGraph reasoning loop that reads MLflow experiment history, diagnoses model weaknesses (overfitting, class imbalance, high error slices), proposes targeted next experiments (feature engineering round, Optuna tuning, threshold optimization), and terminates when marginal gain < threshold or budget exhausted. | P0 |
| FR-ML-06 | Evaluate the winning candidate once on an untouched holdout test split, compute SHAP / permutation feature importances, and generate error analysis. | P0 |
| FR-ML-07 | Persist all experiment runs, metrics, params, and model artifacts in MLflow and generate DVC data/pipeline versioning manifests (`dvc.yaml`, content hashes). | P0 |
| FR-ML-08 | Deploy approved models to live REST prediction (`/api/v1/models/{id}/predict`) and batch scoring (`/api/v1/models/{id}/predict/batch`) endpoints. | P0 |
| FR-ML-09 | Run Evidently + statistical drift detection (KS, PSI, Chi-Square, prediction shift) comparing reference training data against incoming production batches and automatically trigger a governed retraining workflow when drift exceeds threshold. | P0 |

---

## 4. Non-Functional Requirements Summary
- **API Latency:** Metadata & registry operations p95 < 300ms; hybrid discovery p95 < 1000ms.
- **Reliability:** Durable state transitions in SQL DB, idempotent execution requests, automatic retry with exponential backoff.
- **Observability:** Correlation IDs on every HTTP response, structured JSON logs, execution telemetry (success rate, p50/p95 latency, cost metrics).
- **Security:** Multi-tenant scoping on all queries, RBAC/ABAC policy engine, immutable audit logs, zero plaintext secret leakage.
