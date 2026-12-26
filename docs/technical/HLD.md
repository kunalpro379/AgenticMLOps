# High-Level Design (HLD) — Capability OS & Autonomous AutoML Platform

**Document ID:** HLD-UACP-001  
**Version:** 1.0  
**Architecture Style:** Modular Monolith Control Plane + Isolated Execution Data Plane Workers

---

## 1. System Context & Layered Architecture

```mermaid
flowchart TB
    subgraph Clients["Consumers & Agent Frameworks"]
        UI["React + TypeScript Management Dashboard"]
        LG["Autonomous AutoML Agent (LangGraph)"]
        MCPC["External MCP Clients (IDE / Claude / Custom)"]
        SDK["Framework-Independent Python Agent SDK"]
    end

    subgraph Edge["API Gateway & Integration Layer"]
        API["FastAPI Control Plane (/api/v1) + SSE + OpenAPI"]
        MCPS["Capability OS MCP Server"]
        SERV["Model Serving & Batch Inference Router"]
    end

    subgraph ControlPlane["Capability Control Plane (Modular Monolith)"]
        REG["Capability Registry & Version Manager"]
        DISC["Hybrid Semantic + Keyword Discovery Engine"]
        DEP["Dependency Resolver & Package Policy Catalog"]
        POL["Security, RBAC/ABAC Policy & Approval Engine"]
        COMP["DAG Capability Composition & Workflow Engine"]
        MEM["Operational & Agent Knowledge Memory"]
        OBS["Telemetry, Metrics & Usage/Billing Tracker"]
    end

    subgraph DataPlane["Execution Data Plane (Isolated Runtimes)"]
        PYR["Sandboxed Python Subprocess Runtime"]
        CNTR["Docker Container Runtime"]
        MCPR["MCP Client Connector Runtime"]
        APIR["OpenAPI / REST Connector Runtime"]
        CLIR["Allowlisted CLI Runtime"]
        WFLR["Prefect / DAG Workflow Runtime"]
    end

    subgraph AutoMLPack["Autonomous AutoML Capability Pack"]
        PROF["Ingestion, Profiling, Sufficiency & Pandera Validation"]
        FE["Automated Preprocessing & Feature Engineering"]
        TRAIN["Unified ModelAdapters (FLAML, Optuna, Sklearn, XGBoost, LightGBM, CatBoost)"]
        EXP["Evaluation, Error Analysis & SHAP Explainability"]
        MLOPS["MLflow Tracking/Registry + DVC Versioning + Evidently Drift Monitor"]
    end

    subgraph Infra["Persistence & Infrastructure"]
        DB["PostgreSQL + pgvector (SQLite in Dev/Test)"]
        CACHE["Redis Cache / Rate Limiter (In-Memory Fallback)"]
        OBJ["Object / Artifact Store (S3 / MinIO / Local FS)"]
        MSG["Event Bus / Job Queue (NATS JetStream / Async Worker Queue)"]
    end

    Clients --> Edge
    Edge --> ControlPlane
    ControlPlane --> DataPlane
    DataPlane --> AutoMLPack
    ControlPlane --> Infra
    DataPlane --> Infra
```

---

## 2. Control Plane vs. Data Plane Responsibilities

| Plane | Owned Responsibilities | Prohibited Responsibilities |
| :--- | :--- | :--- |
| **Control Plane** | Tenant/Project/Agent management, Capability Registry & signed manifests, Hybrid Discovery, Dependency Resolution, RBAC/ABAC policy decisions, Human Approvals, DAG Compilation, Audit Logging, Billing/Telemetry | Direct execution of untrusted code, dynamic `pip install` inside API process, heavy model training inside web workers |
| **Data Plane** | Sandboxed runtime preparation, resource-bounded execution, MCP/API/CLI invocation, ML training & HPO jobs, artifact generation, heartbeats, cancellation & timeout enforcement | Direct mutation of policy/RBAC tables, cross-tenant credential enumeration, modifying signed capability manifests |

---

## 3. Frozen Technology Stack Decisions

| Layer | Production Choice | Dev/Local Choice (Zero-Friction) |
| :--- | :--- | :--- |
| **Control Plane API** | Python 3.12 + FastAPI + Uvicorn | Same |
| **Management Frontend** | React 19 + TypeScript + Vite + Vanilla CSS | Same |
| **Agent Orchestration** | LangGraph (`StateGraph`) + Framework-independent SDK | Same |
| **External Tool Protocol** | Official MCP Python SDK (`mcp`) | Same |
| **Primary Registry DB** | PostgreSQL 16 + `pgvector` + SQLAlchemy 2 + Alembic | SQLite + SQLAlchemy 2 (auto-migrated) |
| **Cache & Broker** | Redis + NATS JetStream | In-process TTL cache + async worker queue |
| **Object & Artifact Storage** | S3 / MinIO | Local structured artifact store (`data/artifacts/`) |
| **Container / Compute** | Docker / Kubernetes + Ray workers | Isolated Python subprocess sandbox + optional Docker |
| **Workflow Engine** | Temporal / Prefect 3 adapter | Prefect 3 adapter + native DAG executor |
| **AutoML & ML Stack** | FLAML, Optuna, Scikit-learn, XGBoost, LightGBM, CatBoost, Polars, DuckDB, Pandera, SHAP | Same (all installed & verified) |
| **MLOps & Monitoring** | MLflow, DVC, Evidently | Same (file-backed MLflow store + DVC manifests + Evidently) |
| **Observability** | OpenTelemetry + Prometheus + Grafana | Structured JSON telemetry + `/api/v1/observability/metrics` |

---

## 4. Scaling & Workload Isolation Topology

- **Stateless Control Plane Replicas:** Horizontally scaled behind API Gateway on HTTP request throughput and p95 latency (< 300ms).
- **Lightweight Execution Pool:** Handles REST/OpenAPI, MCP, and fast profiling tasks.
- **ML Compute Pool:** Dedicated CPU/GPU workers for FLAML, Optuna, XGBoost/LightGBM/CatBoost, and SHAP workloads; strictly separated from API traffic.
- **Model Serving Pool:** Dedicated low-latency prediction workers loading versioned MLflow artifacts.
