# API Specification — Capability OS (`/api/v1`)

**Document ID:** API-UACP-001  
**Version:** 1.0  
**Base URL:** `/api/v1`  
**OpenAPI Spec:** Automatically served at `/openapi.json` and `/docs`

---

## 1. Authentication, Tenant Context & Common Headers

Every `/api/v1` request accepts:
- `X-Tenant-ID`: Tenant UUID or slug (defaults to configured default tenant in local dev mode when auth bypass is disabled for demos, strictly verified when API keys are active).
- `X-Actor-ID`: User or Agent identifier.
- `X-Actor-Role`: `admin`, `engineer`, `approver`, `agent`, `viewer`.
- `X-API-Key`: Optional tenant-scoped API key verified against SHA-256 hash in `users`.
- `X-Correlation-ID`: Request correlation ID (auto-generated if omitted and echoed in response headers).
- `Idempotency-Key`: Ensures duplicate `POST /executions` submissions return the existing execution without double execution.

---

## 2. Core Capability Control Plane Endpoints

| Method | Endpoint | Purpose | Status Codes |
| :--- | :--- | :--- | :--- |
| `GET` | `/api/v1/health` | Service liveness & readiness status | `200` |
| `POST` | `/api/v1/tenants` | Create tenant & bootstrap default project | `201` |
| `GET` | `/api/v1/tenants` | List tenants | `200` |
| `POST` | `/api/v1/capabilities/register` | Register a new capability from YAML/JSON manifest | `201`, `400`, `409` |
| `GET` | `/api/v1/capabilities` | List capabilities (pagination, category, source, status filters) | `200` |
| `GET` | `/api/v1/capabilities/search` | Quick keyword/semantic capability search (`?q=...`) | `200` |
| `GET` | `/api/v1/capabilities/{id}` | Full capability metadata, latest signed manifest & schemas | `200`, `404` |
| `POST` | `/api/v1/capabilities/{id}/versions` | Publish an immutable new semver version | `201`, `409` |
| `POST` | `/api/v1/sources/connect` | Connect & auto-discover tools from MCP, OpenAPI, Python, or CLI source | `201` |
| `GET` | `/api/v1/sources` | List connected capability sources | `200` |
| `POST` | `/api/v1/discovery/search` | Hybrid semantic + keyword discovery with strict permission filtering & ranking | `200` |
| `POST` | `/api/v1/dependencies/resolve` | Resolve dependencies against approved catalog & select runtime image | `200`, `422` |
| `POST` | `/api/v1/executions` | Submit execution (`sync=false` → `202 Accepted`; `sync=true` → `200 OK`) | `200`, `202`, `403`, `422` |
| `GET` | `/api/v1/executions` | List executions with filters | `200` |
| `GET` | `/api/v1/executions/{id}` | Get execution status, output, metrics, artifacts & state events | `200`, `404` |
| `POST` | `/api/v1/executions/{id}/cancel` | Cancel pending/running execution | `200`, `409` |
| `GET` | `/api/v1/executions/{id}/logs` | Retrieve execution stdout/stderr/event logs | `200` |
| `GET` | `/api/v1/executions/{id}/stream` | Server-Sent Events (SSE) stream of live execution state changes | `200` (`text/event-stream`) |
| `POST` | `/api/v1/workflows` | Compile, validate (DAG/cycles/schemas) & register workflow | `201`, `422` |
| `GET` | `/api/v1/workflows` | List registered workflows | `200` |
| `POST` | `/api/v1/workflows/{id}/run` | Execute workflow DAG (concurrent waves + checkpoints) | `200`, `202` |
| `GET` | `/api/v1/workflows/{id}/runs` | Retrieve workflow run history & node checkpoints | `200` |
| `POST` | `/api/v1/agents` | Register an agent under a project | `201` |
| `POST` | `/api/v1/agents/{id}/capabilities` | Attach approved capabilities to an agent | `200` |
| `GET` | `/api/v1/agents/{id}/capabilities` | List capabilities attached to an agent | `200` |
| `GET` | `/api/v1/approvals` | List pending & decided approval requests | `200` |
| `POST` | `/api/v1/approvals/{id}/decision` | Approve or reject a gated execution/deployment | `200`, `403` |
| `GET` | `/api/v1/policies` / `POST /api/v1/policies` | List / create RBAC+ABAC governance policies | `200`, `201` |
| `GET` | `/api/v1/audit-logs` | Query immutable audit trail | `200` |
| `GET` | `/api/v1/observability/metrics` | Platform telemetry, reliability rates, p50/p95 latencies, usage/billing | `200` |

---

## 3. Autonomous AutoML & Live Model Serving Endpoints

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/api/v1/automl/datasets` | List available uploaded & built-in sample datasets |
| `POST` | `/api/v1/automl/datasets/upload` | Upload CSV/Parquet/JSON dataset for autonomous experimentation |
| `POST` | `/api/v1/automl/runs` | Launch the Autonomous LangGraph AutoML Agent end-to-end |
| `GET` | `/api/v1/automl/runs` | List all autonomous AutoML runs & leaderboard summaries |
| `GET` | `/api/v1/automl/runs/{run_id}` | Full AutoML run detail: profile, sufficiency, CV/FLAML/Optuna leaderboard, holdout metrics, SHAP, MLflow/DVC refs, agent reasoning trace |
| `POST` | `/api/v1/automl/runs/{run_id}/deploy` | Promote & deploy winning model (respects human approval gate) |
| `GET` | `/api/v1/models` | List all deployed models & serving endpoints |
| `POST` | `/api/v1/models/{model_id}/predict` | Real-time JSON inference against deployed model |
| `POST` | `/api/v1/models/{model_id}/predict/batch` | Batch scoring over CSV/JSON records |
| `POST` | `/api/v1/models/{model_id}/monitor/drift` | Run Evidently + statistical drift analysis on production batch & auto-trigger retraining if breached |
| `GET` | `/api/v1/models/{model_id}/drift-reports` | Retrieve historical drift monitoring reports |

---

## 4. Standardized Error Envelope

```json
{
  "error": {
    "code": "POLICY_DENIED",
    "message": "Actor role 'viewer' lacks required permission 'model.deploy'",
    "correlation_id": "req_9f21a4b2",
    "details": { "required_permissions": ["model.deploy"] }
  }
}
```
