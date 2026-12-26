# Database ERD & Schema Specification

**Document ID:** DB-UACP-001  
**Version:** 1.0  
**Engine:** PostgreSQL 16 + `pgvector` (Production) / SQLite 3 (Local Dev & CI) via SQLAlchemy 2.0 + Alembic

---

## 1. Entity Relationship Diagram

```mermaid
erDiagram
    tenants ||--o{ users : contains
    tenants ||--o{ projects : owns
    tenants ||--o{ capability_sources : configures
    tenants ||--o{ capabilities : registers
    tenants ||--o{ connections : stores
    tenants ||--o{ policies : enforces
    tenants ||--o{ executions : tracks
    tenants ||--o{ workflows : defines
    tenants ||--o{ audit_logs : records
    tenants ||--o{ billing_records : meters
    tenants ||--o{ memory_entries : learns

    projects ||--o{ agents : hosts
    projects ||--o{ automl_runs : tracks

    capability_sources ||--o{ capabilities : provides
    capabilities ||--o{ capability_versions : versions
    capability_versions ||--|| capability_schemas : defines
    capability_versions ||--o{ capability_dependencies : requires
    capability_versions ||--o{ capability_permissions : declares

    capability_versions ||--o{ executions : runs_as
    executions ||--o{ execution_events : emits
    executions ||--o{ execution_artifacts : produces
    executions ||--o{ approvals : gates

    workflows ||--o{ workflow_runs : instantiates
    automl_runs ||--o{ deployed_models : produces
    deployed_models ||--o{ drift_reports : monitored_by
```

---

## 2. Core Table Definitions

| Table | Primary Key | Key Columns | Tenant Isolated |
| :--- | :--- | :--- | :--- |
| `tenants` | `id (UUID)` | `name`, `slug (unique)`, `status`, `plan`, `created_at` | Root |
| `users` | `id (UUID)` | `tenant_id (FK)`, `email`, `role (admin/engineer/viewer/approver)`, `api_key_hash`, `is_active` | Yes |
| `projects` | `id (UUID)` | `tenant_id (FK)`, `name`, `description`, `status` | Yes |
| `agents` | `id (UUID)` | `tenant_id (FK)`, `project_id (FK)`, `name`, `framework`, `config_json`, `attached_capability_ids` | Yes |
| `capability_sources` | `id (UUID)` | `tenant_id (FK)`, `name`, `source_type (python/mcp/openapi/cli/sdk/internal)`, `endpoint`, `config_json`, `status` | Yes |
| `capabilities` | `id (UUID)` | `tenant_id (FK)`, `source_id (FK)`, `name`, `category`, `description`, `tags_json`, `status (active/deprecated/deleted)`, `latest_version`, `embedding_json` | Yes |
| `capability_versions` | `id (UUID)` | `capability_id (FK)`, `version (semver)`, `manifest_json`, `manifest_sha256`, `runtime_type`, `entrypoint`, `limits_json`, `is_immutable`, `created_at` | Via Capability |
| `capability_schemas` | `id (UUID)` | `version_id (FK, unique)`, `input_schema_json`, `output_schema_json` | Via Version |
| `capability_dependencies` | `id (UUID)` | `version_id (FK)`, `package_name`, `version_constraint`, `approved_status` | Via Version |
| `capability_permissions` | `id (UUID)` | `version_id (FK)`, `permission_scope`, `requires_approval` | Via Version |
| `connections` | `id (UUID)` | `tenant_id (FK)`, `name`, `provider`, `secret_ref`, `encrypted_payload`, `allowed_domains_json` | Yes |
| `executions` | `id (UUID)` | `tenant_id (FK)`, `project_id`, `agent_id`, `capability_id`, `capability_version_id`, `idempotency_key`, `status`, `inputs_json`, `output_json`, `metrics_json`, `error_json`, `logs_text`, `retry_count`, `started_at`, `finished_at` | Yes |
| `execution_events` | `id (UUID)` | `execution_id (FK)`, `event_type`, `from_status`, `to_status`, `payload_json`, `timestamp` | Via Execution |
| `execution_artifacts` | `id (UUID)` | `execution_id (FK)`, `name`, `artifact_type`, `object_uri`, `sha256`, `size_bytes`, `metadata_json` | Via Execution |
| `policies` | `id (UUID)` | `tenant_id (FK)`, `name`, `effect (allow/deny/require_approval)`, `roles_json`, `permissions_json`, `categories_json`, `conditions_json`, `priority`, `enabled` | Yes |
| `approvals` | `id (UUID)` | `tenant_id (FK)`, `execution_id (FK)`, `workflow_run_id`, `resource_type`, `resource_id`, `status (pending/approved/rejected)`, `requested_by`, `decided_by`, `reason`, `decided_at` | Yes |
| `audit_logs` | `id (UUID)` | `tenant_id (FK)`, `actor_id`, `actor_role`, `action`, `resource_type`, `resource_id`, `outcome`, `details_json`, `correlation_id`, `timestamp` | Yes (Append-only) |
| `workflows` | `id (UUID)` | `tenant_id (FK)`, `name`, `version`, `description`, `dag_json`, `status` | Yes |
| `workflow_runs` | `id (UUID)` | `tenant_id (FK)`, `workflow_id (FK)`, `status`, `inputs_json`, `node_states_json`, `outputs_json`, `checkpoint_json`, `started_at`, `finished_at` | Yes |
| `memory_entries` | `id (UUID)` | `tenant_id (FK)`, `memory_type (operational/knowledge)`, `key`, `summary`, `payload_json`, `embedding_json`, `reliability_score`, `usage_count` | Yes |
| `billing_records` | `id (UUID)` | `tenant_id (FK)`, `execution_id`, `capability_id`, `compute_units`, `duration_ms`, `estimated_cost_usd`, `timestamp` | Yes |
| `automl_runs` | `id (UUID)` | `tenant_id (FK)`, `project_id`, `dataset_name`, `dataset_uri`, `target_column`, `problem_type`, `status`, `profile_json`, `sufficiency_json`, `leaderboard_json`, `best_model_json`, `explainability_json`, `mlflow_experiment_id`, `mlflow_run_id`, `dvc_manifest_path`, `agent_trace_json`, `approval_id` | Yes |
| `deployed_models` | `id (UUID)` | `tenant_id (FK)`, `automl_run_id (FK)`, `name`, `version`, `problem_type`, `model_artifact_path`, `feature_schema_json`, `reference_stats_json`, `metrics_json`, `status (staging/active/retired)`, `endpoint_path` | Yes |
| `drift_reports` | `id (UUID)` | `tenant_id (FK)`, `deployed_model_id (FK)`, `drift_detected`, `drift_share`, `prediction_drift_score`, `feature_drifts_json`, `retraining_triggered`, `retraining_run_id`, `created_at` | Yes |

---

## 3. PostgreSQL Row-Level Security (RLS) Policy Template

In PostgreSQL production deployments (`migrations/versions/002_enable_rls.sql`), tenant isolation is reinforced at the database layer:
```sql
ALTER TABLE capabilities ENABLE ROW LEVEL SECURITY;
CREATE POLICY tenant_isolation_capabilities ON capabilities
  USING (tenant_id = current_setting('app.current_tenant_id', true));
```
Application repositories also strictly scope every query with `WHERE tenant_id = :tenant_id` so SQLite dev/test and PostgreSQL prod enforce identical multi-tenant boundaries.

---

## 4. Signed Capability Manifest Specification

```yaml
name: automl_train_xgboost
version: 1.0.0
source: python
category: machine_learning.classification
description: Train and cross-validate an XGBoost model through the unified ModelAdapter contract.
tags: [automl, xgboost, gradient-boosting, tabular, classification, regression]
runtime:
  type: python
  image: capability-os/ml-runtime:1.0
  isolated: true
entrypoint: capability_os.automl.models.capabilities:run_xgboost_capability
dependencies:
  - package: xgboost
    constraint: ">=2.0.0"
  - package: scikit-learn
    constraint: ">=1.4.0"
permissions:
  - dataset.read
  - model.write
requires_approval: false
network:
  allowed_domains: []
input_schema:
  type: object
  required: [dataset_path, target_column, problem_type]
  properties:
    dataset_path: { type: string }
    target_column: { type: string }
    problem_type: { type: string }
output_schema:
  type: object
  required: [model_family, cv_score, model_path]
limits:
  timeout_seconds: 600
  memory_mb: 4096
  max_cpu: 2
```
