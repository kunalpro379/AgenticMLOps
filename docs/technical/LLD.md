# Low-Level Design (LLD) — Capability OS & Autonomous AutoML

**Document ID:** LLD-UACP-001  
**Version:** 1.0

---

## 1. Repository & Package Layout

```text
capability_os/
├── apps/
│   ├── api/                 # FastAPI app, dependency injection, v1 routers, SSE, serving
│   ├── worker/              # Background execution worker pool & retry/reconciliation loop
│   └── dashboard/           # React + TypeScript + Vite Enterprise Console
├── core/
│   ├── config/              # Pydantic Settings (DB, artifacts, MLflow, security, budgets)
│   ├── domain/              # Core value objects, enums, execution state machine, manifests
│   ├── events/              # Typed domain event bus (Execution*, Approval*, Drift*)
│   ├── exceptions/          # Structured domain exception hierarchy with HTTP/error codes
│   └── interfaces/          # ABC contracts: CapabilityAdapter, ExecutionRuntime, CapabilityRepository, ModelAdapter
├── modules/
│   ├── capabilities/        # Registry service, version manager, manifest signer & validator
│   ├── discovery/           # Hybrid semantic (TF-IDF/vector) + keyword search, policy filter, ranker
│   ├── adapters/            # AdapterFactory & source adapters (Python, Internal, MCP, OpenAPI, CLI, SDK)
│   ├── dependencies/        # Approved package catalog, constraint solver, SBOM & image selector
│   ├── execution/           # ExecutionManager, idempotency, retries, timeout/cancel, artifacts
│   ├── runtimes/            # RuntimeFactory: PythonSandbox, Container, MCP, API, CLI, Workflow
│   ├── composition/         # DAG compiler, cycle detection, schema compatibility validator
│   ├── workflows/           # Workflow service, concurrent DAG executor, checkpointing, approval pause
│   ├── security/            # Authentication (API key/JWT/tenant ctx), RBAC+ABAC PolicyEngine, AuditService
│   ├── credentials/         # Encrypted secret reference vault (zero-leak secret injection)
│   ├── approvals/           # Human-in-the-loop approval lifecycle manager
│   ├── memory/              # OperationalMemory (reliability/latency) + AgentKnowledgeMemory (templates)
│   ├── observability/       # ExecutionTelemetry, p50/p95 latency, Prometheus-compatible metrics
│   └── billing/             # Usage metering & tenant quota enforcement
├── integrations/
│   ├── mcp/                 # MCP client connector + Capability OS MCP server
│   ├── openapi/             # OpenAPI 3.x parser -> automatic capability generation
│   ├── python/              # Python callable discovery & JSON schema extractor
│   ├── cli/                 # Allowlisted CLI wrapper & flag validator
│   ├── langgraph/           # LangGraph tool bridge & deferred discovery toolkit
│   └── external/            # Framework-independent Python Agent SDK
├── automl/
│   ├── ingestion/           # Pandas / Polars / DuckDB multi-format data loader
│   ├── profiling/           # Schema inference, target & problem classifier, Information Sufficiency Gate
│   ├── validation/          # Pandera dynamic schema validation, leakage & outlier checks
│   ├── preprocessing/       # Automated imputation, encoding, scaling, imbalance handling
│   ├── feature_engineering/ # Datetime decomposition, numeric interactions/ratios, skew transforms
│   ├── feature_selection/   # Variance, correlation, mutual info & importance pruning
│   ├── models/              # Unified ModelAdapter + Sklearn, XGBoost, LightGBM, CatBoost, FLAML, TimeSeries
│   ├── tuning/              # Optuna HPO with MedianPruner/SuccessiveHalving + custom objectives
│   ├── evaluation/          # Cross-validation, holdout test eval, error slicing
│   ├── explainability/      # SHAP Tree/Kernel explainer + permutation importance fallback
│   ├── tracking/            # MLflow experiment tracking + local summary index
│   ├── registry/            # MLflow Model Registry + DVC data/pipeline versioning manifests
│   ├── orchestration/       # Prefect 3 flow/task adapter + UACP DAG bridge
│   ├── deployment/          # Live REST prediction service & batch scoring pipeline
│   ├── monitoring/          # Evidently + KS/PSI/Chi-square drift monitor & auto-retrain trigger
│   └── agent/               # Autonomous LangGraph AutoML Orchestrator & capability bootstrapper
├── infrastructure/
│   ├── database/            # SQLAlchemy 2 ORM models, session factory, tenant-scoped base repo
│   ├── cache/               # TTL cache interface (Redis / in-memory)
│   ├── storage/             # Artifact blob store (Local FS / S3-compatible interface)
│   ├── messaging/           # Async event & execution queue
│   └── telemetry/           # Correlation ID middleware & structured logger
├── migrations/              # Alembic migration scripts
├── deployment/              # Dockerfiles, docker-compose.yml, Kubernetes manifests, Terraform
├── docs/                    # Complete Business, Concept, Technical, SOW, SOP documentation
└── tests/                   # unit, integration, contract, security, e2e suites
```

---

## 2. Core Abstract Contracts (`core/interfaces/`)

### 2.1 Universal Capability Interfaces
```python
class CapabilityAdapter(ABC):
    @abstractmethod
    def source_type(self) -> CapabilitySourceType: ...
    @abstractmethod
    def discover(self, source_config: dict[str, Any]) -> list[CapabilityManifest]: ...
    @abstractmethod
    def validate(self, manifest: CapabilityManifest) -> ValidationReport: ...
    @abstractmethod
    def execute(self, manifest: CapabilityManifest, inputs: dict[str, Any], context: ExecutionContext) -> dict[str, Any]: ...

class ExecutionRuntime(ABC):
    @abstractmethod
    def runtime_type(self) -> RuntimeType: ...
    @abstractmethod
    def prepare(self, manifest: CapabilityManifest, context: ExecutionContext) -> PreparedEnvironment: ...
    @abstractmethod
    def execute(self, request: ExecutionRequest, env: PreparedEnvironment) -> ExecutionResult: ...
    @abstractmethod
    def terminate(self, execution_id: str) -> bool: ...

class CapabilityRepository(ABC):
    @abstractmethod
    def register(self, tenant_id: str, manifest: CapabilityManifest, source_id: str | None) -> CapabilityRecord: ...
    @abstractmethod
    def get(self, tenant_id: str, capability_id: str, version: str | None = None) -> CapabilityRecord | None: ...
    @abstractmethod
    def search(self, tenant_id: str, query: str, category: str | None = None) -> list[CapabilityRecord]: ...
```

### 2.2 Unified `ModelAdapter` Interface (`automl/models/base.py`)
```python
class ModelAdapter(ABC):
    @property
    @abstractmethod
    def family_name(self) -> str: ...
    @abstractmethod
    def supports(self, problem_type: ProblemType) -> bool: ...
    @abstractmethod
    def fit(self, X_train, y_train, problem_type: ProblemType, params: dict | None = None, time_budget: int | None = None) -> FittedModelArtifact: ...
    @abstractmethod
    def predict(self, model: Any, X) -> np.ndarray: ...
    @abstractmethod
    def predict_proba(self, model: Any, X) -> np.ndarray | None: ...
    @abstractmethod
    def feature_importances(self, model: Any, feature_names: list[str]) -> dict[str, float]: ...
```

---

## 3. Execution State Machine (`core/domain/execution.py`)

```mermaid
stateDiagram-v2
    [*] --> PENDING
    PENDING --> VALIDATING
    VALIDATING --> REJECTED: Policy/Schema/Quota failure
    VALIDATING --> WAITING_APPROVAL: Sensitive capability requires approval
    WAITING_APPROVAL --> QUEUED: Approved by authorized human
    WAITING_APPROVAL --> REJECTED: Rejected by human
    VALIDATING --> QUEUED: Authorized immediately
    QUEUED --> PREPARING
    QUEUED --> CANCELLED
    PREPARING --> RUNNING
    PREPARING --> FAILED: Dependency/Env error
    RUNNING --> SUCCEEDED
    RUNNING --> FAILED: Error after max retries
    RUNNING --> TIMED_OUT: Timeout exceeded
    RUNNING --> CANCELLED: Cancel requested
```

Every transition is persisted in `executions` and appended as an immutable row in `execution_events`.

---

## 4. DAG Composition & Checkpointing (`modules/composition` + `modules/workflows`)

1. **Graph Validation:** Uses Kahn's topological sort algorithm to detect cycles and compute parallel execution layers (waves).
2. **Inter-Node Schema Binding:** Supports explicit JSONPath-style input mappings (`"$steps.profile.output.target_column"` or `"$inputs.dataset_path"`) and validates static type compatibility against target node `input_schema`.
3. **Concurrent Execution:** Nodes within the same topological wave run concurrently via `asyncio.gather` / `ThreadPoolExecutor` while respecting per-node retry policies.
4. **Checkpointing & Resume:** Each node completion checkpoints `node_states` to the `workflow_runs` table, enabling safe resumption after crashes or human approval pauses.

---

## 5. Python Subprocess Sandbox Isolation

For `RuntimeType.PYTHON` capabilities marked `isolated=True`:
- Control Plane serializes `inputs`, `entrypoint`, and safe working directory paths into a temporary JSON envelope.
- Worker spawns a fresh child Python process (`subprocess.run`) with stripped environment variables (no parent secrets or DB URLs leaked), memory/CPU soft limits via `resource.setrlimit`, and hard `timeout_seconds`.
- Child executes only verified, registered module entrypoints (no arbitrary `eval` of prompt text) and writes normalized JSON output to an output channel.
- Parent parses output, validates it against `manifest.output_schema`, collects artifact references, and cleans up temporary scratch files.
