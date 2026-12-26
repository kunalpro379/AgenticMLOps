"""Core domain value objects, enums, execution contracts, and signed manifests."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class CapabilitySourceType(str, Enum):
    PYTHON = "python"
    INTERNAL = "internal"
    MCP = "mcp"
    OPENAPI = "openapi"
    CLI = "cli"
    SDK = "sdk"


class RuntimeType(str, Enum):
    PYTHON = "python"
    CONTAINER = "container"
    COLAB = "colab"
    MCP = "mcp"
    API = "api"
    CLI = "cli"
    DISTRIBUTED = "distributed"
    WORKFLOW = "workflow"
    AGENT = "agent"


class CapabilityStatus(str, Enum):
    ACTIVE = "active"
    DEPRECATED = "deprecated"
    DELETED = "deleted"


class ExecutionStatus(str, Enum):
    PENDING = "PENDING"
    VALIDATING = "VALIDATING"
    WAITING_APPROVAL = "WAITING_APPROVAL"
    QUEUED = "QUEUED"
    PREPARING = "PREPARING"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    TIMED_OUT = "TIMED_OUT"
    REJECTED = "REJECTED"


TERMINAL_EXECUTION_STATES: frozenset[ExecutionStatus] = frozenset(
    {
        ExecutionStatus.SUCCEEDED,
        ExecutionStatus.FAILED,
        ExecutionStatus.CANCELLED,
        ExecutionStatus.TIMED_OUT,
        ExecutionStatus.REJECTED,
    }
)

VALID_EXECUTION_TRANSITIONS: dict[ExecutionStatus, set[ExecutionStatus]] = {
    ExecutionStatus.PENDING: {
        ExecutionStatus.VALIDATING,
        ExecutionStatus.CANCELLED,
        ExecutionStatus.FAILED,
    },
    ExecutionStatus.VALIDATING: {
        ExecutionStatus.QUEUED,
        ExecutionStatus.WAITING_APPROVAL,
        ExecutionStatus.REJECTED,
        ExecutionStatus.FAILED,
    },
    ExecutionStatus.WAITING_APPROVAL: {
        ExecutionStatus.QUEUED,
        ExecutionStatus.REJECTED,
        ExecutionStatus.CANCELLED,
    },
    ExecutionStatus.QUEUED: {
        ExecutionStatus.PREPARING,
        ExecutionStatus.CANCELLED,
        ExecutionStatus.FAILED,
    },
    ExecutionStatus.PREPARING: {
        ExecutionStatus.RUNNING,
        ExecutionStatus.FAILED,
        ExecutionStatus.CANCELLED,
        ExecutionStatus.TIMED_OUT,
    },
    ExecutionStatus.RUNNING: {
        ExecutionStatus.SUCCEEDED,
        ExecutionStatus.FAILED,
        ExecutionStatus.TIMED_OUT,
        ExecutionStatus.CANCELLED,
    },
}


class ActorRole(str, Enum):
    ADMIN = "admin"
    ENGINEER = "engineer"
    APPROVER = "approver"
    AGENT = "agent"
    VIEWER = "viewer"


class ApprovalStatus(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"


class ProblemType(str, Enum):
    BINARY_CLASSIFICATION = "binary_classification"
    MULTICLASS_CLASSIFICATION = "multiclass_classification"
    REGRESSION = "regression"
    CLUSTERING = "clustering"
    ANOMALY_DETECTION = "anomaly_detection"
    TIME_SERIES_FORECASTING = "time_series_forecasting"


class DependencySpec(BaseModel):
    package: str
    constraint: str = "*"


class RuntimeSpec(BaseModel):
    type: RuntimeType = RuntimeType.PYTHON
    image: str = "capability-os/ml-runtime:1.0"
    isolated: bool = False
    command: list[str] | None = None
    mcp_server_url: str | None = None
    openapi_base_url: str | None = None
    http_method: str | None = None
    http_path: str | None = None


class NetworkSpec(BaseModel):
    allowed_domains: list[str] = Field(default_factory=list)
    allow_egress: bool = False


class ResourceLimits(BaseModel):
    timeout_seconds: int = 300
    memory_mb: int = 2048
    max_cpu: float = 2.0
    max_retries: int = 1


class CapabilityManifest(BaseModel):
    """Canonical immutable capability contract shared across all sources."""

    name: str
    version: str = "1.0.0"
    source: CapabilitySourceType = CapabilitySourceType.PYTHON
    category: str = "general"
    description: str
    tags: list[str] = Field(default_factory=list)
    runtime: RuntimeSpec = Field(default_factory=RuntimeSpec)
    entrypoint: str | None = None
    dependencies: list[DependencySpec] = Field(default_factory=list)
    permissions: list[str] = Field(default_factory=list)
    requires_approval: bool = False
    network: NetworkSpec = Field(default_factory=NetworkSpec)
    input_schema: dict[str, Any] = Field(default_factory=lambda: {"type": "object", "properties": {}})
    output_schema: dict[str, Any] = Field(default_factory=lambda: {"type": "object", "properties": {}})
    limits: ResourceLimits = Field(default_factory=ResourceLimits)
    metadata: dict[str, Any] = Field(default_factory=dict)

    def compute_sha256(self) -> str:
        """Compute deterministic cryptographic provenance digest for immutability verification."""
        canonical = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class ActorContext(BaseModel):
    tenant_id: str
    actor_id: str = "system"
    actor_role: ActorRole = ActorRole.ENGINEER
    project_id: str | None = None
    agent_id: str | None = None
    correlation_id: str | None = None


class ExecutionContext(BaseModel):
    execution_id: str
    tenant_id: str
    actor_id: str
    actor_role: ActorRole
    project_id: str | None = None
    agent_id: str | None = None
    correlation_id: str | None = None
    resolved_credentials: dict[str, str] = Field(default_factory=dict)
    artifact_dir: str = ""
    working_dir: str = ""


class ExecutionRequest(BaseModel):
    execution_id: str
    tenant_id: str
    capability_id: str
    capability_name: str
    version: str
    manifest: CapabilityManifest
    inputs: dict[str, Any] = Field(default_factory=dict)
    timeout: int = 300
    resource_limits: dict[str, Any] = Field(default_factory=dict)
    context: ExecutionContext


class ArtifactRef(BaseModel):
    name: str
    artifact_type: str = "file"
    object_uri: str
    sha256: str = ""
    size_bytes: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


class ExecutionResult(BaseModel):
    execution_id: str
    status: ExecutionStatus
    output: dict[str, Any] = Field(default_factory=dict)
    artifacts: list[ArtifactRef] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)
    logs: list[str] = Field(default_factory=list)
    error: dict[str, Any] | None = None
    finished_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ValidationReport(BaseModel):
    valid: bool
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
