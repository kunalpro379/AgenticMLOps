"""Pydantic request and response schemas for Capability OS /api/v1 endpoints."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from core.domain.models import ApprovalStatus


class TenantCreateRequest(BaseModel):
    name: str
    slug: str
    plan: str = "enterprise"


class CapabilityRegisterRequest(BaseModel):
    manifest: dict[str, Any] | str
    source_id: str | None = None
    upsert: bool = False


class CapabilityVersionPublishRequest(BaseModel):
    manifest: dict[str, Any] | str


class SourceConnectRequest(BaseModel):
    name: str
    source_type: str
    endpoint: str = ""
    config: dict[str, Any] = Field(default_factory=dict)
    auto_discover: bool = True


class DiscoverySearchRequest(BaseModel):
    query: str = ""
    category: str | None = None
    source_type: str | None = None
    runtime_type: str | None = None
    required_inputs: list[str] | None = None
    top_k: int = 10
    include_full_schema: bool = False


class DependencyResolveRequest(BaseModel):
    dependencies: list[dict[str, str]]
    strict_catalog: bool = True


class ExecutionCreateRequest(BaseModel):
    capability: str
    version: str | None = None
    inputs: dict[str, Any] = Field(default_factory=dict)
    idempotency_key: str | None = None
    secret_refs: list[str] = Field(default_factory=list)
    sync: bool = True


class WorkflowCreateRequest(BaseModel):
    name: str
    version: str = "1.0.0"
    description: str = ""
    dag: dict[str, Any]


class WorkflowRunRequest(BaseModel):
    inputs: dict[str, Any] = Field(default_factory=dict)


class AgentCreateRequest(BaseModel):
    name: str
    project_id: str | None = None
    framework: str = "langgraph"
    config: dict[str, Any] = Field(default_factory=dict)


class AgentAttachCapabilitiesRequest(BaseModel):
    capability_ids: list[str]


class ApprovalDecisionRequest(BaseModel):
    decision: ApprovalStatus
    reason: str = ""


class PolicyCreateRequest(BaseModel):
    name: str
    effect: str  # allow | deny | require_approval
    roles: list[str] = Field(default_factory=list)
    permissions: list[str] = Field(default_factory=list)
    categories: list[str] = Field(default_factory=list)
    priority: int = 50
    enabled: bool = True


class ConnectionCreateRequest(BaseModel):
    name: str
    provider: str
    secrets: dict[str, str]
    allowed_domains: list[str] = Field(default_factory=list)


class AutoMLRunCreateRequest(BaseModel):
    dataset_path: str
    target_column: str | None = None
    problem_type: str | None = None
    time_budget_seconds: int = 15
    optuna_trials: int = 6
    enable_flaml: bool = True
    enable_optuna: bool = True
    auto_deploy: bool = False
    use_prefect: bool = False


class AutoMLDeployRequest(BaseModel):
    model_name: str | None = None
    version: str = "1.0.0"
    bypass_approval: bool = False


class ModelPredictRequest(BaseModel):
    records: list[dict[str, Any]]


class DriftMonitorRequest(BaseModel):
    current_records: list[dict[str, Any]] | None = None
    current_dataset_path: str | None = None
    simulate_drift: bool = False
    auto_retrain: bool = False
