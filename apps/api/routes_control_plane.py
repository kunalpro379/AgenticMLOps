"""Capability Control Plane /api/v1 REST & SSE endpoints."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, Header, Query, Request, Response, status
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from apps.api.deps import get_actor_context, get_db
from apps.api.schemas import (
    AgentAttachCapabilitiesRequest,
    AgentCreateRequest,
    ApprovalDecisionRequest,
    CapabilityRegisterRequest,
    CapabilityVersionPublishRequest,
    ConnectionCreateRequest,
    DependencyResolveRequest,
    DiscoverySearchRequest,
    ExecutionCreateRequest,
    PolicyCreateRequest,
    SourceConnectRequest,
    TenantCreateRequest,
    WorkflowCreateRequest,
    WorkflowRunRequest,
)
from automl.capabilities_pack import register_builtin_automl_capabilities
from automl.deployment.serving import ModelServingService
from core.domain.models import ActorContext, ActorRole, ApprovalStatus
from core.exceptions.errors import ConflictError, NotFoundError, PolicyDeniedError
from infrastructure.database.models import (
    AgentORM,
    CapabilitySourceORM,
    PolicyORM,
    ProjectORM,
    TenantORM,
)
from infrastructure.database.session import DatabaseManager
from modules.approvals.service import ApprovalManager
from modules.capabilities.service import CapabilityRegistryService
from modules.credentials.service import CredentialManager
from modules.dependencies.service import DependencyResolver
from modules.discovery.service import HybridDiscoveryService
from modules.execution.service import ExecutionManager, SourceConnectionService
from modules.memory.service import MemoryService, ObservabilityService
from modules.security.service import AuditService
from modules.workflows.service import WorkflowService

router = APIRouter(prefix="/api/v1", tags=["Control Plane"])

_registry = CapabilityRegistryService()
_discovery = HybridDiscoveryService()
_deps = DependencyResolver()
_exec_mgr = ExecutionManager()
_sources = SourceConnectionService()
_approvals = ApprovalManager()
_creds = CredentialManager()
_audit = AuditService()
_memory = MemoryService()
_obs = ObservabilityService()
_serving = ModelServingService()


@router.get("/health")
def health_check() -> dict[str, Any]:
    return {"status": "healthy", "service": "capability-os-control-plane", "version": "1.0.0"}


# ---- Tenants ----


@router.post("/tenants", status_code=status.HTTP_201_CREATED)
def create_tenant(
    body: TenantCreateRequest,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    existing = db.query(TenantORM).filter(TenantORM.slug == body.slug).first()
    if existing:
        raise ConflictError(f"Tenant slug '{body.slug}' already exists")
    tenant = TenantORM(name=body.name, slug=body.slug, plan=body.plan, status="active")
    db.add(tenant)
    db.flush()

    proj = ProjectORM(tenant_id=tenant.id, name="Default Project", description="Tenant default workspace")
    db.add(proj)
    db.add_all(
        [
            PolicyORM(
                tenant_id=tenant.id,
                name="deny-viewer-mutations",
                effect="deny",
                roles_json=["viewer"],
                permissions_json=["model.write", "model.deploy", "capability.register", "cli.exec"],
                categories_json=[],
                priority=10,
                enabled=True,
            ),
            PolicyORM(
                tenant_id=tenant.id,
                name="require-approval-production-deploy",
                effect="require_approval",
                roles_json=["agent", "engineer"],
                permissions_json=["model.deploy"],
                categories_json=["machine_learning.deployment"],
                priority=20,
                enabled=True,
            ),
            PolicyORM(
                tenant_id=tenant.id,
                name="allow-default",
                effect="allow",
                roles_json=["admin", "engineer", "approver", "agent", "viewer"],
                permissions_json=["*"],
                categories_json=["*"],
                priority=100,
                enabled=True,
            ),
        ]
    )
    db.flush()
    actor = ActorContext(tenant_id=tenant.id, project_id=proj.id, actor_id="tenant-bootstrap", actor_role=ActorRole.ADMIN)
    register_builtin_automl_capabilities(db, actor)
    return {"id": tenant.id, "name": tenant.name, "slug": tenant.slug, "project_id": proj.id, "plan": tenant.plan}


@router.get("/tenants")
def list_tenants(db: Session = Depends(get_db)) -> dict[str, Any]:
    rows = db.query(TenantORM).order_by(TenantORM.created_at.asc()).all()
    return {
        "tenants": [
            {"id": t.id, "name": t.name, "slug": t.slug, "status": t.status, "plan": t.plan}
            for t in rows
        ]
    }


# ---- Capabilities ----


@router.post("/capabilities/register", status_code=status.HTTP_201_CREATED)
def register_capability(
    body: CapabilityRegisterRequest,
    db: Session = Depends(get_db),
    actor: ActorContext = Depends(get_actor_context),
) -> dict[str, Any]:
    if actor.actor_role == ActorRole.VIEWER:
        raise PolicyDeniedError("Viewer role cannot register capabilities")
    return _registry.register(
        db=db,
        actor=actor,
        raw_manifest=body.manifest,
        source_id=body.source_id,
        upsert_if_exists=body.upsert,
    )


@router.get("/capabilities")
def list_capabilities(
    category: str | None = Query(default=None),
    source: str | None = Query(default=None),
    limit: int = Query(default=100, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
    actor: ActorContext = Depends(get_actor_context),
) -> dict[str, Any]:
    items = _registry.list_capabilities(
        db, actor.tenant_id, category=category, source_type=source, limit=limit, offset=offset
    )
    return {"count": len(items), "capabilities": items}


@router.get("/capabilities/search")
def quick_search_capabilities(
    q: str = Query(default=""),
    category: str | None = Query(default=None),
    top_k: int = Query(default=10, le=50),
    db: Session = Depends(get_db),
    actor: ActorContext = Depends(get_actor_context),
) -> dict[str, Any]:
    results = _discovery.search(db, actor, query=q, category=category, top_k=top_k, include_full_schema=False)
    return {"query": q, "count": len(results), "results": results}


@router.get("/capabilities/{capability_id}")
def get_capability_details(
    capability_id: str,
    version: str | None = Query(default=None),
    db: Session = Depends(get_db),
    actor: ActorContext = Depends(get_actor_context),
) -> dict[str, Any]:
    return _registry.get(db, actor.tenant_id, capability_id, version=version)


@router.post("/capabilities/{capability_id}/versions", status_code=status.HTTP_201_CREATED)
def publish_capability_version(
    capability_id: str,
    body: CapabilityVersionPublishRequest,
    db: Session = Depends(get_db),
    actor: ActorContext = Depends(get_actor_context),
) -> dict[str, Any]:
    if actor.actor_role == ActorRole.VIEWER:
        raise PolicyDeniedError("Viewer role cannot publish capability versions")
    return _registry.publish_version(db, actor, capability_id, body.manifest)


# ---- Sources & Discovery & Dependencies ----


@router.post("/sources/connect", status_code=status.HTTP_201_CREATED)
def connect_source(
    body: SourceConnectRequest,
    db: Session = Depends(get_db),
    actor: ActorContext = Depends(get_actor_context),
) -> dict[str, Any]:
    if actor.actor_role == ActorRole.VIEWER:
        raise PolicyDeniedError("Viewer role cannot connect external sources")
    return _sources.connect(
        db=db,
        actor=actor,
        name=body.name,
        source_type=body.source_type,
        endpoint=body.endpoint,
        config=body.config,
        auto_discover=body.auto_discover,
    )


@router.get("/sources")
def list_sources(
    db: Session = Depends(get_db),
    actor: ActorContext = Depends(get_actor_context),
) -> dict[str, Any]:
    rows = db.query(CapabilitySourceORM).filter(CapabilitySourceORM.tenant_id == actor.tenant_id).all()
    return {
        "sources": [
            {
                "id": r.id,
                "name": r.name,
                "source_type": r.source_type,
                "endpoint": r.endpoint,
                "status": r.status,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in rows
        ]
    }


@router.post("/discovery/search")
def discover_capabilities(
    body: DiscoverySearchRequest,
    db: Session = Depends(get_db),
    actor: ActorContext = Depends(get_actor_context),
) -> dict[str, Any]:
    results = _discovery.search(
        db=db,
        actor=actor,
        query=body.query,
        category=body.category,
        source_type=body.source_type,
        runtime_type=body.runtime_type,
        required_inputs=body.required_inputs,
        top_k=body.top_k,
        include_full_schema=body.include_full_schema,
    )
    return {"query": body.query, "count": len(results), "results": results}


@router.post("/dependencies/resolve")
def resolve_dependencies(
    body: DependencyResolveRequest,
    _actor: ActorContext = Depends(get_actor_context),
) -> dict[str, Any]:
    return _deps.resolve(body.dependencies, strict_catalog=body.strict_catalog)


# ---- Executions ----


@router.post("/executions")
def start_execution(
    body: ExecutionCreateRequest,
    response: Response,
    request: Request,
    background_tasks: BackgroundTasks,
    idempotency_header: str | None = Header(default=None, alias="Idempotency-Key"),
    db: Session = Depends(get_db),
    actor: ActorContext = Depends(get_actor_context),
) -> dict[str, Any]:
    idem = body.idempotency_key or idempotency_header
    result = _exec_mgr.execute_capability(
        db=db,
        actor=actor,
        capability_id_or_name=body.capability,
        inputs=body.inputs,
        version=body.version,
        idempotency_key=idem,
        secret_refs=body.secret_refs,
    )
    if result.get("status") in ("QUEUED", "PENDING", "WAITING_APPROVAL"):
        response.status_code = status.HTTP_202_ACCEPTED
    return result


@router.get("/executions")
def list_executions(
    status_filter: str | None = Query(default=None, alias="status"),
    limit: int = Query(default=50, le=200),
    db: Session = Depends(get_db),
    actor: ActorContext = Depends(get_actor_context),
) -> dict[str, Any]:
    rows = _exec_mgr.list_executions(db, actor.tenant_id, status=status_filter, limit=limit)
    return {"count": len(rows), "executions": rows}


@router.get("/executions/{execution_id}")
def get_execution_status(
    execution_id: str,
    db: Session = Depends(get_db),
    actor: ActorContext = Depends(get_actor_context),
) -> dict[str, Any]:
    return _exec_mgr.get(db, actor.tenant_id, execution_id)


@router.post("/executions/{execution_id}/cancel")
def cancel_execution(
    execution_id: str,
    db: Session = Depends(get_db),
    actor: ActorContext = Depends(get_actor_context),
) -> dict[str, Any]:
    return _exec_mgr.cancel(db, actor, execution_id)


@router.get("/executions/{execution_id}/logs")
def get_execution_logs(
    execution_id: str,
    db: Session = Depends(get_db),
    actor: ActorContext = Depends(get_actor_context),
) -> dict[str, Any]:
    details = _exec_mgr.get(db, actor.tenant_id, execution_id)
    return {"execution_id": execution_id, "status": details["status"], "logs": details.get("logs", "")}


@router.get("/executions/{execution_id}/stream")
async def stream_execution_events(
    execution_id: str,
    request: Request,
    actor: ActorContext = Depends(get_actor_context),
) -> StreamingResponse:
    db_mgr: DatabaseManager = request.app.state.db_manager

    async def event_gen():
        with db_mgr.session() as db:
            details = _exec_mgr.get(db, actor.tenant_id, execution_id)
        for ev in details.get("events", []):
            yield f"event: {ev['event_type']}\ndata: {json.dumps(ev, default=str)}\n\n"
            await asyncio.sleep(0.01)
        yield f"event: status\ndata: {json.dumps({'execution_id': execution_id, 'status': details['status']})}\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream")


# ---- Workflows ----


@router.post("/workflows", status_code=status.HTTP_201_CREATED)
def create_workflow(
    body: WorkflowCreateRequest,
    request: Request,
    db: Session = Depends(get_db),
    actor: ActorContext = Depends(get_actor_context),
) -> dict[str, Any]:
    if actor.actor_role == ActorRole.VIEWER:
        raise PolicyDeniedError("Viewer role cannot create workflows")
    svc = WorkflowService(db_manager=request.app.state.db_manager)
    return svc.create_workflow(db, actor, name=body.name, dag=body.dag, description=body.description, version=body.version)


@router.get("/workflows")
def list_workflows(
    request: Request,
    db: Session = Depends(get_db),
    actor: ActorContext = Depends(get_actor_context),
) -> dict[str, Any]:
    svc = WorkflowService(db_manager=request.app.state.db_manager)
    items = svc.list_workflows(db, actor.tenant_id)
    return {"count": len(items), "workflows": items}


@router.post("/workflows/{workflow_id}/run")
def run_workflow(
    workflow_id: str,
    body: WorkflowRunRequest,
    request: Request,
    db: Session = Depends(get_db),
    actor: ActorContext = Depends(get_actor_context),
) -> dict[str, Any]:
    svc = WorkflowService(db_manager=request.app.state.db_manager)
    return svc.run_workflow(db, actor, workflow_id=workflow_id, inputs=body.inputs)


@router.get("/workflows/{workflow_id}/runs")
def list_workflow_runs(
    workflow_id: str,
    request: Request,
    db: Session = Depends(get_db),
    actor: ActorContext = Depends(get_actor_context),
) -> dict[str, Any]:
    svc = WorkflowService(db_manager=request.app.state.db_manager)
    runs = svc.list_runs(db, actor.tenant_id, workflow_id)
    return {"count": len(runs), "runs": runs}


# ---- Agents ----


@router.post("/agents", status_code=status.HTTP_201_CREATED)
def create_agent(
    body: AgentCreateRequest,
    db: Session = Depends(get_db),
    actor: ActorContext = Depends(get_actor_context),
) -> dict[str, Any]:
    project_id = body.project_id or actor.project_id
    if not project_id:
        proj = db.query(ProjectORM).filter(ProjectORM.tenant_id == actor.tenant_id).first()
        project_id = proj.id if proj else ""
    ag = AgentORM(
        tenant_id=actor.tenant_id,
        project_id=project_id,
        name=body.name,
        framework=body.framework,
        config_json=body.config,
        attached_capability_ids=[],
    )
    db.add(ag)
    db.flush()
    return {"id": ag.id, "name": ag.name, "framework": ag.framework, "attached_capability_ids": ag.attached_capability_ids}


@router.post("/agents/{agent_id}/capabilities")
def attach_agent_capabilities(
    agent_id: str,
    body: AgentAttachCapabilitiesRequest,
    db: Session = Depends(get_db),
    actor: ActorContext = Depends(get_actor_context),
) -> dict[str, Any]:
    ag = db.query(AgentORM).filter(AgentORM.id == agent_id, AgentORM.tenant_id == actor.tenant_id).first()
    if ag is None:
        raise NotFoundError(f"Agent '{agent_id}' not found")
    merged = list(dict.fromkeys(list(ag.attached_capability_ids or []) + body.capability_ids))
    ag.attached_capability_ids = merged
    db.flush()
    return {"agent_id": ag.id, "attached_capability_ids": merged}


@router.get("/agents/{agent_id}/capabilities")
def list_agent_capabilities(
    agent_id: str,
    db: Session = Depends(get_db),
    actor: ActorContext = Depends(get_actor_context),
) -> dict[str, Any]:
    ag = db.query(AgentORM).filter(AgentORM.id == agent_id, AgentORM.tenant_id == actor.tenant_id).first()
    if ag is None:
        raise NotFoundError(f"Agent '{agent_id}' not found")
    caps = []
    for cid in ag.attached_capability_ids or []:
        try:
            caps.append(_registry.get(db, actor.tenant_id, cid))
        except NotFoundError:
            pass
    return {"agent_id": ag.id, "capabilities": caps}


# ---- Governance: Approvals, Policies, Credentials, Audit, Memory, Observability ----


@router.get("/approvals")
def list_approvals(
    status_filter: str | None = Query(default=None, alias="status"),
    db: Session = Depends(get_db),
    actor: ActorContext = Depends(get_actor_context),
) -> dict[str, Any]:
    items = _approvals.list_approvals(db, actor.tenant_id, status=status_filter)
    return {"count": len(items), "approvals": items}


@router.post("/approvals/{approval_id}/decision")
def decide_approval(
    approval_id: str,
    body: ApprovalDecisionRequest,
    db: Session = Depends(get_db),
    actor: ActorContext = Depends(get_actor_context),
) -> dict[str, Any]:
    req = _approvals.decide(db, actor, approval_id, decision=body.decision, reason=body.reason)
    res: dict[str, Any] = {"approval": _approvals.serialize(req)}
    if req.execution_id:
        res["execution"] = _exec_mgr.resume_after_approval(
            db,
            actor,
            execution_id=req.execution_id,
            approved=(body.decision == ApprovalStatus.APPROVED),
            reason=body.reason,
        )
        # If this approval gated an AutoML deployment capability, complete deployment automatically upon approval!
        exec_inputs = res["execution"].get("inputs") or {}
        if body.decision == ApprovalStatus.APPROVED and "automl_run_id" in exec_inputs:
            res["deployed_model"] = _serving.deploy_from_run(
                db=db,
                actor=actor,
                run_id=exec_inputs["automl_run_id"],
                model_name=exec_inputs.get("model_name"),
            )
    elif req.resource_type == "automl_deploy" and body.decision == ApprovalStatus.APPROVED:
        res["deployed_model"] = _serving.deploy_from_run(db=db, actor=actor, run_id=req.resource_id)
    return res


@router.get("/policies")
def list_policies(
    db: Session = Depends(get_db),
    actor: ActorContext = Depends(get_actor_context),
) -> dict[str, Any]:
    rows = (
        db.query(PolicyORM)
        .filter(PolicyORM.tenant_id == actor.tenant_id)
        .order_by(PolicyORM.priority.asc())
        .all()
    )
    return {
        "policies": [
            {
                "id": p.id,
                "name": p.name,
                "effect": p.effect,
                "roles": p.roles_json,
                "permissions": p.permissions_json,
                "categories": p.categories_json,
                "priority": p.priority,
                "enabled": p.enabled,
            }
            for p in rows
        ]
    }


@router.post("/policies", status_code=status.HTTP_201_CREATED)
def create_policy(
    body: PolicyCreateRequest,
    db: Session = Depends(get_db),
    actor: ActorContext = Depends(get_actor_context),
) -> dict[str, Any]:
    if actor.actor_role != ActorRole.ADMIN:
        raise PolicyDeniedError("Only admin role can create security policies")
    pol = PolicyORM(
        tenant_id=actor.tenant_id,
        name=body.name,
        effect=body.effect,
        roles_json=body.roles,
        permissions_json=body.permissions,
        categories_json=body.categories,
        priority=body.priority,
        enabled=body.enabled,
    )
    db.add(pol)
    db.flush()
    _audit.record(db, actor, action="policy.created", resource_type="policy", resource_id=pol.id, details={"name": pol.name, "effect": pol.effect})
    return {"id": pol.id, "name": pol.name, "effect": pol.effect, "priority": pol.priority}


@router.post("/connections", status_code=status.HTTP_201_CREATED)
def create_connection(
    body: ConnectionCreateRequest,
    db: Session = Depends(get_db),
    actor: ActorContext = Depends(get_actor_context),
) -> dict[str, Any]:
    if actor.actor_role == ActorRole.VIEWER:
        raise PolicyDeniedError("Viewer role cannot create credentials")
    return _creds.create_connection(
        db, actor, name=body.name, provider=body.provider, secrets=body.secrets, allowed_domains=body.allowed_domains
    )


@router.get("/connections")
def list_connections(
    db: Session = Depends(get_db),
    actor: ActorContext = Depends(get_actor_context),
) -> dict[str, Any]:
    return {"connections": _creds.list_connections(db, actor.tenant_id)}


@router.get("/audit-logs")
def list_audit_logs(
    action: str | None = Query(default=None),
    limit: int = Query(default=100, le=500),
    db: Session = Depends(get_db),
    actor: ActorContext = Depends(get_actor_context),
) -> dict[str, Any]:
    rows = _audit.list_logs(db, actor.tenant_id, action=action, limit=limit)
    return {
        "count": len(rows),
        "audit_logs": [
            {
                "id": r.id,
                "actor_id": r.actor_id,
                "actor_role": r.actor_role,
                "action": r.action,
                "resource_type": r.resource_type,
                "resource_id": r.resource_id,
                "outcome": r.outcome,
                "details": r.details_json,
                "correlation_id": r.correlation_id,
                "timestamp": r.timestamp.isoformat() if r.timestamp else None,
            }
            for r in rows
        ],
    }


@router.get("/memory/knowledge")
def list_agent_knowledge(
    db: Session = Depends(get_db),
    actor: ActorContext = Depends(get_actor_context),
) -> dict[str, Any]:
    return {"knowledge": _memory.list_knowledge(db, actor.tenant_id)}


@router.get("/observability/metrics")
def get_observability_metrics(
    db: Session = Depends(get_db),
    actor: ActorContext = Depends(get_actor_context),
) -> dict[str, Any]:
    return _obs.metrics_snapshot(db, actor.tenant_id)
