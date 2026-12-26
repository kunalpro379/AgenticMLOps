"""Execution Engine Manager & Capability Source Connection Service."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import jsonschema
from sqlalchemy.orm import Session

from core.config.settings import get_settings
from core.domain.models import (
    ActorContext,
    ApprovalStatus,
    CapabilityManifest,
    ExecutionContext,
    ExecutionRequest,
    ExecutionStatus,
    TERMINAL_EXECUTION_STATES,
)
from core.events.bus import DomainEvent, get_event_bus
from core.exceptions.errors import ConflictError, NotFoundError, PolicyDeniedError, ValidationError
from infrastructure.database.models import (
    CapabilitySourceORM,
    ExecutionArtifactORM,
    ExecutionEventORM,
    ExecutionORM,
)
from modules.adapters.factory import AdapterFactory, build_default_adapter_factory
from modules.approvals.service import ApprovalManager
from modules.capabilities.service import CapabilityRegistryService
from modules.credentials.service import CredentialManager
from modules.dependencies.service import DependencyResolver
from modules.memory.service import BillingService, MemoryService
from modules.runtimes.factory import RuntimeFactory, build_default_runtime_factory
from modules.security.service import AuditService, PolicyEngine


class SourceConnectionService:
    """Connects external sources (MCP, OpenAPI, Python, CLI, SDK) and registers discovered capabilities."""

    def __init__(
        self,
        adapter_factory: AdapterFactory | None = None,
        registry: CapabilityRegistryService | None = None,
    ) -> None:
        self._adapters = adapter_factory or build_default_adapter_factory()
        self._registry = registry or CapabilityRegistryService()
        self._audit = AuditService()

    def connect(
        self,
        db: Session,
        actor: ActorContext,
        name: str,
        source_type: str,
        endpoint: str = "",
        config: dict[str, Any] | None = None,
        auto_discover: bool = True,
    ) -> dict[str, Any]:
        adapter = self._adapters.get(source_type)
        cfg = dict(config or {})
        if endpoint and "endpoint" not in cfg:
            cfg["endpoint"] = endpoint
        if "name" not in cfg:
            cfg["name"] = name

        src = CapabilitySourceORM(
            tenant_id=actor.tenant_id,
            name=name,
            source_type=adapter.source_type().value,
            endpoint=endpoint,
            config_json=cfg,
            status="connected",
        )
        db.add(src)
        db.flush()

        registered: list[dict[str, Any]] = []
        if auto_discover:
            manifests = adapter.discover(cfg)
            for manifest in manifests:
                cap_rec = self._registry.register(
                    db, actor, manifest, source_id=src.id, upsert_if_exists=True
                )
                registered.append(cap_rec)

        self._audit.record(
            db,
            actor,
            action="source.connected",
            resource_type="capability_source",
            resource_id=src.id,
            details={"name": name, "source_type": source_type, "discovered_count": len(registered)},
        )
        return {
            "source": {
                "id": src.id,
                "name": src.name,
                "source_type": src.source_type,
                "endpoint": src.endpoint,
                "status": src.status,
            },
            "discovered_capabilities": registered,
        }


class ExecutionManager:
    """Controls the full enterprise execution lifecycle with policy, approval, idempotency, retries & telemetry."""

    def __init__(
        self,
        adapter_factory: AdapterFactory | None = None,
        runtime_factory: RuntimeFactory | None = None,
    ) -> None:
        self._adapters = adapter_factory or build_default_adapter_factory()
        self._runtimes = runtime_factory or build_default_runtime_factory(self._adapters)
        self._registry = CapabilityRegistryService()
        self._policy = PolicyEngine()
        self._deps = DependencyResolver()
        self._creds = CredentialManager()
        self._approvals = ApprovalManager()
        self._memory = MemoryService()
        self._billing = BillingService()
        self._audit = AuditService()
        self._bus = get_event_bus()

    def execute_capability(
        self,
        db: Session,
        actor: ActorContext,
        capability_id_or_name: str,
        inputs: dict[str, Any],
        version: str | None = None,
        idempotency_key: str | None = None,
        secret_refs: list[str] | None = None,
        skip_approval_check: bool = False,
    ) -> dict[str, Any]:
        # 1. Idempotency check
        if idempotency_key:
            existing = (
                db.query(ExecutionORM)
                .filter(
                    ExecutionORM.tenant_id == actor.tenant_id,
                    ExecutionORM.idempotency_key == idempotency_key,
                )
                .first()
            )
            if existing is not None:
                return self.serialize_execution(existing)

        cap, ver, manifest = self._registry.get_manifest_and_ids(
            db, actor.tenant_id, capability_id_or_name, version=version
        )

        # Create execution row in PENDING
        exec_row = ExecutionORM(
            tenant_id=actor.tenant_id,
            project_id=actor.project_id,
            agent_id=actor.agent_id,
            actor_id=actor.actor_id,
            capability_id=cap.id,
            capability_version_id=ver.id,
            idempotency_key=idempotency_key,
            status=ExecutionStatus.PENDING.value,
            inputs_json=inputs,
            correlation_id=actor.correlation_id,
        )
        db.add(exec_row)
        db.flush()
        self._transition(db, exec_row, ExecutionStatus.VALIDATING, "Starting policy and schema validation")

        # 2. Policy Enforcement
        try:
            decision = self._policy.enforce(db, actor, manifest, resource_tenant_id=cap.tenant_id)
        except PolicyDeniedError as exc:
            exec_row.error_json = {"code": exc.error_code, "message": exc.message, "details": exc.details}
            exec_row.finished_at = datetime.now(timezone.utc)
            self._transition(db, exec_row, ExecutionStatus.REJECTED, exc.message)
            self._audit.record(
                db,
                actor,
                action="execution.denied",
                resource_type="execution",
                resource_id=exec_row.id,
                outcome="denied",
                details={"capability": cap.name, "reason": exc.message},
            )
            raise

        # 3. Input Schema Validation
        if manifest.input_schema:
            try:
                jsonschema.validate(instance=inputs, schema=manifest.input_schema)
            except jsonschema.ValidationError as exc:
                exec_row.error_json = {"code": "INPUT_SCHEMA_ERROR", "message": exc.message}
                exec_row.finished_at = datetime.now(timezone.utc)
                self._transition(db, exec_row, ExecutionStatus.REJECTED, f"Input schema error: {exc.message}")
                raise ValidationError(f"Input validation failed for '{cap.name}': {exc.message}") from exc

        # 4. Dependency verification (strict for non-empty manifests)
        if manifest.dependencies:
            try:
                self._deps.resolve(manifest.dependencies, strict_catalog=True)
            except Exception as exc:
                exec_row.error_json = {"code": "DEPENDENCY_ERROR", "message": str(exc)}
                exec_row.finished_at = datetime.now(timezone.utc)
                self._transition(db, exec_row, ExecutionStatus.FAILED, str(exc))
                raise

        # 5. Human Approval Gate
        if decision.requires_approval and not skip_approval_check:
            approval = self._approvals.create_request(
                db,
                actor,
                resource_type="execution",
                resource_id=exec_row.id,
                summary=f"Approve execution of '{cap.name}@{ver.version}' requested by {actor.actor_id}",
                execution_id=exec_row.id,
            )
            self._transition(
                db,
                exec_row,
                ExecutionStatus.WAITING_APPROVAL,
                f"Awaiting human approval (approval_id={approval.id})",
                payload={"approval_id": approval.id},
            )
            serialized = self.serialize_execution(exec_row)
            serialized["approval_id"] = approval.id
            return serialized

        return self._dispatch_and_run(db, actor, exec_row, cap.name, manifest, secret_refs=secret_refs)

    def resume_after_approval(
        self,
        db: Session,
        actor: ActorContext,
        execution_id: str,
        approved: bool,
        reason: str = "",
    ) -> dict[str, Any]:
        exec_row = (
            db.query(ExecutionORM)
            .filter(ExecutionORM.id == execution_id, ExecutionORM.tenant_id == actor.tenant_id)
            .first()
        )
        if exec_row is None:
            raise NotFoundError(f"Execution '{execution_id}' not found")
        if exec_row.status != ExecutionStatus.WAITING_APPROVAL.value:
            raise ConflictError(f"Execution '{execution_id}' is in state '{exec_row.status}', not WAITING_APPROVAL")

        if not approved:
            exec_row.error_json = {"code": "APPROVAL_REJECTED", "message": reason or "Rejected by approver"}
            exec_row.finished_at = datetime.now(timezone.utc)
            self._transition(db, exec_row, ExecutionStatus.REJECTED, f"Approval rejected: {reason}")
            return self.serialize_execution(exec_row)

        cap, _ver, manifest = self._registry.get_manifest_and_ids(
            db, actor.tenant_id, exec_row.capability_id
        )
        return self._dispatch_and_run(db, actor, exec_row, cap.name, manifest)

    def _dispatch_and_run(
        self,
        db: Session,
        actor: ActorContext,
        exec_row: ExecutionORM,
        capability_name: str,
        manifest: CapabilityManifest,
        secret_refs: list[str] | None = None,
    ) -> dict[str, Any]:
        self._transition(db, exec_row, ExecutionStatus.QUEUED, "Queued for runtime dispatch")
        self._transition(db, exec_row, ExecutionStatus.PREPARING, f"Preparing {manifest.runtime.type.value} runtime")

        # Resolve scoped secrets if referenced
        resolved_creds: dict[str, str] = {}
        for ref in secret_refs or []:
            resolved_creds.update(self._creds.resolve_secret_ref(db, actor.tenant_id, ref))

        settings = get_settings()
        artifact_dir = str((settings.artifacts_dir / actor.tenant_id / exec_row.id).resolve())
        context = ExecutionContext(
            execution_id=exec_row.id,
            tenant_id=actor.tenant_id,
            actor_id=actor.actor_id,
            actor_role=actor.actor_role,
            project_id=actor.project_id,
            agent_id=actor.agent_id,
            correlation_id=actor.correlation_id,
            resolved_credentials=resolved_creds,
            artifact_dir=artifact_dir,
            working_dir=artifact_dir,
        )

        runtime = self._runtimes.get(manifest.runtime.type)
        env = runtime.prepare(manifest, context)

        exec_row.started_at = datetime.now(timezone.utc)
        self._transition(db, exec_row, ExecutionStatus.RUNNING, f"Running on {manifest.runtime.type.value} runtime")

        req = ExecutionRequest(
            execution_id=exec_row.id,
            tenant_id=actor.tenant_id,
            capability_id=exec_row.capability_id,
            capability_name=capability_name,
            version=manifest.version,
            manifest=manifest,
            inputs=exec_row.inputs_json,
            timeout=manifest.limits.timeout_seconds,
            resource_limits=manifest.limits.model_dump(mode="json"),
            context=context,
        )

        max_attempts = max(1, manifest.limits.max_retries + 1)
        result = None
        for attempt in range(max_attempts):
            exec_row.retry_count = attempt
            result = runtime.execute(req, env)
            if result.status == ExecutionStatus.SUCCEEDED or result.status == ExecutionStatus.TIMED_OUT:
                break

        assert result is not None
        exec_row.output_json = result.output
        exec_row.metrics_json = result.metrics
        exec_row.error_json = result.error
        exec_row.logs_text = "\n".join(result.logs)
        exec_row.finished_at = datetime.now(timezone.utc)

        for art in result.artifacts:
            db.add(
                ExecutionArtifactORM(
                    execution_id=exec_row.id,
                    name=art.name,
                    artifact_type=art.artifact_type,
                    object_uri=art.object_uri,
                    sha256=art.sha256,
                    size_bytes=art.size_bytes,
                    metadata_json=art.metadata,
                )
            )

        self._transition(db, exec_row, result.status, f"Completed with status {result.status.value}")

        duration_ms = float(result.metrics.get("duration_ms", 0.0))
        self._memory.record_execution_outcome(
            db,
            tenant_id=actor.tenant_id,
            capability_id=exec_row.capability_id,
            capability_name=capability_name,
            succeeded=(result.status == ExecutionStatus.SUCCEEDED),
            duration_ms=duration_ms,
        )
        self._billing.record_usage(
            db,
            tenant_id=actor.tenant_id,
            execution_id=exec_row.id,
            capability_id=exec_row.capability_id,
            duration_ms=duration_ms,
            runtime_type=manifest.runtime.type.value,
        )
        self._audit.record(
            db,
            actor,
            action="execution.completed",
            resource_type="execution",
            resource_id=exec_row.id,
            outcome=result.status.value.lower(),
            details={"capability": capability_name, "version": manifest.version, "duration_ms": duration_ms},
        )
        return self.serialize_execution(exec_row)

    def cancel(self, db: Session, actor: ActorContext, execution_id: str) -> dict[str, Any]:
        exec_row = (
            db.query(ExecutionORM)
            .filter(ExecutionORM.id == execution_id, ExecutionORM.tenant_id == actor.tenant_id)
            .first()
        )
        if exec_row is None:
            raise NotFoundError(f"Execution '{execution_id}' not found")
        if ExecutionStatus(exec_row.status) in TERMINAL_EXECUTION_STATES:
            raise ConflictError(f"Execution '{execution_id}' already in terminal state '{exec_row.status}'")
        exec_row.finished_at = datetime.now(timezone.utc)
        self._transition(db, exec_row, ExecutionStatus.CANCELLED, f"Cancelled by {actor.actor_id}")
        self._audit.record(
            db,
            actor,
            action="execution.cancelled",
            resource_type="execution",
            resource_id=exec_row.id,
        )
        return self.serialize_execution(exec_row)

    def get(self, db: Session, tenant_id: str, execution_id: str) -> dict[str, Any]:
        exec_row = (
            db.query(ExecutionORM)
            .filter(ExecutionORM.id == execution_id, ExecutionORM.tenant_id == tenant_id)
            .first()
        )
        if exec_row is None:
            raise NotFoundError(f"Execution '{execution_id}' not found")
        return self.serialize_execution(exec_row, include_events=True)

    def list_executions(
        self,
        db: Session,
        tenant_id: str,
        status: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        q = db.query(ExecutionORM).filter(ExecutionORM.tenant_id == tenant_id)
        if status:
            q = q.filter(ExecutionORM.status == status)
        rows = q.order_by(ExecutionORM.created_at.desc()).limit(limit).all()
        return [self.serialize_execution(r) for r in rows]

    def _transition(
        self,
        db: Session,
        exec_row: ExecutionORM,
        target: ExecutionStatus,
        message: str,
        payload: dict[str, Any] | None = None,
    ) -> None:
        prev = exec_row.status
        exec_row.status = target.value
        ev = ExecutionEventORM(
            execution_id=exec_row.id,
            event_type=f"execution.{target.value.lower()}",
            from_status=prev,
            to_status=target.value,
            payload_json={"message": message, **(payload or {})},
        )
        db.add(ev)
        db.flush()
        self._bus.publish(
            DomainEvent(
                event_type=ev.event_type,
                tenant_id=exec_row.tenant_id,
                resource_id=exec_row.id,
                payload={"from": prev, "to": target.value, "message": message},
            )
        )

    @staticmethod
    def serialize_execution(row: ExecutionORM, include_events: bool = False) -> dict[str, Any]:
        data: dict[str, Any] = {
            "execution_id": row.id,
            "tenant_id": row.tenant_id,
            "capability_id": row.capability_id,
            "capability_version_id": row.capability_version_id,
            "idempotency_key": row.idempotency_key,
            "status": row.status,
            "inputs": row.inputs_json,
            "result": row.output_json,
            "metrics": row.metrics_json,
            "error": row.error_json,
            "retry_count": row.retry_count,
            "created_at": row.created_at.isoformat() if row.created_at else None,
            "started_at": row.started_at.isoformat() if row.started_at else None,
            "finished_at": row.finished_at.isoformat() if row.finished_at else None,
        }
        if include_events:
            data["logs"] = row.logs_text
            data["events"] = [
                {
                    "event_type": e.event_type,
                    "from_status": e.from_status,
                    "to_status": e.to_status,
                    "payload": e.payload_json,
                    "timestamp": e.timestamp.isoformat() if e.timestamp else None,
                }
                for e in row.events
            ]
            data["artifacts"] = [
                {
                    "name": a.name,
                    "type": a.artifact_type,
                    "uri": a.object_uri,
                    "sha256": a.sha256,
                    "size_bytes": a.size_bytes,
                }
                for a in row.artifacts
            ]
        return data
