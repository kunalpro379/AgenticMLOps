"""Human-in-the-loop approval manager for sensitive executions and model deployments."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy.orm import Session

from core.domain.models import ActorContext, ActorRole, ApprovalStatus
from core.events.bus import DomainEvent, get_event_bus
from core.exceptions.errors import ConflictError, NotFoundError, PolicyDeniedError
from infrastructure.database.models import ApprovalORM
from modules.security.service import AuditService


class ApprovalManager:
    """Manages creation and audited decisions on human approval gates."""

    def __init__(self) -> None:
        self._audit = AuditService()
        self._bus = get_event_bus()

    def create_request(
        self,
        db: Session,
        actor: ActorContext,
        resource_type: str,
        resource_id: str,
        summary: str,
        execution_id: str | None = None,
        workflow_run_id: str | None = None,
    ) -> ApprovalORM:
        req = ApprovalORM(
            tenant_id=actor.tenant_id,
            execution_id=execution_id,
            workflow_run_id=workflow_run_id,
            resource_type=resource_type,
            resource_id=resource_id,
            status=ApprovalStatus.PENDING.value,
            requested_by=actor.actor_id,
            summary=summary,
        )
        db.add(req)
        db.flush()
        self._audit.record(
            db,
            actor,
            action="approval.requested",
            resource_type=resource_type,
            resource_id=resource_id,
            details={"approval_id": req.id, "summary": summary},
        )
        self._bus.publish(
            DomainEvent(
                event_type="approval.requested",
                tenant_id=actor.tenant_id,
                resource_id=req.id,
                payload={"resource_type": resource_type, "resource_id": resource_id},
            )
        )
        return req

    def decide(
        self,
        db: Session,
        actor: ActorContext,
        approval_id: str,
        decision: ApprovalStatus,
        reason: str = "",
    ) -> ApprovalORM:
        if actor.actor_role not in (ActorRole.ADMIN, ActorRole.APPROVER):
            raise PolicyDeniedError(
                f"Role '{actor.actor_role.value}' is not permitted to decide approvals",
                details={"required_roles": ["admin", "approver"]},
            )
        req = (
            db.query(ApprovalORM)
            .filter(ApprovalORM.id == approval_id, ApprovalORM.tenant_id == actor.tenant_id)
            .first()
        )
        if req is None:
            raise NotFoundError(f"Approval '{approval_id}' not found")
        if req.status != ApprovalStatus.PENDING.value:
            raise ConflictError(f"Approval '{approval_id}' is already {req.status}")

        req.status = decision.value
        req.decided_by = actor.actor_id
        req.reason = reason
        req.decided_at = datetime.now(timezone.utc)
        db.flush()

        self._audit.record(
            db,
            actor,
            action=f"approval.{decision.value}",
            resource_type=req.resource_type,
            resource_id=req.resource_id,
            details={"approval_id": req.id, "reason": reason},
        )
        self._bus.publish(
            DomainEvent(
                event_type=f"approval.{decision.value}",
                tenant_id=actor.tenant_id,
                resource_id=req.id,
                payload={
                    "resource_type": req.resource_type,
                    "resource_id": req.resource_id,
                    "execution_id": req.execution_id,
                },
            )
        )
        return req

    def list_approvals(
        self,
        db: Session,
        tenant_id: str,
        status: str | None = None,
    ) -> list[dict[str, Any]]:
        q = db.query(ApprovalORM).filter(ApprovalORM.tenant_id == tenant_id)
        if status:
            q = q.filter(ApprovalORM.status == status)
        rows = q.order_by(ApprovalORM.created_at.desc()).all()
        return [self.serialize(r) for r in rows]

    @staticmethod
    def serialize(row: ApprovalORM) -> dict[str, Any]:
        return {
            "id": row.id,
            "tenant_id": row.tenant_id,
            "execution_id": row.execution_id,
            "workflow_run_id": row.workflow_run_id,
            "resource_type": row.resource_type,
            "resource_id": row.resource_id,
            "status": row.status,
            "requested_by": row.requested_by,
            "decided_by": row.decided_by,
            "summary": row.summary,
            "reason": row.reason,
            "created_at": row.created_at.isoformat() if row.created_at else None,
            "decided_at": row.decided_at.isoformat() if row.decided_at else None,
        }
