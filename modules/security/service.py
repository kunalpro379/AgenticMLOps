"""Security, RBAC/ABAC Policy Engine, Authentication, and Immutable Audit Logging."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

from sqlalchemy.orm import Session

from core.domain.models import ActorContext, ActorRole, CapabilityManifest
from core.exceptions.errors import PolicyDeniedError, TenantIsolationError
from infrastructure.database.models import AuditLogORM, PolicyORM, TenantORM, UserORM


@dataclass
class PolicyDecision:
    allowed: bool
    requires_approval: bool = False
    matched_policy: str | None = None
    reason: str = "Allowed by policy"


class AuditService:
    """Append-only immutable audit log service."""

    def record(
        self,
        db: Session,
        actor: ActorContext,
        action: str,
        resource_type: str,
        resource_id: str,
        outcome: str = "success",
        details: dict[str, Any] | None = None,
    ) -> AuditLogORM:
        # Never persist raw secrets in audit details
        sanitized = self._redact(details or {})
        entry = AuditLogORM(
            tenant_id=actor.tenant_id,
            actor_id=actor.actor_id,
            actor_role=actor.actor_role.value,
            action=action,
            resource_type=resource_type,
            resource_id=resource_id,
            outcome=outcome,
            details_json=sanitized,
            correlation_id=actor.correlation_id,
        )
        db.add(entry)
        db.flush()
        return entry

    def list_logs(
        self,
        db: Session,
        tenant_id: str,
        action: str | None = None,
        limit: int = 100,
    ) -> list[AuditLogORM]:
        q = db.query(AuditLogORM).filter(AuditLogORM.tenant_id == tenant_id)
        if action:
            q = q.filter(AuditLogORM.action == action)
        return q.order_by(AuditLogORM.timestamp.desc()).limit(limit).all()

    @staticmethod
    def _redact(payload: dict[str, Any]) -> dict[str, Any]:
        secret_tokens = ("secret", "password", "token", "api_key", "private_key")
        cleaned: dict[str, Any] = {}
        for k, v in payload.items():
            if any(tok in k.lower() for tok in secret_tokens):
                cleaned[k] = "***REDACTED***"
            elif isinstance(v, dict):
                cleaned[k] = AuditService._redact(v)
            else:
                cleaned[k] = v
        return cleaned


class PolicyEngine:
    """RBAC + ABAC policy evaluator enforced on both Discovery and Execution."""

    def evaluate(
        self,
        db: Session,
        actor: ActorContext,
        permissions: list[str],
        category: str,
        requires_approval_flag: bool = False,
        resource_tenant_id: str | None = None,
    ) -> PolicyDecision:
        # Hard tenant boundary first
        if resource_tenant_id is not None and resource_tenant_id != actor.tenant_id:
            raise TenantIsolationError(
                "Cross-tenant access denied",
                details={"actor_tenant": actor.tenant_id, "resource_tenant": resource_tenant_id},
            )

        policies = (
            db.query(PolicyORM)
            .filter(PolicyORM.tenant_id == actor.tenant_id, PolicyORM.enabled.is_(True))
            .order_by(PolicyORM.priority.asc())
            .all()
        )

        # Admin override for allow, though explicit manifest approval gates can still be respected unless admin bypasses
        require_approval = requires_approval_flag and actor.actor_role != ActorRole.ADMIN

        for pol in policies:
            if not self._matches_policy(pol, actor.actor_role.value, permissions, category):
                continue

            if pol.effect == "deny":
                return PolicyDecision(
                    allowed=False,
                    requires_approval=False,
                    matched_policy=pol.name,
                    reason=f"Denied by policy '{pol.name}' for role '{actor.actor_role.value}'",
                )
            if pol.effect == "require_approval":
                if actor.actor_role not in (ActorRole.ADMIN, ActorRole.APPROVER):
                    require_approval = True
            if pol.effect == "allow":
                return PolicyDecision(
                    allowed=True,
                    requires_approval=require_approval,
                    matched_policy=pol.name,
                    reason=f"Allowed by policy '{pol.name}'",
                )

        # Default deny if no allow policy matched (except admin)
        if actor.actor_role == ActorRole.ADMIN:
            return PolicyDecision(allowed=True, requires_approval=False, matched_policy="admin-builtin")
        return PolicyDecision(
            allowed=False,
            requires_approval=False,
            matched_policy=None,
            reason="Default deny: no matching allow policy",
        )

    def enforce(
        self,
        db: Session,
        actor: ActorContext,
        manifest: CapabilityManifest,
        resource_tenant_id: str | None = None,
    ) -> PolicyDecision:
        decision = self.evaluate(
            db=db,
            actor=actor,
            permissions=manifest.permissions,
            category=manifest.category,
            requires_approval_flag=manifest.requires_approval,
            resource_tenant_id=resource_tenant_id,
        )
        if not decision.allowed:
            raise PolicyDeniedError(
                decision.reason,
                details={
                    "capability": manifest.name,
                    "actor_role": actor.actor_role.value,
                    "required_permissions": manifest.permissions,
                    "policy": decision.matched_policy,
                },
            )
        return decision

    @staticmethod
    def _matches_policy(
        policy: PolicyORM,
        role: str,
        permissions: list[str],
        category: str,
    ) -> bool:
        roles = policy.roles_json or []
        if roles and "*" not in roles and role not in roles:
            return False

        pol_perms = policy.permissions_json or []
        pol_cats = policy.categories_json or []

        perm_match = (
            not pol_perms
            or "*" in pol_perms
            or any(p in pol_perms for p in permissions)
        )
        cat_match = (
            not pol_cats
            or "*" in pol_cats
            or any(category.startswith(c.rstrip("*")) for c in pol_cats)
        )

        # For deny/require_approval rules, require at least one specific selector (perm or cat) to match
        if policy.effect in ("deny", "require_approval"):
            if pol_perms and pol_cats:
                return perm_match or cat_match
            if pol_perms:
                return perm_match
            if pol_cats:
                return cat_match
            return True

        return perm_match and cat_match


class AuthenticationService:
    """Validates tenant existence and optional API keys."""

    @staticmethod
    def hash_api_key(raw_key: str) -> str:
        return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()

    def resolve_tenant(self, db: Session, tenant_identifier: str) -> TenantORM:
        tenant = (
            db.query(TenantORM)
            .filter((TenantORM.id == tenant_identifier) | (TenantORM.slug == tenant_identifier))
            .first()
        )
        if tenant is None:
            raise TenantIsolationError(
                f"Unknown or inactive tenant '{tenant_identifier}'",
                details={"tenant": tenant_identifier},
            )
        return tenant

    def verify_api_key(self, db: Session, tenant_id: str, raw_key: str) -> UserORM | None:
        digest = self.hash_api_key(raw_key)
        return (
            db.query(UserORM)
            .filter(
                UserORM.tenant_id == tenant_id,
                UserORM.api_key_hash == digest,
                UserORM.is_active.is_(True),
            )
            .first()
        )
