"""FastAPI dependency injection for database sessions, tenant/actor context, and rate limiting."""

from __future__ import annotations

from typing import Generator
from uuid import uuid4

from fastapi import Depends, Header, Request
from sqlalchemy.orm import Session

from core.config.settings import get_settings
from core.domain.models import ActorContext, ActorRole
from core.exceptions.errors import CapabilityOSError, PolicyDeniedError
from infrastructure.cache.ttl_cache import SlidingWindowRateLimiter
from infrastructure.database.models import ProjectORM
from infrastructure.database.session import DatabaseManager, get_db_manager
from modules.security.service import AuthenticationService

_rate_limiter = SlidingWindowRateLimiter(
    max_requests=get_settings().rate_limit_requests_per_minute,
    window_seconds=60,
)


class RateLimitExceededError(CapabilityOSError):
    error_code = "RATE_LIMIT_EXCEEDED"
    http_status = 429


def get_db(request: Request) -> Generator[Session, None, None]:
    db_mgr: DatabaseManager = getattr(request.app.state, "db_manager", None) or get_db_manager()
    with db_mgr.session() as db:
        yield db


def get_actor_context(
    request: Request,
    db: Session = Depends(get_db),
    x_tenant_id: str | None = Header(default=None, alias="X-Tenant-ID"),
    x_actor_id: str | None = Header(default=None, alias="X-Actor-ID"),
    x_actor_role: str | None = Header(default=None, alias="X-Actor-Role"),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    x_correlation_id: str | None = Header(default=None, alias="X-Correlation-ID"),
) -> ActorContext:
    settings = get_settings()
    auth = AuthenticationService()

    tenant_lookup = x_tenant_id or settings.default_tenant_slug
    tenant = auth.resolve_tenant(db, tenant_lookup)

    if not _rate_limiter.allow(tenant.id):
        raise RateLimitExceededError("Tenant API rate limit exceeded")

    role_val = (x_actor_role or ActorRole.ENGINEER.value).lower()
    try:
        role = ActorRole(role_val)
    except ValueError:
        role = ActorRole.VIEWER

    actor_id = x_actor_id or "platform-engineer"
    if settings.enforce_api_key:
        if not x_api_key:
            raise PolicyDeniedError("Missing X-API-Key header")
        user = auth.verify_api_key(db, tenant.id, x_api_key)
        if user is None:
            raise PolicyDeniedError("Invalid or revoked API key")
        actor_id = user.email
        role = ActorRole(user.role)

    project = db.query(ProjectORM).filter(ProjectORM.tenant_id == tenant.id).first()
    corr_id = getattr(request.state, "correlation_id", None) or x_correlation_id or f"req_{uuid4().hex[:12]}"

    return ActorContext(
        tenant_id=tenant.id,
        project_id=project.id if project else None,
        actor_id=actor_id,
        actor_role=role,
        correlation_id=corr_id,
    )
