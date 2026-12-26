"""Encrypted credential vault & secret reference manager (Vault/KMS compatible contract)."""

from __future__ import annotations

import base64
import hashlib
import json
from typing import Any
from uuid import uuid4

from cryptography.fernet import Fernet
from sqlalchemy.orm import Session

from core.config.settings import get_settings
from core.domain.models import ActorContext
from core.exceptions.errors import NotFoundError, TenantIsolationError
from infrastructure.database.models import ConnectionORM
from modules.security.service import AuditService


class CredentialManager:
    """Stores tenant-scoped encrypted secrets and resolves them only for authorized runtimes."""

    def __init__(self, secret_key: str | None = None) -> None:
        raw = (secret_key or get_settings().secret_key).encode("utf-8")
        derived = base64.urlsafe_b64encode(hashlib.sha256(raw).digest())
        self._fernet = Fernet(derived)
        self._audit = AuditService()

    def create_connection(
        self,
        db: Session,
        actor: ActorContext,
        name: str,
        provider: str,
        secrets: dict[str, str],
        allowed_domains: list[str] | None = None,
    ) -> dict[str, Any]:
        secret_ref = f"vault://{actor.tenant_id}/{provider}/{uuid4().hex[:12]}"
        encrypted = self._fernet.encrypt(json.dumps(secrets).encode("utf-8")).decode("utf-8")
        conn = ConnectionORM(
            tenant_id=actor.tenant_id,
            name=name,
            provider=provider,
            secret_ref=secret_ref,
            encrypted_payload=encrypted,
            allowed_domains_json=allowed_domains or [],
        )
        db.add(conn)
        db.flush()
        self._audit.record(
            db,
            actor,
            action="credential.created",
            resource_type="connection",
            resource_id=conn.id,
            details={"name": name, "provider": provider, "secret_ref": secret_ref},
        )
        return {
            "id": conn.id,
            "name": conn.name,
            "provider": conn.provider,
            "secret_ref": conn.secret_ref,
            "allowed_domains": conn.allowed_domains_json,
        }

    def resolve_secret_ref(
        self,
        db: Session,
        tenant_id: str,
        secret_ref: str,
    ) -> dict[str, str]:
        conn = db.query(ConnectionORM).filter(ConnectionORM.secret_ref == secret_ref).first()
        if conn is None:
            raise NotFoundError(f"Credential reference '{secret_ref}' not found")
        if conn.tenant_id != tenant_id:
            raise TenantIsolationError("Cross-tenant credential access denied")
        decrypted = self._fernet.decrypt(conn.encrypted_payload.encode("utf-8")).decode("utf-8")
        return json.loads(decrypted)

    def list_connections(self, db: Session, tenant_id: str) -> list[dict[str, Any]]:
        rows = db.query(ConnectionORM).filter(ConnectionORM.tenant_id == tenant_id).all()
        return [
            {
                "id": r.id,
                "name": r.name,
                "provider": r.provider,
                "secret_ref": r.secret_ref,
                "allowed_domains": r.allowed_domains_json,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in rows
        ]
