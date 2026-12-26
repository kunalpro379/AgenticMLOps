"""Capability Registry, Immutable Version Manager, and Manifest Provenance Validator."""

from __future__ import annotations

from typing import Any

import yaml
from sqlalchemy.orm import Session

from core.domain.models import (
    ActorContext,
    CapabilityManifest,
    CapabilityStatus,
)
from core.exceptions.errors import ConflictError, NotFoundError, ValidationError
from infrastructure.database.models import (
    CapabilityDependencyORM,
    CapabilityORM,
    CapabilityPermissionORM,
    CapabilitySchemaORM,
    CapabilityVersionORM,
)
from modules.security.service import AuditService


class CapabilityRegistryService:
    """Manages capability registration, immutable semver versions, and SHA-256 verification."""

    def __init__(self) -> None:
        self._audit = AuditService()

    @staticmethod
    def parse_manifest(raw: dict[str, Any] | str | CapabilityManifest) -> CapabilityManifest:
        if isinstance(raw, CapabilityManifest):
            return raw
        if isinstance(raw, str):
            loaded = yaml.safe_load(raw)
            if not isinstance(loaded, dict):
                raise ValidationError("YAML manifest must deserialize to a mapping")
            raw = loaded
        try:
            return CapabilityManifest.model_validate(raw)
        except Exception as exc:
            raise ValidationError(f"Invalid capability manifest: {exc}") from exc

    def register(
        self,
        db: Session,
        actor: ActorContext,
        raw_manifest: dict[str, Any] | str | CapabilityManifest,
        source_id: str | None = None,
        upsert_if_exists: bool = False,
    ) -> dict[str, Any]:
        manifest = self.parse_manifest(raw_manifest)
        existing = (
            db.query(CapabilityORM)
            .filter(CapabilityORM.tenant_id == actor.tenant_id, CapabilityORM.name == manifest.name)
            .first()
        )
        if existing is not None:
            if upsert_if_exists:
                existing_ver = (
                    db.query(CapabilityVersionORM)
                    .filter(
                        CapabilityVersionORM.capability_id == existing.id,
                        CapabilityVersionORM.version == manifest.version,
                    )
                    .first()
                )
                if existing_ver is not None:
                    return self.serialize_capability(existing, existing_ver)
                return self.publish_version(db, actor, existing.id, manifest)
            raise ConflictError(
                f"Capability '{manifest.name}' already exists; use publish_version for new versions"
            )

        cap = CapabilityORM(
            tenant_id=actor.tenant_id,
            source_id=source_id,
            name=manifest.name,
            source_type=manifest.source.value,
            category=manifest.category,
            description=manifest.description,
            tags_json=manifest.tags,
            status=CapabilityStatus.ACTIVE.value,
            latest_version=manifest.version,
        )
        db.add(cap)
        db.flush()

        ver = self._create_version_record(db, cap, manifest)
        self._audit.record(
            db,
            actor,
            action="capability.registered",
            resource_type="capability",
            resource_id=cap.id,
            details={
                "name": cap.name,
                "version": ver.version,
                "category": cap.category,
                "sha256": ver.manifest_sha256,
            },
        )
        return self.serialize_capability(cap, ver)

    def publish_version(
        self,
        db: Session,
        actor: ActorContext,
        capability_id: str,
        raw_manifest: dict[str, Any] | str | CapabilityManifest,
    ) -> dict[str, Any]:
        manifest = self.parse_manifest(raw_manifest)
        cap = (
            db.query(CapabilityORM)
            .filter(CapabilityORM.id == capability_id, CapabilityORM.tenant_id == actor.tenant_id)
            .first()
        )
        if cap is None:
            raise NotFoundError(f"Capability '{capability_id}' not found")

        dup = (
            db.query(CapabilityVersionORM)
            .filter(
                CapabilityVersionORM.capability_id == cap.id,
                CapabilityVersionORM.version == manifest.version,
            )
            .first()
        )
        if dup is not None:
            raise ConflictError(
                f"Immutable version '{manifest.version}' already exists for '{cap.name}'"
            )

        ver = self._create_version_record(db, cap, manifest)
        cap.latest_version = manifest.version
        cap.description = manifest.description
        cap.category = manifest.category
        cap.tags_json = manifest.tags
        db.flush()

        self._audit.record(
            db,
            actor,
            action="capability.version_published",
            resource_type="capability_version",
            resource_id=ver.id,
            details={"capability_id": cap.id, "version": ver.version, "sha256": ver.manifest_sha256},
        )
        return self.serialize_capability(cap, ver)

    def get(
        self,
        db: Session,
        tenant_id: str,
        capability_id_or_name: str,
        version: str | None = None,
    ) -> dict[str, Any]:
        cap = (
            db.query(CapabilityORM)
            .filter(
                CapabilityORM.tenant_id == tenant_id,
                (
                    (CapabilityORM.id == capability_id_or_name)
                    | (CapabilityORM.name == capability_id_or_name)
                ),
            )
            .first()
        )
        if cap is None:
            raise NotFoundError(f"Capability '{capability_id_or_name}' not found")

        target_ver = version or cap.latest_version
        ver = (
            db.query(CapabilityVersionORM)
            .filter(
                CapabilityVersionORM.capability_id == cap.id,
                CapabilityVersionORM.version == target_ver,
            )
            .first()
        )
        if ver is None:
            raise NotFoundError(f"Version '{target_ver}' not found for capability '{cap.name}'")
        return self.serialize_capability(cap, ver)

    def get_manifest_and_ids(
        self,
        db: Session,
        tenant_id: str,
        capability_id_or_name: str,
        version: str | None = None,
    ) -> tuple[CapabilityORM, CapabilityVersionORM, CapabilityManifest]:
        cap = (
            db.query(CapabilityORM)
            .filter(
                CapabilityORM.tenant_id == tenant_id,
                (
                    (CapabilityORM.id == capability_id_or_name)
                    | (CapabilityORM.name == capability_id_or_name)
                ),
            )
            .first()
        )
        if cap is None:
            raise NotFoundError(f"Capability '{capability_id_or_name}' not found")
        target_ver = version or cap.latest_version
        ver = (
            db.query(CapabilityVersionORM)
            .filter(
                CapabilityVersionORM.capability_id == cap.id,
                CapabilityVersionORM.version == target_ver,
            )
            .first()
        )
        if ver is None:
            raise NotFoundError(f"Version '{target_ver}' not found for capability '{cap.name}'")

        manifest = CapabilityManifest.model_validate(ver.manifest_json)
        # Cryptographic provenance verification
        expected = manifest.compute_sha256()
        if expected != ver.manifest_sha256:
            raise ValidationError(
                "Manifest integrity check failed (SHA-256 mismatch)",
                details={"expected": expected, "stored": ver.manifest_sha256},
            )
        return cap, ver, manifest

    def list_capabilities(
        self,
        db: Session,
        tenant_id: str,
        category: str | None = None,
        source_type: str | None = None,
        status: str = "active",
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        q = db.query(CapabilityORM).filter(CapabilityORM.tenant_id == tenant_id)
        if status:
            q = q.filter(CapabilityORM.status == status)
        if category:
            q = q.filter(CapabilityORM.category.startswith(category))
        if source_type:
            q = q.filter(CapabilityORM.source_type == source_type)
        caps = q.order_by(CapabilityORM.name.asc()).offset(offset).limit(limit).all()
        results: list[dict[str, Any]] = []
        for cap in caps:
            ver = (
                db.query(CapabilityVersionORM)
                .filter(
                    CapabilityVersionORM.capability_id == cap.id,
                    CapabilityVersionORM.version == cap.latest_version,
                )
                .first()
            )
            if ver is not None:
                results.append(self.serialize_capability(cap, ver))
        return results

    def _create_version_record(
        self,
        db: Session,
        cap: CapabilityORM,
        manifest: CapabilityManifest,
    ) -> CapabilityVersionORM:
        digest = manifest.compute_sha256()
        ver = CapabilityVersionORM(
            capability_id=cap.id,
            version=manifest.version,
            manifest_json=manifest.model_dump(mode="json"),
            manifest_sha256=digest,
            runtime_type=manifest.runtime.type.value,
            entrypoint=manifest.entrypoint,
            limits_json=manifest.limits.model_dump(mode="json"),
            is_immutable=True,
        )
        db.add(ver)
        db.flush()

        db.add(
            CapabilitySchemaORM(
                version_id=ver.id,
                input_schema_json=manifest.input_schema,
                output_schema_json=manifest.output_schema,
            )
        )
        for dep in manifest.dependencies:
            db.add(
                CapabilityDependencyORM(
                    version_id=ver.id,
                    package_name=dep.package,
                    version_constraint=dep.constraint,
                    approved_status="approved",
                )
            )
        for perm in manifest.permissions:
            db.add(
                CapabilityPermissionORM(
                    version_id=ver.id,
                    permission_scope=perm,
                    requires_approval=manifest.requires_approval,
                )
            )
        db.flush()
        return ver

    @staticmethod
    def serialize_capability(cap: CapabilityORM, ver: CapabilityVersionORM) -> dict[str, Any]:
        manifest = ver.manifest_json
        return {
            "id": cap.id,
            "tenant_id": cap.tenant_id,
            "source_id": cap.source_id,
            "name": cap.name,
            "source": cap.source_type,
            "category": cap.category,
            "description": cap.description,
            "tags": cap.tags_json,
            "status": cap.status,
            "version": ver.version,
            "version_id": ver.id,
            "manifest_sha256": ver.manifest_sha256,
            "runtime": manifest.get("runtime", {}),
            "dependencies": manifest.get("dependencies", []),
            "permissions": manifest.get("permissions", []),
            "requires_approval": manifest.get("requires_approval", False),
            "input_schema": manifest.get("input_schema", {}),
            "output_schema": manifest.get("output_schema", {}),
            "limits": manifest.get("limits", {}),
            "manifest": manifest,
            "created_at": cap.created_at.isoformat() if cap.created_at else None,
        }
