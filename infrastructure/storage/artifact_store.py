"""Artifact blob storage abstraction (Local FS with S3/MinIO compatible URI contract)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from core.config.settings import get_settings
from core.domain.models import ArtifactRef


class ArtifactStore:
    """Tenant-partitioned artifact store computing SHA-256 digests for provenance."""

    def __init__(self, root_dir: Path | None = None) -> None:
        self.root_dir = root_dir or get_settings().artifacts_dir
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def _safe_tenant_dir(self, tenant_id: str, namespace: str) -> Path:
        clean_tenant = "".join(c for c in tenant_id if c.isalnum() or c in "-_")
        clean_ns = "".join(c for c in namespace if c.isalnum() or c in "-_")
        path = self.root_dir / clean_tenant / clean_ns
        path.mkdir(parents=True, exist_ok=True)
        return path

    def save_bytes(
        self,
        tenant_id: str,
        namespace: str,
        filename: str,
        data: bytes,
        artifact_type: str = "file",
        metadata: dict[str, Any] | None = None,
    ) -> ArtifactRef:
        safe_name = Path(filename).name
        target = self._safe_tenant_dir(tenant_id, namespace) / safe_name
        target.write_bytes(data)
        digest = hashlib.sha256(data).hexdigest()
        return ArtifactRef(
            name=safe_name,
            artifact_type=artifact_type,
            object_uri=str(target.resolve()),
            sha256=digest,
            size_bytes=len(data),
            metadata=metadata or {},
        )

    def save_json(
        self,
        tenant_id: str,
        namespace: str,
        filename: str,
        payload: Any,
        artifact_type: str = "json",
        metadata: dict[str, Any] | None = None,
    ) -> ArtifactRef:
        encoded = json.dumps(payload, indent=2, default=str).encode("utf-8")
        return self.save_bytes(
            tenant_id=tenant_id,
            namespace=namespace,
            filename=filename,
            data=encoded,
            artifact_type=artifact_type,
            metadata=metadata,
        )

    def compute_file_sha256(self, file_path: str | Path) -> str:
        h = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()
