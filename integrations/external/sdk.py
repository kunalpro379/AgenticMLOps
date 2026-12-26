"""Framework-Independent Python Agent SDK for Capability OS (Local Control Plane & HTTP modes)."""

from __future__ import annotations

from typing import Any

import httpx
from sqlalchemy.orm import Session

from core.domain.models import ActorContext
from modules.capabilities.service import CapabilityRegistryService
from modules.discovery.service import HybridDiscoveryService
from modules.execution.service import ExecutionManager
from modules.workflows.service import WorkflowService


class CapabilityOSClient:
    """
    Framework-independent SDK enabling LangGraph, OpenAI, or custom agents
    to dynamically discover, inspect, compose, and execute capabilities.
    """

    def __init__(
        self,
        actor: ActorContext,
        db: Session | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self.actor = actor
        self._db = db
        self._base_url = base_url.rstrip("/") if base_url else None
        self._api_key = api_key
        self._discovery = HybridDiscoveryService()
        self._registry = CapabilityRegistryService()
        self._executor = ExecutionManager()
        self._workflows = WorkflowService()

    def _headers(self) -> dict[str, str]:
        h = {
            "X-Tenant-ID": self.actor.tenant_id,
            "X-Actor-ID": self.actor.actor_id,
            "X-Actor-Role": self.actor.actor_role.value,
        }
        if self._api_key:
            h["X-API-Key"] = self._api_key
        return h

    def discover(
        self,
        query: str,
        category: str | None = None,
        top_k: int = 5,
        include_full_schema: bool = False,
    ) -> list[dict[str, Any]]:
        if self._db is not None:
            return self._discovery.search(
                db=self._db,
                actor=self.actor,
                query=query,
                category=category,
                top_k=top_k,
                include_full_schema=include_full_schema,
            )
        assert self._base_url is not None
        resp = httpx.post(
            f"{self._base_url}/api/v1/discovery/search",
            json={
                "query": query,
                "category": category,
                "top_k": top_k,
                "include_full_schema": include_full_schema,
            },
            headers=self._headers(),
            timeout=30.0,
        )
        resp.raise_for_status()
        return resp.json().get("results", [])

    def load_schema(self, capability_id_or_name: str, version: str | None = None) -> dict[str, Any]:
        if self._db is not None:
            return self._registry.get(self._db, self.actor.tenant_id, capability_id_or_name, version=version)
        assert self._base_url is not None
        resp = httpx.get(
            f"{self._base_url}/api/v1/capabilities/{capability_id_or_name}",
            headers=self._headers(),
            timeout=30.0,
        )
        resp.raise_for_status()
        return resp.json()

    def execute(
        self,
        capability_id_or_name: str,
        inputs: dict[str, Any],
        version: str | None = None,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        if self._db is not None:
            return self._executor.execute_capability(
                db=self._db,
                actor=self.actor,
                capability_id_or_name=capability_id_or_name,
                inputs=inputs,
                version=version,
                idempotency_key=idempotency_key,
            )
        assert self._base_url is not None
        headers = self._headers()
        if idempotency_key:
            headers["Idempotency-Key"] = idempotency_key
        resp = httpx.post(
            f"{self._base_url}/api/v1/executions",
            json={
                "capability": capability_id_or_name,
                "version": version,
                "inputs": inputs,
                "sync": True,
            },
            headers=headers,
            timeout=300.0,
        )
        resp.raise_for_status()
        return resp.json()
