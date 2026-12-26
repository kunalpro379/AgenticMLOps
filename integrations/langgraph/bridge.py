"""LangGraph Deferred-Discovery Bridge exposing compact meta-tools over Capability OS."""

from __future__ import annotations

from typing import Any

from integrations.external.sdk import CapabilityOSClient


class LangGraphDeferredToolkit:
    """
    Provides the 3 deferred-discovery meta-operations for any LangGraph agent:
      1. discover_capabilities (semantic + permission-filtered compact search)
      2. load_capability_schema (on-demand full manifest & JSON schema load)
      3. execute_capability (governed isolated execution)
    """

    def __init__(self, client: CapabilityOSClient) -> None:
        self.client = client

    def discover_capabilities(
        self,
        query: str,
        category: str | None = None,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Discover permitted capabilities matching natural-language intent without bloating context."""
        return self.client.discover(query=query, category=category, top_k=top_k, include_full_schema=False)

    def load_capability_schema(self, capability_name: str, version: str | None = None) -> dict[str, Any]:
        """Load the signed manifest and input/output JSON schema for a selected capability."""
        return self.client.load_schema(capability_name, version=version)

    def execute_capability(
        self,
        capability_name: str,
        inputs: dict[str, Any],
        version: str | None = None,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        """Execute a discovered capability through Capability OS Policy & Execution Engine."""
        return self.client.execute(
            capability_id_or_name=capability_name,
            inputs=inputs,
            version=version,
            idempotency_key=idempotency_key,
        )
