"""Capability OS Model Context Protocol (MCP) Server exposing dynamic discovery & execution."""

from __future__ import annotations

import json
from typing import Any

from automl.capabilities_pack import register_builtin_automl_capabilities
from automl.deployment.serving import ModelServingService
from core.domain.models import ActorContext, ActorRole
from infrastructure.database.session import get_db_manager
from modules.capabilities.service import CapabilityRegistryService
from modules.discovery.service import HybridDiscoveryService
from modules.execution.service import ExecutionManager


def create_capability_os_mcp_server():
    """Build an official MCP SDK server exposing Capability OS control-plane tools."""
    from mcp.server import MCPServer

    mcp_server = MCPServer("capability-os")
    db_mgr = get_db_manager()
    tenant_id, project_id = db_mgr.bootstrap_default_tenant()

    def _actor() -> ActorContext:
        return ActorContext(
            tenant_id=tenant_id,
            project_id=project_id,
            actor_id="mcp-client",
            actor_role=ActorRole.AGENT,
        )

    with db_mgr.session() as db:
        register_builtin_automl_capabilities(db, _actor())

    @mcp_server.tool()
    def discover_capabilities(query: str, category: str = "", top_k: int = 5) -> str:
        """Discover permitted enterprise & AutoML capabilities using hybrid semantic search."""
        with db_mgr.session() as db:
            results = HybridDiscoveryService().search(
                db=db,
                actor=_actor(),
                query=query,
                category=category or None,
                top_k=top_k,
            )
            return json.dumps(results, indent=2, default=str)

    @mcp_server.tool()
    def inspect_capability(capability_name: str) -> str:
        """Load full signed manifest and input/output JSON schemas for a discovered capability."""
        with db_mgr.session() as db:
            cap = CapabilityRegistryService().get(db, tenant_id, capability_name)
            return json.dumps(cap, indent=2, default=str)

    @mcp_server.tool()
    def execute_capability(capability_name: str, inputs_json: str) -> str:
        """Execute any registered Capability OS capability safely through policy & runtime engine."""
        inputs: dict[str, Any] = json.loads(inputs_json) if inputs_json else {}
        with db_mgr.session() as db:
            res = ExecutionManager().execute_capability(
                db=db,
                actor=_actor(),
                capability_id_or_name=capability_name,
                inputs=inputs,
            )
            return json.dumps(res, indent=2, default=str)

    @mcp_server.tool()
    def list_deployed_models() -> str:
        """List active deployed ML models and their live inference endpoints."""
        with db_mgr.session() as db:
            models = ModelServingService().list_models(db, tenant_id)
            return json.dumps(models, indent=2, default=str)

    return mcp_server


if __name__ == "__main__":
    server = create_capability_os_mcp_server()
    server.run()
