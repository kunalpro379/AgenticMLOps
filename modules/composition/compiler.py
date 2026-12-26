"""Capability Composition DAG Compiler: cycle detection, parallel waves, and schema binding."""

from __future__ import annotations

from collections import deque
from typing import Any

from pydantic import BaseModel, Field

from core.exceptions.errors import WorkflowCompilationError


class WorkflowNodeSpec(BaseModel):
    id: str
    capability: str
    version: str | None = None
    depends_on: list[str] = Field(default_factory=list)
    inputs: dict[str, Any] = Field(default_factory=dict)
    requires_approval: bool = False


class WorkflowDAGSpec(BaseModel):
    nodes: list[WorkflowNodeSpec]


class CompiledWorkflowPlan(BaseModel):
    waves: list[list[str]]
    node_map: dict[str, WorkflowNodeSpec]
    edges: list[tuple[str, str]]


class DAGCompiler:
    """Validates DAG acyclicity via Kahn's algorithm and computes parallel topological waves."""

    def compile(
        self,
        dag: WorkflowDAGSpec | dict[str, Any],
        known_capabilities: set[str] | None = None,
    ) -> CompiledWorkflowPlan:
        spec = dag if isinstance(dag, WorkflowDAGSpec) else WorkflowDAGSpec.model_validate(dag)
        if not spec.nodes:
            raise WorkflowCompilationError("Workflow DAG must contain at least one node")

        node_map: dict[str, WorkflowNodeSpec] = {}
        for node in spec.nodes:
            if node.id in node_map:
                raise WorkflowCompilationError(f"Duplicate node id '{node.id}' in workflow DAG")
            if known_capabilities is not None and node.capability not in known_capabilities:
                raise WorkflowCompilationError(
                    f"Node '{node.id}' references unknown capability '{node.capability}'"
                )
            node_map[node.id] = node

        in_degree: dict[str, int] = {nid: 0 for nid in node_map}
        adjacency: dict[str, list[str]] = {nid: [] for nid in node_map}
        edges: list[tuple[str, str]] = []

        for node in spec.nodes:
            for dep in node.depends_on:
                if dep not in node_map:
                    raise WorkflowCompilationError(
                        f"Node '{node.id}' depends on missing node '{dep}'"
                    )
                if dep == node.id:
                    raise WorkflowCompilationError(f"Node '{node.id}' cannot depend on itself")
                adjacency[dep].append(node.id)
                in_degree[node.id] += 1
                edges.append((dep, node.id))

        # Kahn's topological sort grouped into concurrent execution waves
        queue = deque(sorted([nid for nid, deg in in_degree.items() if deg == 0]))
        waves: list[list[str]] = []
        visited = 0

        while queue:
            wave = list(queue)
            queue.clear()
            waves.append(wave)
            visited += len(wave)
            next_ready: list[str] = []
            for nid in wave:
                for nxt in adjacency[nid]:
                    in_degree[nxt] -= 1
                    if in_degree[nxt] == 0:
                        next_ready.append(nxt)
            for nxt in sorted(next_ready):
                queue.append(nxt)

        if visited != len(node_map):
            raise WorkflowCompilationError("Cycle detected in workflow DAG")

        return CompiledWorkflowPlan(waves=waves, node_map=node_map, edges=edges)

    @staticmethod
    def resolve_inputs(
        raw_inputs: dict[str, Any],
        workflow_inputs: dict[str, Any],
        completed_outputs: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        """Resolve '$inputs.<key>' and '$steps.<node_id>.output.<key>' bindings recursively."""

        def _resolve_val(val: Any) -> Any:
            if isinstance(val, str) and val.startswith("$"):
                if val.startswith("$inputs."):
                    return _walk_path(workflow_inputs, val[len("$inputs.") :])
                if val.startswith("$steps."):
                    rest = val[len("$steps.") :]
                    parts = rest.split(".")
                    step_id = parts[0]
                    step_out = completed_outputs.get(step_id, {})
                    if len(parts) >= 2 and parts[1] == "output":
                        sub_path = ".".join(parts[2:])
                    else:
                        sub_path = ".".join(parts[1:])
                    return _walk_path(step_out, sub_path) if sub_path else step_out
            if isinstance(val, dict):
                return {k: _resolve_val(v) for k, v in val.items()}
            if isinstance(val, list):
                return [_resolve_val(v) for v in val]
            return val

        def _walk_path(obj: Any, path: str) -> Any:
            cur = obj
            for part in path.split("."):
                if not part:
                    continue
                if isinstance(cur, dict) and part in cur:
                    cur = cur[part]
                else:
                    return None
            return cur

        return {k: _resolve_val(v) for k, v in raw_inputs.items()}
