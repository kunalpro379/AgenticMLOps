"""Workflow Service & Concurrent Checkpointing DAG Executor."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Any

from sqlalchemy.orm import Session

from core.domain.models import ActorContext, ExecutionStatus
from core.exceptions.errors import NotFoundError
from infrastructure.database.models import CapabilityORM, WorkflowORM, WorkflowRunORM
from infrastructure.database.session import DatabaseManager
from modules.composition.compiler import DAGCompiler, WorkflowDAGSpec
from modules.execution.service import ExecutionManager
from modules.security.service import AuditService


class WorkflowService:
    """Compiles, persists, and executes multi-capability DAG workflows with checkpoints."""

    def __init__(
        self,
        db_manager: DatabaseManager | None = None,
        execution_manager: ExecutionManager | None = None,
    ) -> None:
        self._db_manager = db_manager
        self._compiler = DAGCompiler()
        self._executor = execution_manager or ExecutionManager()
        self._audit = AuditService()

    def create_workflow(
        self,
        db: Session,
        actor: ActorContext,
        name: str,
        dag: dict[str, Any] | WorkflowDAGSpec,
        description: str = "",
        version: str = "1.0.0",
    ) -> dict[str, Any]:
        known = {
            c.name
            for c in db.query(CapabilityORM)
            .filter(CapabilityORM.tenant_id == actor.tenant_id, CapabilityORM.status == "active")
            .all()
        }
        known_ids = {
            c.id
            for c in db.query(CapabilityORM)
            .filter(CapabilityORM.tenant_id == actor.tenant_id, CapabilityORM.status == "active")
            .all()
        }
        plan = self._compiler.compile(dag, known_capabilities=(known | known_ids))

        dag_dict = dag.model_dump(mode="json") if isinstance(dag, WorkflowDAGSpec) else dag
        wf = WorkflowORM(
            tenant_id=actor.tenant_id,
            name=name,
            version=version,
            description=description,
            dag_json={**dag_dict, "compiled_waves": plan.waves},
            status="active",
        )
        db.add(wf)
        db.flush()

        self._audit.record(
            db,
            actor,
            action="workflow.created",
            resource_type="workflow",
            resource_id=wf.id,
            details={"name": name, "nodes": len(plan.node_map), "waves": plan.waves},
        )
        return self.serialize_workflow(wf)

    def run_workflow(
        self,
        db: Session,
        actor: ActorContext,
        workflow_id: str,
        inputs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        wf = (
            db.query(WorkflowORM)
            .filter(WorkflowORM.id == workflow_id, WorkflowORM.tenant_id == actor.tenant_id)
            .first()
        )
        if wf is None:
            raise NotFoundError(f"Workflow '{workflow_id}' not found")

        plan = self._compiler.compile({"nodes": wf.dag_json.get("nodes", [])})
        run = WorkflowRunORM(
            tenant_id=actor.tenant_id,
            workflow_id=wf.id,
            status="RUNNING",
            inputs_json=inputs or {},
            node_states_json={},
            outputs_json={},
            checkpoint_json={"completed_waves": []},
        )
        db.add(run)
        db.flush()

        completed_outputs: dict[str, dict[str, Any]] = {}
        node_states: dict[str, Any] = {}
        completed_waves: list[int] = []

        use_parallel_threads = (
            self._db_manager is not None
            and not self._db_manager.database_url.startswith("sqlite")
        )
        for wave_idx, wave in enumerate(plan.waves):
            if len(wave) > 1 and use_parallel_threads:
                # Execute independent sibling nodes concurrently using dedicated sessions (PostgreSQL)
                wave_results: dict[str, dict[str, Any]] = {}
                with ThreadPoolExecutor(max_workers=min(4, len(wave))) as pool:
                    futures = {}
                    for nid in wave:
                        node = plan.node_map[nid]
                        resolved = self._compiler.resolve_inputs(
                            node.inputs, run.inputs_json, completed_outputs
                        )
                        futures[
                            pool.submit(
                                self._run_node_isolated,
                                actor,
                                node.capability,
                                node.version,
                                resolved,
                            )
                        ] = nid
                    for fut in as_completed(futures):
                        nid = futures[fut]
                        wave_results[nid] = fut.result()
            else:
                wave_results = {}
                for nid in wave:
                    node = plan.node_map[nid]
                    resolved = self._compiler.resolve_inputs(
                        node.inputs, run.inputs_json, completed_outputs
                    )
                    wave_results[nid] = self._executor.execute_capability(
                        db=db,
                        actor=actor,
                        capability_id_or_name=node.capability,
                        inputs=resolved,
                        version=node.version,
                    )

            paused = False
            failed_msg: str | None = None
            for nid in wave:
                res = wave_results[nid]
                node_states[nid] = {
                    "execution_id": res["execution_id"],
                    "status": res["status"],
                    "metrics": res.get("metrics", {}),
                }
                if res["status"] == ExecutionStatus.SUCCEEDED.value:
                    completed_outputs[nid] = res.get("result") or {}
                elif res["status"] == ExecutionStatus.WAITING_APPROVAL.value:
                    paused = True
                    node_states[nid]["approval_id"] = res.get("approval_id")
                else:
                    failed_msg = f"Node '{nid}' ended with status {res['status']}: {res.get('error')}"

            run.node_states_json = dict(node_states)
            run.outputs_json = dict(completed_outputs)
            if failed_msg:
                run.status = "FAILED"
                run.error_message = failed_msg
                run.finished_at = datetime.now(timezone.utc)
                db.flush()
                return self.serialize_run(run)
            if paused:
                run.status = "WAITING_APPROVAL"
                run.checkpoint_json = {"completed_waves": completed_waves, "paused_wave": wave_idx}
                db.flush()
                return self.serialize_run(run)

            completed_waves.append(wave_idx)
            run.checkpoint_json = {"completed_waves": list(completed_waves)}
            db.flush()

        run.status = "SUCCEEDED"
        run.finished_at = datetime.now(timezone.utc)
        db.flush()
        return self.serialize_run(run)

    def _run_node_isolated(
        self,
        actor: ActorContext,
        capability: str,
        version: str | None,
        inputs: dict[str, Any],
    ) -> dict[str, Any]:
        assert self._db_manager is not None
        with self._db_manager.session() as local_db:
            return self._executor.execute_capability(
                db=local_db,
                actor=actor,
                capability_id_or_name=capability,
                inputs=inputs,
                version=version,
            )

    def list_workflows(self, db: Session, tenant_id: str) -> list[dict[str, Any]]:
        rows = (
            db.query(WorkflowORM)
            .filter(WorkflowORM.tenant_id == tenant_id)
            .order_by(WorkflowORM.created_at.desc())
            .all()
        )
        return [self.serialize_workflow(r) for r in rows]

    def list_runs(self, db: Session, tenant_id: str, workflow_id: str) -> list[dict[str, Any]]:
        rows = (
            db.query(WorkflowRunORM)
            .filter(WorkflowRunORM.tenant_id == tenant_id, WorkflowRunORM.workflow_id == workflow_id)
            .order_by(WorkflowRunORM.started_at.desc())
            .all()
        )
        return [self.serialize_run(r) for r in rows]

    @staticmethod
    def serialize_workflow(wf: WorkflowORM) -> dict[str, Any]:
        return {
            "id": wf.id,
            "tenant_id": wf.tenant_id,
            "name": wf.name,
            "version": wf.version,
            "description": wf.description,
            "dag": wf.dag_json,
            "status": wf.status,
            "created_at": wf.created_at.isoformat() if wf.created_at else None,
        }

    @staticmethod
    def serialize_run(run: WorkflowRunORM) -> dict[str, Any]:
        return {
            "run_id": run.id,
            "workflow_id": run.workflow_id,
            "status": run.status,
            "inputs": run.inputs_json,
            "node_states": run.node_states_json,
            "outputs": run.outputs_json,
            "checkpoint": run.checkpoint_json,
            "error_message": run.error_message,
            "started_at": run.started_at.isoformat() if run.started_at else None,
            "finished_at": run.finished_at.isoformat() if run.finished_at else None,
        }
