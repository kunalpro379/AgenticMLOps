"""Independent Data Plane Worker Process for queued execution processing and stale lease reconciliation."""

from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta, timezone

from core.domain.models import ActorContext, ActorRole, ExecutionStatus
from infrastructure.database.models import ExecutionORM
from infrastructure.database.session import get_db_manager
from infrastructure.telemetry.logging import configure_logging
from modules.capabilities.service import CapabilityRegistryService
from modules.execution.service import ExecutionManager

logger = configure_logging(logging.INFO)


def run_worker_cycle(reconcile_after_seconds: int = 300) -> int:
    """Process any QUEUED executions and reconcile stale RUNNING executions."""
    db_mgr = get_db_manager()
    exec_mgr = ExecutionManager()
    registry = CapabilityRegistryService()
    processed = 0

    with db_mgr.session() as db:
        queued = (
            db.query(ExecutionORM)
            .filter(ExecutionORM.status == ExecutionStatus.QUEUED.value)
            .order_by(ExecutionORM.created_at.asc())
            .limit(10)
            .all()
        )
        for row in queued:
            actor = ActorContext(
                tenant_id=row.tenant_id,
                project_id=row.project_id,
                agent_id=row.agent_id,
                actor_id=row.actor_id,
                actor_role=ActorRole.ENGINEER,
                correlation_id=row.correlation_id,
            )
            cap, _ver, manifest = registry.get_manifest_and_ids(db, row.tenant_id, row.capability_id)
            exec_mgr._dispatch_and_run(db, actor, row, cap.name, manifest)
            processed += 1

        # Reconcile stale running jobs
        cutoff = datetime.now(timezone.utc) - timedelta(seconds=reconcile_after_seconds)
        stale = (
            db.query(ExecutionORM)
            .filter(
                ExecutionORM.status == ExecutionStatus.RUNNING.value,
                ExecutionORM.started_at < cutoff,
            )
            .all()
        )
        for row in stale:
            row.status = ExecutionStatus.TIMED_OUT.value
            row.error_json = {"code": "WORKER_LEASE_EXPIRED", "message": "Reconciled after stale worker heartbeat"}
            row.finished_at = datetime.now(timezone.utc)
            processed += 1

    return processed


def main() -> None:
    logger.info("Capability OS Execution Data Plane Worker started")
    while True:
        try:
            count = run_worker_cycle()
            if count > 0:
                logger.info(f"Worker cycle processed {count} executions")
        except Exception as exc:
            logger.error(f"Worker cycle error: {exc}")
        time.sleep(2.0)


if __name__ == "__main__":
    main()
