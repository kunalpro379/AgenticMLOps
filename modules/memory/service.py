"""Operational Memory & Agent Knowledge Memory plus Telemetry and Billing modules."""

from __future__ import annotations

from typing import Any

from sqlalchemy.orm import Session

from infrastructure.database.models import BillingRecordORM, ExecutionORM, MemoryEntryORM


class MemoryService:
    """Maintains operational capability metrics (reliability/latency) and reusable agent knowledge."""

    def record_execution_outcome(
        self,
        db: Session,
        tenant_id: str,
        capability_id: str,
        capability_name: str,
        succeeded: bool,
        duration_ms: float,
    ) -> MemoryEntryORM:
        entry = (
            db.query(MemoryEntryORM)
            .filter(
                MemoryEntryORM.tenant_id == tenant_id,
                MemoryEntryORM.memory_type == "operational",
                MemoryEntryORM.key == f"capability:{capability_id}",
            )
            .first()
        )
        if entry is None:
            entry = MemoryEntryORM(
                tenant_id=tenant_id,
                memory_type="operational",
                key=f"capability:{capability_id}",
                summary=f"Operational reliability profile for {capability_name}",
                payload_json={"capability_id": capability_id, "capability_name": capability_name},
                reliability_score=0.85,
                avg_latency_ms=duration_ms,
                usage_count=0,
                success_count=0,
                failure_count=0,
            )
            db.add(entry)

        entry.usage_count += 1
        if succeeded:
            entry.success_count += 1
        else:
            entry.failure_count += 1

        # Bayesian smoothed reliability score so new capabilities start near 0.85
        prior_alpha, prior_beta = 4.25, 0.75
        entry.reliability_score = round(
            (entry.success_count + prior_alpha) / (entry.usage_count + prior_alpha + prior_beta), 4
        )
        if entry.usage_count == 1:
            entry.avg_latency_ms = round(duration_ms, 2)
        else:
            entry.avg_latency_ms = round(
                (entry.avg_latency_ms * (entry.usage_count - 1) + duration_ms) / entry.usage_count,
                2,
            )
        db.flush()
        return entry

    def get_capability_reliability_map(self, db: Session, tenant_id: str) -> dict[str, tuple[float, float]]:
        rows = (
            db.query(MemoryEntryORM)
            .filter(
                MemoryEntryORM.tenant_id == tenant_id,
                MemoryEntryORM.memory_type == "operational",
            )
            .all()
        )
        result: dict[str, tuple[float, float]] = {}
        for r in rows:
            if r.key.startswith("capability:"):
                cap_id = r.key.split("capability:", 1)[1]
                result[cap_id] = (r.reliability_score, r.avg_latency_ms)
        return result

    def save_knowledge(
        self,
        db: Session,
        tenant_id: str,
        key: str,
        summary: str,
        payload: dict[str, Any],
    ) -> MemoryEntryORM:
        entry = (
            db.query(MemoryEntryORM)
            .filter(
                MemoryEntryORM.tenant_id == tenant_id,
                MemoryEntryORM.memory_type == "knowledge",
                MemoryEntryORM.key == key,
            )
            .first()
        )
        if entry is None:
            entry = MemoryEntryORM(
                tenant_id=tenant_id,
                memory_type="knowledge",
                key=key,
                summary=summary,
                payload_json=payload,
                usage_count=1,
            )
            db.add(entry)
        else:
            entry.summary = summary
            entry.payload_json = payload
            entry.usage_count += 1
        db.flush()
        return entry

    def list_knowledge(self, db: Session, tenant_id: str, limit: int = 50) -> list[dict[str, Any]]:
        rows = (
            db.query(MemoryEntryORM)
            .filter(
                MemoryEntryORM.tenant_id == tenant_id,
                MemoryEntryORM.memory_type == "knowledge",
            )
            .order_by(MemoryEntryORM.updated_at.desc())
            .limit(limit)
            .all()
        )
        return [
            {
                "id": r.id,
                "key": r.key,
                "summary": r.summary,
                "payload": r.payload_json,
                "usage_count": r.usage_count,
                "updated_at": r.updated_at.isoformat() if r.updated_at else None,
            }
            for r in rows
        ]


class BillingService:
    """Meters execution compute units and estimated tenant costs."""

    def record_usage(
        self,
        db: Session,
        tenant_id: str,
        execution_id: str,
        capability_id: str,
        duration_ms: float,
        runtime_type: str = "python",
    ) -> BillingRecordORM:
        multiplier = 2.5 if runtime_type in ("container", "distributed") else 1.0
        compute_units = round(max(0.1, (duration_ms / 1000.0) * multiplier), 4)
        estimated_cost = round(compute_units * 0.0005, 6)
        rec = BillingRecordORM(
            tenant_id=tenant_id,
            execution_id=execution_id,
            capability_id=capability_id,
            compute_units=compute_units,
            duration_ms=duration_ms,
            estimated_cost_usd=estimated_cost,
        )
        db.add(rec)
        db.flush()
        return rec

    def summary(self, db: Session, tenant_id: str) -> dict[str, Any]:
        rows = db.query(BillingRecordORM).filter(BillingRecordORM.tenant_id == tenant_id).all()
        return {
            "total_executions_metered": len(rows),
            "total_compute_units": round(sum(r.compute_units for r in rows), 4),
            "total_estimated_cost_usd": round(sum(r.estimated_cost_usd for r in rows), 6),
        }


class ObservabilityService:
    """Computes live platform telemetry, p50/p95 latencies, and success rates."""

    def metrics_snapshot(self, db: Session, tenant_id: str) -> dict[str, Any]:
        execs = db.query(ExecutionORM).filter(ExecutionORM.tenant_id == tenant_id).all()
        total = len(execs)
        succeeded = sum(1 for e in execs if e.status == "SUCCEEDED")
        failed = sum(1 for e in execs if e.status in ("FAILED", "TIMED_OUT"))
        pending = sum(1 for e in execs if e.status in ("PENDING", "QUEUED", "RUNNING", "WAITING_APPROVAL"))
        durations = sorted(
            [
                float((e.metrics_json or {}).get("duration_ms", 0.0))
                for e in execs
                if (e.metrics_json or {}).get("duration_ms") is not None
            ]
        )

        def _pct(vals: list[float], p: float) -> float:
            if not vals:
                return 0.0
            idx = min(len(vals) - 1, max(0, int(round((p / 100.0) * (len(vals) - 1)))))
            return round(vals[idx], 2)

        billing = BillingService().summary(db, tenant_id)
        return {
            "executions": {
                "total": total,
                "succeeded": succeeded,
                "failed": failed,
                "active_or_pending": pending,
                "success_rate": round(succeeded / total, 4) if total else 1.0,
            },
            "latency_ms": {
                "p50": _pct(durations, 50),
                "p95": _pct(durations, 95),
                "avg": round(sum(durations) / len(durations), 2) if durations else 0.0,
            },
            "billing": billing,
        }
