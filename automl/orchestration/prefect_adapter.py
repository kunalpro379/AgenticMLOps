"""Prefect 3 Pipeline Orchestration Adapter for Resilient Training & Scheduled Retraining Flows."""

from __future__ import annotations

from typing import Any, Callable

try:
    from prefect import flow as prefect_flow
    from prefect import task as prefect_task

    PREFECT_AVAILABLE = True
except Exception:
    PREFECT_AVAILABLE = False


def run_stage_with_prefect_semantics(
    stage_name: str,
    fn: Callable[..., Any],
    *args: Any,
    retries: int = 1,
    use_prefect_engine: bool = False,
    **kwargs: Any,
) -> Any:
    """
    Execute an ML pipeline stage through Prefect 3 @task/@flow decorators when enabled,
    or via lightweight deterministic retry wrapper for fast in-process local execution.
    """
    if use_prefect_engine and PREFECT_AVAILABLE:

        @prefect_task(name=stage_name, retries=retries, log_prints=False)
        def _prefect_stage() -> Any:
            return fn(*args, **kwargs)

        @prefect_flow(name=f"capability_os_{stage_name}", log_prints=False)
        def _prefect_runner() -> Any:
            return _prefect_stage()

        return _prefect_runner()

    last_exc: Exception | None = None
    for _ in range(max(1, retries + 1)):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            last_exc = exc
    assert last_exc is not None
    raise last_exc
