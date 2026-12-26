"""Typed domain event bus for Control Plane & Data Plane observability and triggers."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Callable
from uuid import uuid4

from pydantic import BaseModel, Field


class DomainEvent(BaseModel):
    event_id: str = Field(default_factory=lambda: str(uuid4()))
    event_type: str
    tenant_id: str
    resource_id: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


EventHandler = Callable[[DomainEvent], None]


class EventBus:
    """In-process publish/subscribe event bus (NATS JetStream adapter ready)."""

    def __init__(self) -> None:
        self._subscribers: dict[str, list[EventHandler]] = defaultdict(list)
        self._history: list[DomainEvent] = []

    def subscribe(self, event_type: str, handler: EventHandler) -> None:
        self._subscribers[event_type].append(handler)

    def publish(self, event: DomainEvent) -> None:
        self._history.append(event)
        if len(self._history) > 5000:
            self._history = self._history[-2500:]
        for handler in list(self._subscribers.get(event.event_type, [])) + list(
            self._subscribers.get("*", [])
        ):
            try:
                handler(event)
            except Exception:
                # Never allow a failing telemetry listener to break core execution
                pass

    def recent_events(self, tenant_id: str | None = None, limit: int = 100) -> list[DomainEvent]:
        events = self._history
        if tenant_id is not None:
            events = [e for e in events if e.tenant_id == tenant_id]
        return events[-limit:]


_global_event_bus = EventBus()


def get_event_bus() -> EventBus:
    return _global_event_bus
