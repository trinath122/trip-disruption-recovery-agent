from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Any, Iterator, Optional

from app.models import AuditEvent, TokenEstimate


class AuditLogger:
    """Every phase of the orchestration loop logs through here. The result is
    the audit trail returned to the caller and exposed via
    GET /trips/{id}/audit -- retrieval hits, tool calls, validation
    pass/fail, retries and the final decision are all structured events, not
    free-text log lines, so the eval harness can assert on them directly."""

    def __init__(self, trip_id: str):
        self.trip_id = trip_id
        self._seq = 0
        self.events: list[AuditEvent] = []

    def log(
        self,
        phase: str,
        type_: str,
        summary: str,
        data: Optional[dict[str, Any]] = None,
        latency_ms: Optional[float] = None,
        tokens: Optional[TokenEstimate] = None,
    ) -> AuditEvent:
        self._seq += 1
        event = AuditEvent(
            seq=self._seq,
            trip_id=self.trip_id,
            phase=phase,
            type=type_,
            summary=summary,
            data=data or {},
            latency_ms=latency_ms,
            tokens=tokens,
        )
        self.events.append(event)
        return event

    @contextmanager
    def timed(self, phase: str, type_: str, summary: str, data: Optional[dict[str, Any]] = None) -> Iterator[None]:
        start = time.perf_counter()
        yield
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        self.log(phase, type_, summary, data=data, latency_ms=elapsed_ms)
