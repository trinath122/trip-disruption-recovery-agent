"""Shared plumbing for the mocked airline/hotel/car tools: simulated latency,
scriptable failure injection, and idempotency-key handling so retries never
double-book.

Failure injection is scoped to (operation, option_id), not the whole
operation -- "the specific flight offer's booking call is flaky" is a more
realistic failure mode than "the whole airline is down", and it's what lets
a fallback-to-next-candidate eval actually succeed on the second candidate
instead of failing forever.
"""
from __future__ import annotations

import asyncio
import json
import random
import time
from pathlib import Path
from typing import Any, Optional

_INVENTORY_PATH = Path(__file__).parent.parent / "fixtures" / "mock_inventory.json"


class TransientToolError(Exception):
    """Retryable: the same request might succeed if tried again shortly."""


class PermanentToolError(Exception):
    """Not retryable: this specific option will never succeed; the caller
    should fall back to a different candidate instead of retrying."""


def load_inventory(trip_id: str) -> dict[str, list[dict]]:
    all_inventory = json.loads(_INVENTORY_PATH.read_text(encoding="utf-8"))
    return all_inventory.get(trip_id, {"flights": [], "hotels": [], "cars": []})


class FailureInjector:
    """Deterministic, scenario-scripted failure injection (not random) so
    evals are reproducible.

    Config keys may be scoped to a single candidate ("book_flight:FL-005-A")
    or apply to every candidate of that operation ("book_hotel"). Scoping
    matters: an op-wide 'permanent' would also kill a fallback candidate's
    booking attempt, making fallback-to-next-candidate impossible to test.
    Values are 'transient:N' | 'permanent'.
    """

    def __init__(self, config: Optional[dict[str, str]] = None):
        self._config = config or {}
        self._call_counts: dict[tuple[str, str], int] = {}

    def maybe_fail(self, op_name: str, option_id: str) -> None:
        spec = self._config.get(f"{op_name}:{option_id}") or self._config.get(op_name)
        if not spec:
            return
        key = (op_name, option_id)
        count = self._call_counts.get(key, 0)
        if spec == "permanent":
            self._call_counts[key] = count + 1
            raise PermanentToolError(f"{op_name} is permanently failing for {option_id} (injected)")
        if spec.startswith("transient:"):
            n = int(spec.split(":", 1)[1])
            if count < n:
                self._call_counts[key] = count + 1
                raise TransientToolError(f"{op_name} transient failure {count + 1}/{n} for {option_id} (injected)")


class IdempotencyCache:
    """Models a provider-side idempotency-key contract: replaying the same
    key returns the original result instead of creating a second booking."""

    def __init__(self):
        self._cache: dict[str, Any] = {}

    def get(self, key: str) -> Optional[Any]:
        return self._cache.get(key)

    def put(self, key: str, result: Any) -> None:
        self._cache[key] = result


class ToolContext:
    """Constructed once per orchestration run and shared by every tool
    instance so failure injection and idempotency are consistent across the
    whole disruption-recovery flow."""

    def __init__(self, trip_id: str, inject_failures: Optional[dict[str, str]] = None, seed: int = 42):
        self.trip_id = trip_id
        self.inventory = load_inventory(trip_id)
        self.failures = FailureInjector(inject_failures)
        self.idempotency = IdempotencyCache()
        self._rng = random.Random(seed)

    async def simulate_latency(self, low_ms: int = 15, high_ms: int = 60) -> float:
        delay_ms = self._rng.uniform(low_ms, high_ms)
        start = time.perf_counter()
        await asyncio.sleep(delay_ms / 1000.0)
        return (time.perf_counter() - start) * 1000.0
