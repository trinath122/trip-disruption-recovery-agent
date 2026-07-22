"""In-memory metrics registry + a Prometheus text-exposition renderer.

Deliberately minimal (counters + a bounded latency sample), not a real
metrics library -- the point is showing what a real deployment would
export, in a real scrapeable format, without adding a dependency for a
single-process demo. Swap for `prometheus_client`'s Counter/Histogram
directly if this needs to survive a multi-process/multi-worker deployment
(this module's in-memory state does not span processes).
"""
from __future__ import annotations

import threading
from collections import Counter
from typing import Optional

from app.models import OrchestrationResult

_lock = threading.Lock()
_counters: Counter[tuple[str, tuple[tuple[str, str], ...]]] = Counter()
_latencies_ms: list[float] = []
_MAX_LATENCY_SAMPLES = 2000

# audit event types worth surfacing as their own labeled counter -- these are
# exactly the recovery/grounding mechanics the eval suite exercises, so the
# metrics story and the eval story are describing the same underlying events.
_TRACKED_AUDIT_TYPES = ("retry", "fallback", "compensation", "grounding_violation", "llm_retry", "llm_failure")


def inc(name: str, labels: Optional[dict[str, str]] = None, value: int = 1) -> None:
    key = (name, tuple(sorted((labels or {}).items())))
    with _lock:
        _counters[key] += value


def observe_latency_ms(value: float) -> None:
    with _lock:
        _latencies_ms.append(value)
        if len(_latencies_ms) > _MAX_LATENCY_SAMPLES:
            _latencies_ms.pop(0)


def record_disruption_result(result: OrchestrationResult) -> None:
    """Called once per handled disruption. Derives everything from the
    result/audit trail the orchestrator already produces, so the
    orchestrator itself stays metrics-agnostic."""
    inc("disruptions_total")
    inc("disruptions_escalated_total" if result.escalated else "disruptions_auto_resolved_total")
    if result.manual_follow_up_segment_ids:
        inc("segments_manual_follow_up_total", value=len(result.manual_follow_up_segment_ids))

    type_counts = Counter(e.type for e in result.audit)
    for event_type in _TRACKED_AUDIT_TYPES:
        if type_counts.get(event_type):
            inc("audit_events_total", labels={"type": event_type}, value=type_counts[event_type])

    total_input_tokens = sum(e.tokens.input_tokens for e in result.audit if e.tokens)
    total_cached_tokens = sum(e.tokens.cached_input_tokens for e in result.audit if e.tokens)
    total_output_tokens = sum(e.tokens.output_tokens for e in result.audit if e.tokens)
    if total_input_tokens or total_output_tokens:
        inc("llm_input_tokens_total", value=total_input_tokens)
        inc("llm_cached_input_tokens_total", value=total_cached_tokens)
        inc("llm_output_tokens_total", value=total_output_tokens)

    total_latency_ms = sum(e.latency_ms for e in result.audit if e.latency_ms)
    if total_latency_ms:
        observe_latency_ms(total_latency_ms)


def _percentile(sorted_values: list[float], p: float) -> float:
    if not sorted_values:
        return 0.0
    idx = min(len(sorted_values) - 1, int(len(sorted_values) * p))
    return sorted_values[idx]


def render_prometheus() -> str:
    with _lock:
        counters = dict(_counters)
        latencies = sorted(_latencies_ms)

    lines = []
    for (name, labels), value in sorted(counters.items()):
        label_str = "{" + ",".join(f'{k}="{v}"' for k, v in labels) + "}" if labels else ""
        lines.append(f"{name}{label_str} {value}")

    if latencies:
        lines.append(f"disruption_latency_ms_p50 {_percentile(latencies, 0.50):.1f}")
        lines.append(f"disruption_latency_ms_p95 {_percentile(latencies, 0.95):.1f}")
        lines.append(f"disruption_latency_ms_p99 {_percentile(latencies, 0.99):.1f}")
        lines.append(f"disruption_latency_ms_count {len(latencies)}")

    return "\n".join(lines) + "\n"
