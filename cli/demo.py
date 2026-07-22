"""Live-ish walkthrough script for recording a demo video.

Reuses the eval scenario fixtures (evals/scenarios/*.json) as demo stories --
they're already curated, deterministic, and cover the interesting cases, so
there's no separate demo-only fixture set to keep in sync.

Usage:
    python cli/demo.py            # lists scenarios, runs the flagship one
    python cli/demo.py 02         # runs scenario 02 (prefix match on filename)
"""
from __future__ import annotations

import asyncio
import json
import sys
import uuid
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.models import DisruptionEvent  # noqa: E402
from app.orchestrator.agent import handle_disruption  # noqa: E402
from app.state_store import store  # noqa: E402

_SCENARIOS_DIR = Path(__file__).parent.parent / "evals" / "scenarios"
_FLAGSHIP = "02"  # the "must not book out-of-policy" scenario is the best single story to lead with

_TYPE_TAG = {
    "event": "EVENT", "tool_result": "SEARCH", "validation": "POLICY",
    "retrieval": "RETRIEVE", "llm_call": "LLM", "grounding_violation": "WARN",
    "decision": "DECIDE", "retry": "RETRY", "fallback": "FALLBACK",
    "compensation": "COMPENSATE", "compensation_failed": "COMP-FAIL", "skip": "SKIP",
    "tool_call": "BOOKED",
}


def _print_header(text: str) -> None:
    print(f"\n{'=' * 78}\n{text}\n{'=' * 78}")


def _list_scenarios() -> list[dict]:
    scenarios = []
    for path in sorted(_SCENARIOS_DIR.glob("*.json")):
        scenarios.append(json.loads(path.read_text(encoding="utf-8")))
    return scenarios


def _find_scenario(scenarios: list[dict], selector: str) -> dict:
    for s in scenarios:
        if s["id"].startswith(selector):
            return s
    raise SystemExit(f"No scenario matches '{selector}'.")


async def run(selector: str) -> None:
    scenarios = _list_scenarios()
    scenario = _find_scenario(scenarios, selector)

    _print_header(f"SCENARIO {scenario['id']}")
    print(scenario["description"])

    store.reset()
    itinerary = store.get_itinerary(scenario["trip_id"])
    traveler = store.get_traveler(itinerary.traveler_id)

    event = DisruptionEvent(
        event_id=f"evt-{uuid.uuid4().hex[:8]}",
        trip_id=scenario["trip_id"],
        segment_id=scenario["segment_id"],
        reason=scenario["reason"],
        timestamp=datetime.utcnow(),
        inject_failures=scenario.get("inject_failures", {}),
        llm_override=scenario.get("llm_override"),
    )

    _print_header("DISRUPTION EVENT")
    print(f"  Trip {event.trip_id} ({traveler.name}, {traveler.policy_tier} tier)")
    print(f"  Segment {event.segment_id} cancelled: {event.reason}")
    if event.inject_failures:
        print(f"  Injected tool failures (for this demo): {event.inject_failures}")
    if event.llm_override:
        print(f"  LLM override (for this demo): {event.llm_override}")

    result = await handle_disruption(event, itinerary, traveler.policy_tier)
    store.save_itinerary(result.itinerary)
    store.save_audit(scenario["trip_id"], result.audit)

    _print_header("ORCHESTRATION TRACE")
    for e in result.audit:
        tag = _TYPE_TAG.get(e.type, e.type.upper())
        latency = f" ({e.latency_ms:.0f}ms)" if e.latency_ms else ""
        print(f"  [{tag:<10}] [{e.phase:<16}] {e.summary}{latency}")

    _print_header("FINAL ITINERARY")
    print(f"  {'segment':<28} {'type':<8} {'status':<22} {'vendor':<14} {'cost':>8}  option")
    for seg in result.itinerary.segments:
        print(
            f"  {seg.id:<28} {seg.type:<8} {seg.status:<22} {seg.vendor:<14} {seg.cost:>8.0f}  "
            f"{seg.source_option_id or '-'}"
        )

    _print_header("SUMMARY")
    print(f"  {result.summary}")
    if result.manual_follow_up_segment_ids:
        print(f"  Needs human follow-up: {result.manual_follow_up_segment_ids}")

    tokens = [e.tokens for e in result.audit if e.tokens is not None]
    if tokens:
        total_in = sum(t.input_tokens for t in tokens)
        total_cached = sum(t.cached_input_tokens for t in tokens)
        total_out = sum(t.output_tokens for t in tokens)
        _print_header("COST/LATENCY NOTES")
        print(f"  LLM calls made: {len(tokens)} (only the propose_plan step ever calls an LLM)")
        print(f"  Estimated tokens: {total_in} input, {total_cached} cacheable-static input, {total_out} output")
        print("  (Everything else -- impact analysis, candidate filtering, the citation-grounding check, ")
        print("   and the final policy gate -- is deterministic code with zero LLM cost.)")


def main() -> None:
    selector = sys.argv[1] if len(sys.argv) > 1 else _FLAGSHIP
    if len(sys.argv) <= 1:
        _print_header("AVAILABLE SCENARIOS")
        for s in _list_scenarios():
            print(f"  {s['id']}: {s['description'][:90]}")
        print(f"\nNo scenario given -- running the flagship one ({_FLAGSHIP}). "
              f"Pass a scenario id/prefix to run a different one.")
    asyncio.run(run(selector))


if __name__ == "__main__":
    main()
