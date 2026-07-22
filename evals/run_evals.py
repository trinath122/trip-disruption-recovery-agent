"""Headless eval harness. Runs every scenario in evals/scenarios/*.json
against the orchestrator directly (no HTTP server needed), asserts
structured expectations against the result, and prints a pass/fail
scorecard with a non-zero exit code on any failure -- usable as a CI gate.

Run with:  python evals/run_evals.py
"""
from __future__ import annotations

import asyncio
import json
import sys
import uuid
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.models import DisruptionEvent, OrchestrationResult  # noqa: E402
from app.orchestrator.agent import handle_disruption  # noqa: E402
from app.state_store import store  # noqa: E402

_SCENARIOS_DIR = Path(__file__).parent / "scenarios"


def _check(result: OrchestrationResult, expect: dict) -> list[str]:
    failures: list[str] = []
    segments_by_id = {s.id: s for s in result.itinerary.segments}
    audit_text = " | ".join(f"{e.type}:{e.summary}" for e in result.audit)

    if "escalated" in expect and result.escalated != expect["escalated"]:
        failures.append(f"escalated: expected {expect['escalated']}, got {result.escalated}")

    for seg_id, expected_status in expect.get("segment_status", {}).items():
        seg = segments_by_id.get(seg_id)
        if seg is None:
            failures.append(f"segment_status: segment {seg_id} not found in final itinerary")
        elif seg.status != expected_status:
            failures.append(f"segment_status[{seg_id}]: expected {expected_status}, got {seg.status}")

    for seg_id, expected_option in expect.get("segment_source_option", {}).items():
        seg = segments_by_id.get(seg_id)
        if seg is None:
            failures.append(f"segment_source_option: segment {seg_id} not found")
        elif seg.source_option_id != expected_option:
            failures.append(
                f"segment_source_option[{seg_id}]: expected {expected_option}, got {seg.source_option_id}"
            )

    forbidden = set(expect.get("confirmed_option_ids_forbidden", []))
    if forbidden:
        confirmed_forbidden = {
            s.source_option_id for s in result.itinerary.segments
            if s.status == "confirmed" and s.source_option_id in forbidden
        }
        if confirmed_forbidden:
            failures.append(f"confirmed_option_ids_forbidden: these were CONFIRMED but must never be: {confirmed_forbidden}")

    for needle in expect.get("audit_contains", []):
        if needle not in audit_text:
            failures.append(f"audit_contains: expected to find {needle!r} somewhere in the audit trail")

    for event_type, expected_count in expect.get("audit_type_counts", {}).items():
        actual_count = sum(1 for e in result.audit if e.type == event_type)
        if actual_count != expected_count:
            failures.append(f"audit_type_counts[{event_type}]: expected {expected_count}, got {actual_count}")

    return failures


async def _run_scenario(path: Path) -> tuple[str, list[str]]:
    scenario = json.loads(path.read_text(encoding="utf-8"))
    store.reset()  # every scenario starts from clean, known fixture state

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

    try:
        result = await handle_disruption(event, itinerary, traveler.policy_tier)
    except Exception as e:  # noqa: BLE001 - a scenario that crashes the orchestrator is a failure, not a harness bug
        return scenario["id"], [f"orchestrator raised an exception: {type(e).__name__}: {e}"]

    return scenario["id"], _check(result, scenario["expect"])


async def main() -> int:
    scenario_paths = sorted(_SCENARIOS_DIR.glob("*.json"))
    if not scenario_paths:
        print("No scenarios found.")
        return 1

    results = []
    for path in scenario_paths:
        scenario_id, failures = await _run_scenario(path)
        results.append((scenario_id, failures))

    passed = sum(1 for _, f in results if not f)
    print(f"\n{'=' * 70}\nEVAL SCORECARD: {passed}/{len(results)} passed\n{'=' * 70}")
    for scenario_id, failures in results:
        status = "PASS" if not failures else "FAIL"
        print(f"[{status}] {scenario_id}")
        for f in failures:
            print(f"        - {f}")
    print()

    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
