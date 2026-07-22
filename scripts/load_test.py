"""Local load test against a running instance of the API.

This exists to back the "cost/latency at production scale" claim with real
measured numbers instead of estimates -- and, honestly, to surface where
this particular implementation's scale ceiling actually is. Two known,
un-fixed bottlenecks this script is likely to expose (see README "What's
next"):

  1. SQLite is single-writer. Concurrent requests serialize on the DB write
     at the end of each disruption (save_itinerary + save_audit).
  2. state_store.py's DB calls are synchronous, executed inline in async
     request handlers -- each one briefly blocks the event loop rather than
     yielding to other in-flight requests.

Neither is fixed here; this script's job is to make the effect of both
visible in real numbers, not to hide them.

Usage (with the API already running, e.g. `uvicorn app.main:app`):
    python scripts/load_test.py --concurrency 10 --requests 100
"""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from pathlib import Path

import httpx

_TRIPS_PATH = Path(__file__).parent.parent / "app" / "fixtures" / "trips.json"


def _percentile(sorted_values: list[float], p: float) -> float:
    if not sorted_values:
        return 0.0
    idx = min(len(sorted_values) - 1, int(len(sorted_values) * p))
    return sorted_values[idx]


async def _fire_one(client: httpx.AsyncClient, base_url: str, trip_id: str) -> tuple[bool, float]:
    start = time.perf_counter()
    try:
        resp = await client.post(
            f"{base_url}/events/flight-cancelled",
            json={"trip_id": trip_id, "segment_id": "seg-f1", "reason": "load-test disruption"},
            timeout=30.0,
        )
        ok = resp.status_code == 200
    except Exception:
        ok = False
    return ok, (time.perf_counter() - start) * 1000.0


async def run(base_url: str, concurrency: int, total_requests: int) -> None:
    trip_ids = list(json.loads(_TRIPS_PATH.read_text(encoding="utf-8")).keys())

    async with httpx.AsyncClient() as client:
        reset = await client.post(f"{base_url}/admin/reset", timeout=10.0)
        reset.raise_for_status()

        semaphore = asyncio.Semaphore(concurrency)

        async def bound_fire(i: int) -> tuple[bool, float]:
            async with semaphore:
                return await _fire_one(client, base_url, trip_ids[i % len(trip_ids)])

        wall_start = time.perf_counter()
        results = await asyncio.gather(*(bound_fire(i) for i in range(total_requests)))
        wall_elapsed_s = time.perf_counter() - wall_start

        metrics_resp = await client.get(f"{base_url}/metrics", timeout=10.0)

    latencies = sorted(ms for ok, ms in results if ok)
    failures = sum(1 for ok, _ in results if not ok)

    print(f"\n{'=' * 70}\nLOAD TEST RESULT: {total_requests} requests, concurrency={concurrency}\n{'=' * 70}")
    print(f"  Wall time:        {wall_elapsed_s:.2f}s")
    print(f"  Throughput:       {total_requests / wall_elapsed_s:.1f} req/s")
    print(f"  Success rate:     {len(latencies)}/{total_requests} ({failures} failed)")
    if latencies:
        print(f"  Latency p50:      {_percentile(latencies, 0.50):.1f}ms")
        print(f"  Latency p95:      {_percentile(latencies, 0.95):.1f}ms")
        print(f"  Latency p99:      {_percentile(latencies, 0.99):.1f}ms")
        print(f"  Latency mean:     {statistics.mean(latencies):.1f}ms")
        print(f"  Latency max:      {max(latencies):.1f}ms")
    print(f"\n{'=' * 70}\nSERVER-SIDE /metrics AFTER THE RUN\n{'=' * 70}")
    print(metrics_resp.text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument("--requests", type=int, default=100)
    args = parser.parse_args()

    try:
        asyncio.run(run(args.base_url, args.concurrency, args.requests))
    except httpx.ConnectError:
        print(f"Could not connect to {args.base_url} -- start the server first: uvicorn app.main:app")
        sys.exit(1)


if __name__ == "__main__":
    main()
