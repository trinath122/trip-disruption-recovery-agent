"""SQLite-backed trip/traveler/audit state -- durable across process
restarts, upgraded from the original in-memory dict store.

Itineraries and audit trails are stored as JSON blobs keyed by id rather
than a fully normalized relational schema. The orchestrator already works
in terms of whole Pydantic objects (Itinerary, AuditEvent) and never queries
across trips by segment, so this gives durability with a minimal schema. A
normalized per-segment table would be the natural next step if cross-trip
segment queries (e.g. "every segment needing manual follow-up company-wide")
become a real requirement -- see README "What's next".

DB calls here are synchronous/blocking, called inline from async request
handlers. At this scale that's a defensible simplification (a single SQLite
write is sub-millisecond), but it does mean every request briefly blocks the
event loop -- a real production version would move these behind
`asyncio.to_thread` or an async driver (aiosqlite). This is exactly the kind
of thing `scripts/load_test.py` is meant to surface honestly rather than
paper over.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Optional

from app.config import settings
from app.models import AuditEvent, Itinerary, TravelerProfile
from app.timezones import localize

_FIXTURES_DIR = Path(__file__).parent / "fixtures"


def _localize_itinerary(itinerary: Itinerary) -> Itinerary:
    for seg in itinerary.segments:
        if seg.type == "flight":
            seg.depart_time = localize(seg.depart_time, seg.origin)
            seg.arrive_time = localize(seg.arrive_time, seg.destination)
        elif seg.type == "hotel":
            seg.check_in = localize(seg.check_in, seg.city)
            seg.check_out = localize(seg.check_out, seg.city)
        elif seg.type == "car":
            seg.pickup_time = localize(seg.pickup_time, seg.city)
            seg.dropoff_time = localize(seg.dropoff_time, seg.city)
    itinerary.meeting_time = localize(itinerary.meeting_time, itinerary.meeting_city)
    return itinerary


class StateStore:
    def __init__(self, db_path: str = "data/trips.db"):
        self.db_path = db_path
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.execute("CREATE TABLE IF NOT EXISTS travelers (id TEXT PRIMARY KEY, data TEXT NOT NULL)")
        self._conn.execute("CREATE TABLE IF NOT EXISTS itineraries (trip_id TEXT PRIMARY KEY, data TEXT NOT NULL)")
        self._conn.execute("CREATE TABLE IF NOT EXISTS audit_trails (trip_id TEXT PRIMARY KEY, data TEXT NOT NULL)")
        self._conn.commit()
        self.reset()

    def reset(self) -> None:
        """Reloads all trip/traveler state from the seed fixtures, discarding any
        bookings made since. Used at API startup and between eval scenario runs
        so each scenario starts from clean, known state."""
        travelers_raw = json.loads((_FIXTURES_DIR / "travelers.json").read_text(encoding="utf-8"))
        trips_raw = json.loads((_FIXTURES_DIR / "trips.json").read_text(encoding="utf-8"))

        self._conn.execute("DELETE FROM travelers")
        self._conn.execute("DELETE FROM itineraries")
        self._conn.execute("DELETE FROM audit_trails")

        for t in travelers_raw:
            traveler = TravelerProfile(**t)
            self._conn.execute("INSERT INTO travelers (id, data) VALUES (?, ?)", (traveler.id, traveler.model_dump_json()))
        for trip_id, data in trips_raw.items():
            itinerary = _localize_itinerary(Itinerary(**data))
            self._conn.execute(
                "INSERT INTO itineraries (trip_id, data) VALUES (?, ?)", (trip_id, itinerary.model_dump_json())
            )
        self._conn.commit()

    def get_itinerary(self, trip_id: str) -> Optional[Itinerary]:
        row = self._conn.execute("SELECT data FROM itineraries WHERE trip_id = ?", (trip_id,)).fetchone()
        return Itinerary.model_validate_json(row[0]) if row else None

    def save_itinerary(self, itinerary: Itinerary) -> None:
        self._conn.execute(
            "INSERT INTO itineraries (trip_id, data) VALUES (?, ?) "
            "ON CONFLICT(trip_id) DO UPDATE SET data = excluded.data",
            (itinerary.trip_id, itinerary.model_dump_json()),
        )
        self._conn.commit()

    def get_traveler(self, traveler_id: str) -> Optional[TravelerProfile]:
        row = self._conn.execute("SELECT data FROM travelers WHERE id = ?", (traveler_id,)).fetchone()
        return TravelerProfile.model_validate_json(row[0]) if row else None

    def save_audit(self, trip_id: str, events: list[AuditEvent]) -> None:
        payload = json.dumps([json.loads(e.model_dump_json()) for e in events])
        self._conn.execute(
            "INSERT INTO audit_trails (trip_id, data) VALUES (?, ?) "
            "ON CONFLICT(trip_id) DO UPDATE SET data = excluded.data",
            (trip_id, payload),
        )
        self._conn.commit()

    def get_audit(self, trip_id: str) -> list[AuditEvent]:
        row = self._conn.execute("SELECT data FROM audit_trails WHERE trip_id = ?", (trip_id,)).fetchone()
        if not row:
            return []
        return [AuditEvent(**d) for d in json.loads(row[0])]

    def list_trip_ids(self) -> list[str]:
        return [r[0] for r in self._conn.execute("SELECT trip_id FROM itineraries").fetchall()]


store = StateStore(db_path=settings.db_path)
