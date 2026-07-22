"""In-memory trip state. A real deployment would back this with Postgres;
for this slice the interface (get/save/reset) is what matters -- swapping
the backing store doesn't touch orchestrator code."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from app.models import AuditEvent, Itinerary, TravelerProfile

_FIXTURES_DIR = Path(__file__).parent / "fixtures"


class StateStore:
    def __init__(self):
        self._itineraries: dict[str, Itinerary] = {}
        self._travelers: dict[str, TravelerProfile] = {}
        self._last_audit: dict[str, list[AuditEvent]] = {}
        self.reset()

    def reset(self) -> None:
        """Reloads all trip/traveler state from the seed fixtures, discarding any
        in-memory bookings from prior requests. Used at API startup and between
        eval scenario runs so each scenario starts from clean, known state."""
        travelers_raw = json.loads((_FIXTURES_DIR / "travelers.json").read_text(encoding="utf-8"))
        trips_raw = json.loads((_FIXTURES_DIR / "trips.json").read_text(encoding="utf-8"))
        self._travelers = {t["id"]: TravelerProfile(**t) for t in travelers_raw}
        self._itineraries = {tid: Itinerary(**data) for tid, data in trips_raw.items()}
        self._last_audit = {}

    def get_itinerary(self, trip_id: str) -> Optional[Itinerary]:
        return self._itineraries.get(trip_id)

    def save_itinerary(self, itinerary: Itinerary) -> None:
        self._itineraries[itinerary.trip_id] = itinerary

    def get_traveler(self, traveler_id: str) -> Optional[TravelerProfile]:
        return self._travelers.get(traveler_id)

    def save_audit(self, trip_id: str, events: list[AuditEvent]) -> None:
        self._last_audit[trip_id] = events

    def get_audit(self, trip_id: str) -> list[AuditEvent]:
        return self._last_audit.get(trip_id, [])


store = StateStore()
