"""Timezone localization for airport-code-keyed datetimes.

Every datetime in the fixtures and mock market inventory is authored as
local wall-clock time at the relevant airport (standard aviation
convention: a flight's depart_time is local to its origin, arrive_time is
local to its destination). Left naive, arithmetic across a multi-timezone
itinerary (e.g. SFO -> DEN, a 1-hour offset) silently produces wrong
duration/deadline comparisons. This module attaches the correct IANA
timezone at the two ingestion boundaries -- fixture loading and mocked
market-inventory loading -- so every comparison downstream (meets_deadline,
the time-saving-exception math, analyze_impact's date-shift check) is
correct by construction rather than by coincidence of how the fixtures
happened to be authored.

Uses the stdlib `zoneinfo` (Python 3.9+) -- no new dependency.
"""
from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

AIRPORT_TZ: dict[str, str] = {
    "JFK": "America/New_York",
    "BOS": "America/New_York",
    "MIA": "America/New_York",
    "AUS": "America/Chicago",
    "ORD": "America/Chicago",
    "DEN": "America/Denver",
    "PHX": "America/Phoenix",  # no DST
    "SFO": "America/Los_Angeles",
    "SEA": "America/Los_Angeles",
}


def localize(dt: datetime | None, airport: str | None) -> datetime | None:
    """Attaches the airport's local timezone to a naive datetime. Idempotent:
    an already-aware datetime is returned unchanged, so this is safe to call
    on data that might have already been localized."""
    if dt is None or airport is None:
        return dt
    if dt.tzinfo is not None:
        return dt
    if airport not in AIRPORT_TZ:
        raise KeyError(f"No timezone mapping for airport/city code {airport!r} -- add it to AIRPORT_TZ.")
    return dt.replace(tzinfo=ZoneInfo(AIRPORT_TZ[airport]))
