from fastapi.testclient import TestClient

from app.main import app
from app.state_store import store


def _client():
    store.reset()
    return TestClient(app)


def test_flight_cancelled_confirms_golden_scenario():
    client = _client()
    resp = client.post(
        "/events/flight-cancelled",
        json={"trip_id": "trip-001", "segment_id": "seg-f1", "reason": "mechanical issue"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["escalated"] is False
    flight = next(s for s in body["itinerary"]["segments"] if s["id"] == "seg-f1")
    assert flight["status"] == "confirmed"


def test_unknown_trip_returns_404():
    client = _client()
    resp = client.post(
        "/events/flight-cancelled",
        json={"trip_id": "does-not-exist", "segment_id": "seg-f1", "reason": "mechanical issue"},
    )
    assert resp.status_code == 404


def test_audit_trail_is_retrievable_after_a_disruption():
    client = _client()
    client.post(
        "/events/flight-cancelled",
        json={"trip_id": "trip-001", "segment_id": "seg-f1", "reason": "mechanical issue"},
    )
    resp = client.get("/trips/trip-001/audit")
    assert resp.status_code == 200
    assert len(resp.json()) > 0


def test_reset_restores_seed_state():
    client = _client()
    client.post(
        "/events/flight-cancelled",
        json={"trip_id": "trip-001", "segment_id": "seg-f1", "reason": "mechanical issue"},
    )
    client.post("/admin/reset")
    resp = client.get("/trips/trip-001")
    flight = next(s for s in resp.json()["segments"] if s["id"] == "seg-f1")
    assert flight["status"] == "confirmed"
    assert flight["flight_number"] == "UA1421"  # back to the original, pre-disruption booking
