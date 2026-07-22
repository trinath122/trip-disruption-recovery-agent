from fastapi.testclient import TestClient

from app.main import app
from app.state_store import store


def _client():
    store.reset()
    return TestClient(app)


def _escalate_trip_003(client):
    resp = client.post(
        "/events/flight-cancelled",
        json={"trip_id": "trip-003", "segment_id": "seg-f1", "reason": "air traffic control ground stop"},
    )
    body = resp.json()
    seg = next(s for s in body["itinerary"]["segments"] if s["id"] == "seg-f1")
    assert seg["status"] == "pending_approval"
    return body


def test_approve_books_the_pending_segment():
    client = _client()
    _escalate_trip_003(client)

    resp = client.post("/trips/trip-003/segments/seg-f1/approve")
    assert resp.status_code == 200
    seg = resp.json()
    assert seg["status"] == "confirmed"
    assert seg["confirmation_id"] is not None

    persisted = client.get("/trips/trip-003").json()
    persisted_seg = next(s for s in persisted["segments"] if s["id"] == "seg-f1")
    assert persisted_seg["status"] == "confirmed"


def test_reject_marks_segment_rejected_without_booking():
    client = _client()
    _escalate_trip_003(client)

    resp = client.post("/trips/trip-003/segments/seg-f1/reject", json={"reason": "too expensive, will drive instead"})
    assert resp.status_code == 200
    seg = resp.json()
    assert seg["status"] == "rejected"
    assert seg["confirmation_id"] is None


def test_approving_a_non_pending_segment_is_a_conflict():
    client = _client()
    # seg-h1 on trip-001 is already confirmed in the seed fixture, never escalated
    resp = client.post("/trips/trip-001/segments/seg-h1/approve")
    assert resp.status_code == 409


def test_approving_unknown_segment_is_404():
    client = _client()
    resp = client.post("/trips/trip-001/segments/does-not-exist/approve")
    assert resp.status_code == 404


def test_list_pending_approvals_reflects_state():
    client = _client()
    assert client.get("/approvals").json() == []

    _escalate_trip_003(client)
    pending = client.get("/approvals").json()
    assert [(p["trip_id"], p["segment"]["id"]) for p in pending] == [("trip-003", "seg-f1")]

    client.post("/trips/trip-003/segments/seg-f1/approve")
    assert client.get("/approvals").json() == []
