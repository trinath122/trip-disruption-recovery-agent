from fastapi.testclient import TestClient

from app.main import app
from app.state_store import store


def test_metrics_endpoint_reflects_a_handled_disruption():
    store.reset()
    client = TestClient(app)

    before = client.get("/metrics").text

    client.post(
        "/events/flight-cancelled",
        json={"trip_id": "trip-001", "segment_id": "seg-f1", "reason": "mechanical issue"},
    )

    after = client.get("/metrics").text
    assert after != before
    assert "disruptions_total" in after
    assert "disruption_latency_ms_p50" in after
    # every audit event with a real elapsed-time measurement should roll up into latency tracking
    assert "disruption_latency_ms_count" in after
