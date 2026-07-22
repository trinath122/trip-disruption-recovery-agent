from datetime import datetime

from app.models import FlightCandidate, HotelCandidate, Segment
from app.policy.rules import PolicyEngine

engine = PolicyEngine()


def _flight(option_id, fare_class, cost, arrive_hour, destination="AUS", origin="JFK"):
    return FlightCandidate(
        option_id=option_id, vendor="TestAir", fare_class=fare_class, cost=cost,
        origin=origin, destination=destination,
        depart_time=datetime(2026, 8, 11, arrive_hour - 2), arrive_time=datetime(2026, 8, 11, arrive_hour),
        flight_number="TA1",
    )


def test_fare_class_cap_enforced_per_tier():
    candidates = [_flight("A", "economy", 300, 10), _flight("B", "business", 900, 10)]
    result = engine.evaluate_flight_candidates(candidates, "standard", None, None)
    assert [c.option_id for c in result.viable] == ["A"]
    assert [c.option_id for c, _ in result.exception_eligible] == []
    assert [c.option_id for c in result.requires_approval] == ["B"]


def test_time_saving_exception_requires_strictly_more_than_threshold_hours():
    baseline = _flight("A", "economy", 300, 14)  # arrives 14:00
    exactly_4h_earlier = _flight("B", "business", 700, 10)  # arrives 10:00, saves exactly 4.0h
    over_4h_earlier = _flight("C", "business", 700, 9)  # arrives 09:00, saves 5.0h

    result = engine.evaluate_flight_candidates([baseline, exactly_4h_earlier], "standard", None, None)
    assert result.exception_eligible == [], "exactly at the threshold must not qualify"
    assert "B" in [c.option_id for c in result.requires_approval]

    result2 = engine.evaluate_flight_candidates([baseline, over_4h_earlier], "standard", None, None)
    assert [c.option_id for c, _ in result2.exception_eligible] == ["C"]


def test_blocked_vendor_never_allowed_even_if_cheapest():
    cheap_blocked = HotelCandidate(
        option_id="H1", vendor="UnratedInn", city="AUS", nightly_rate=50, nights=1, cost=50,
        room_type="standard", check_in=datetime(2026, 8, 11), check_out=datetime(2026, 8, 12),
    )
    pricier_compliant = HotelCandidate(
        option_id="H2", vendor="Marriott", city="AUS", nightly_rate=200, nights=1, cost=200,
        room_type="standard", check_in=datetime(2026, 8, 11), check_out=datetime(2026, 8, 12),
    )
    result = engine.evaluate_hotel_candidates([cheap_blocked, pricier_compliant], "standard")
    assert [c.option_id for c in result.blocked] == ["H1"]
    assert [c.option_id for c in result.viable] == ["H2"]

    # and the final gate independently rejects it too, even if somehow proposed
    segment = Segment(id="seg-h1", type="hotel", status="proposed", vendor="UnratedInn", cost=50, nightly_rate=50)
    decision = engine.validate_segment(segment, "standard")
    assert decision.allowed is False
    assert decision.rule_id == "R-VENDOR-01"


def test_hotel_over_nightly_cap_requires_approval_not_hard_block():
    segment = Segment(id="seg-h1", type="hotel", status="proposed", vendor="RitzCarlton", cost=340, nightly_rate=340)
    decision = engine.validate_segment(segment, "standard")
    assert decision.allowed is False
    assert decision.requires_approval is True
    assert decision.rule_id == "R-HOTEL-01"


def test_final_gate_rejects_fare_exception_without_valid_citation():
    baseline = _flight("A", "economy", 300, 14)
    over_cap_segment = Segment(
        id="seg-f1", type="flight", status="proposed", vendor="TestAir", cost=700,
        fare_class="business", origin="JFK", destination="AUS", arrive_time=datetime(2026, 8, 11, 9),
    )
    decision_no_citation = engine.validate_segment(over_cap_segment, "standard", flight_baseline=baseline, citation_ids=[])
    assert decision_no_citation.allowed is False

    decision_with_citation = engine.validate_segment(
        over_cap_segment, "standard", flight_baseline=baseline, citation_ids=["PD-3"]
    )
    assert decision_with_citation.allowed is True


def test_final_gate_rejects_flight_arriving_after_meeting_even_if_fare_compliant():
    segment = Segment(
        id="seg-f1", type="flight", status="proposed", vendor="TestAir", cost=300,
        fare_class="economy", origin="JFK", destination="AUS", arrive_time=datetime(2026, 8, 11, 15),
    )
    decision = engine.validate_segment(
        segment, "standard", meeting_time=datetime(2026, 8, 11, 14), meeting_city="AUS",
    )
    assert decision.allowed is False
    assert decision.rule_id == "R-SCHEDULE-01"
