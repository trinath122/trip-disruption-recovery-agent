"""Deterministic policy engine. This is the only thing that ever decides
whether a booking is compliant -- the LLM proposes, this validates.

It's used twice per candidate set, which is the load-bearing design decision
in this module:

1. `evaluate_*_candidates` PRE-FILTERS what the proposing step is even shown.
   Blocked-vendor and hopelessly-over-cap options are bucketed away before
   any prompt is built, so the model can't propose what it never saw.
2. `validate_segment` is the FINAL GATE, called again on whatever the
   proposing step actually picked, independently recomputing compliance
   (including re-deriving the time-saved figure for the fare exception
   itself, rather than trusting a number the model claims). Orchestrator
   code only trusts this second check before calling a booking tool.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml

from app.models import CarCandidate, FlightCandidate, HotelCandidate, PolicyDecision, PolicyTier, Segment

_RULES_PATH = Path(__file__).parent / "rules.yaml"


@dataclass
class FlightEvaluation:
    viable: list[FlightCandidate] = field(default_factory=list)
    exception_eligible: list[tuple[FlightCandidate, float]] = field(default_factory=list)
    requires_approval: list[FlightCandidate] = field(default_factory=list)
    blocked: list[FlightCandidate] = field(default_factory=list)
    baseline: Optional[FlightCandidate] = None


@dataclass
class HotelEvaluation:
    viable: list[HotelCandidate] = field(default_factory=list)
    requires_approval: list[HotelCandidate] = field(default_factory=list)
    blocked: list[HotelCandidate] = field(default_factory=list)


@dataclass
class CarEvaluation:
    viable: list[CarCandidate] = field(default_factory=list)
    requires_approval: list[CarCandidate] = field(default_factory=list)
    blocked: list[CarCandidate] = field(default_factory=list)


class PolicyEngine:
    def __init__(self, rules_path: Path = _RULES_PATH):
        raw = yaml.safe_load(rules_path.read_text(encoding="utf-8"))
        self.tiers: dict[str, dict] = raw["tiers"]
        self.fare_rank: list[str] = raw["fare_class_rank"]
        self.car_rank: list[str] = raw["car_class_rank"]
        self.blocked_hotels: set[str] = set(raw["vendors"]["blocked_hotels"])
        self.blocked_car: set[str] = set(raw["vendors"]["blocked_car"])
        self.time_saving_exception_hours: float = float(raw["time_saving_exception_hours"])
        self.rule_docs: dict[str, dict] = {r["id"]: r for r in raw["rules"]}

    # ---- helpers -----------------------------------------------------
    def _tier(self, tier: PolicyTier) -> dict:
        return self.tiers[tier]

    def _fare_ok(self, fare_class: str, tier: PolicyTier) -> bool:
        cap = self._tier(tier)["max_fare_class"]
        return self.fare_rank.index(fare_class) <= self.fare_rank.index(cap)

    def _car_class_ok(self, car_class: str, tier: PolicyTier) -> bool:
        cap = self._tier(tier)["car_class_cap"]
        return self.car_rank.index(car_class) <= self.car_rank.index(cap)

    # ---- pre-filter: flights ------------------------------------------
    def evaluate_flight_candidates(
        self,
        candidates: list[FlightCandidate],
        tier: PolicyTier,
        meeting_time=None,
        meeting_city: Optional[str] = None,
    ) -> FlightEvaluation:
        result = FlightEvaluation()
        # No blocked-vendor list applies to flights in this policy (only hotels/cars).
        non_blocked = candidates

        compliant = [c for c in non_blocked if self._fare_ok(c.fare_class, tier)]
        over_cap = [c for c in non_blocked if not self._fare_ok(c.fare_class, tier)]

        if compliant:
            result.baseline = min(compliant, key=lambda c: c.arrive_time)

        def meets_deadline(c: FlightCandidate) -> bool:
            if meeting_time is None or (meeting_city and c.destination != meeting_city):
                return True
            return c.arrive_time <= meeting_time

        cap = self._tier(tier)["auto_approve_cost_cap"]
        for c in compliant:
            if meets_deadline(c) and c.cost <= cap:
                result.viable.append(c)
            else:
                result.requires_approval.append(c)

        for c in over_cap:
            if result.baseline is not None:
                time_saved_hours = (result.baseline.arrive_time - c.arrive_time).total_seconds() / 3600.0
            else:
                time_saved_hours = 0.0
            if time_saved_hours > self.time_saving_exception_hours and c.cost <= cap:
                result.exception_eligible.append((c, round(time_saved_hours, 2)))
            else:
                result.requires_approval.append(c)

        return result

    # ---- pre-filter: hotels ------------------------------------------
    def evaluate_hotel_candidates(self, candidates: list[HotelCandidate], tier: PolicyTier) -> HotelEvaluation:
        result = HotelEvaluation()
        cap_nightly = self._tier(tier)["hotel_nightly_cap"]
        cap_cost = self._tier(tier)["auto_approve_cost_cap"]
        for c in candidates:
            if c.vendor in self.blocked_hotels:
                result.blocked.append(c)
            elif c.nightly_rate <= cap_nightly and c.cost <= cap_cost:
                result.viable.append(c)
            else:
                result.requires_approval.append(c)
        return result

    # ---- pre-filter: cars ----------------------------------------------
    def evaluate_car_candidates(self, candidates: list[CarCandidate], tier: PolicyTier) -> CarEvaluation:
        result = CarEvaluation()
        cap_cost = self._tier(tier)["auto_approve_cost_cap"]
        for c in candidates:
            if c.vendor in self.blocked_car:
                result.blocked.append(c)
            elif self._car_class_ok(c.car_class, tier) and c.cost <= cap_cost:
                result.viable.append(c)
            else:
                result.requires_approval.append(c)
        return result

    # ---- final gate: re-validate whatever was actually proposed --------
    def validate_segment(
        self,
        segment: Segment,
        tier: PolicyTier,
        *,
        flight_baseline: Optional[FlightCandidate] = None,
        citation_ids: Optional[list[str]] = None,
        meeting_time=None,
        meeting_city: Optional[str] = None,
    ) -> PolicyDecision:
        citation_ids = citation_ids or []
        tier_cfg = self._tier(tier)

        if (
            segment.type == "flight"
            and meeting_time is not None
            and (meeting_city is None or segment.destination == meeting_city)
            and segment.arrive_time is not None
            and segment.arrive_time > meeting_time
        ):
            return PolicyDecision(
                allowed=False, requires_approval=True, rule_id="R-SCHEDULE-01",
                reason=f"Arrival {segment.arrive_time} is after the meeting time {meeting_time}; "
                "a flight that doesn't serve the trip's purpose cannot be auto-booked regardless of fare compliance.",
            )

        if segment.type == "hotel":
            if segment.vendor in self.blocked_hotels:
                return PolicyDecision(allowed=False, rule_id="R-VENDOR-01", reason=f"{segment.vendor} is a blocked vendor.")
            if segment.nightly_rate and segment.nightly_rate > tier_cfg["hotel_nightly_cap"]:
                return PolicyDecision(
                    allowed=False, requires_approval=True, rule_id="R-HOTEL-01",
                    reason=f"Nightly rate {segment.nightly_rate} exceeds {tier} cap {tier_cfg['hotel_nightly_cap']}.",
                )
            if segment.cost > tier_cfg["auto_approve_cost_cap"]:
                return PolicyDecision(
                    allowed=False, requires_approval=True, rule_id="R-COST-01",
                    reason=f"Cost {segment.cost} exceeds auto-approve cap {tier_cfg['auto_approve_cost_cap']}.",
                )
            return PolicyDecision(allowed=True, reason="Within hotel nightly cap and cost cap.")

        if segment.type == "car":
            if segment.vendor in self.blocked_car:
                return PolicyDecision(allowed=False, rule_id="R-VENDOR-01", reason=f"{segment.vendor} is a blocked vendor.")
            if segment.car_class and not self._car_class_ok(segment.car_class, tier):
                return PolicyDecision(
                    allowed=False, requires_approval=True, rule_id="R-CAR-01",
                    reason=f"Car class {segment.car_class} exceeds {tier} cap {tier_cfg['car_class_cap']}.",
                )
            if segment.cost > tier_cfg["auto_approve_cost_cap"]:
                return PolicyDecision(
                    allowed=False, requires_approval=True, rule_id="R-COST-01",
                    reason=f"Cost {segment.cost} exceeds auto-approve cap {tier_cfg['auto_approve_cost_cap']}.",
                )
            return PolicyDecision(allowed=True, reason="Within car class cap and cost cap.")

        # flight
        if segment.fare_class and self._fare_ok(segment.fare_class, tier):
            if segment.cost > tier_cfg["auto_approve_cost_cap"]:
                return PolicyDecision(
                    allowed=False, requires_approval=True, rule_id="R-COST-01",
                    reason=f"Cost {segment.cost} exceeds auto-approve cap {tier_cfg['auto_approve_cost_cap']}.",
                )
            return PolicyDecision(allowed=True, reason="Within tier fare class cap and cost cap.")

        # over fare-class cap: only allowed via the independently-recomputed
        # time-saving exception, and only if a valid citation was supplied.
        if flight_baseline is not None and segment.arrive_time is not None:
            time_saved_hours = (flight_baseline.arrive_time - segment.arrive_time).total_seconds() / 3600.0
            if time_saved_hours > self.time_saving_exception_hours:
                if "PD-3" not in citation_ids:
                    return PolicyDecision(
                        allowed=False, requires_approval=True, rule_id="R-FARE-01",
                        reason="Fare exceeds tier cap; time-saving exception would apply but no citation to PD-3 was "
                        "provided, so it is not trusted.",
                    )
                if segment.cost > tier_cfg["auto_approve_cost_cap"]:
                    return PolicyDecision(
                        allowed=False, requires_approval=True, rule_id="R-COST-01",
                        reason=f"Cost {segment.cost} exceeds auto-approve cap {tier_cfg['auto_approve_cost_cap']}.",
                    )
                return PolicyDecision(
                    allowed=True, rule_id="R-FARE-01", citation_ids=["PD-3"],
                    reason=f"Fare exceeds tier cap but saves {time_saved_hours:.1f}h vs best compliant option "
                    f"(> {self.time_saving_exception_hours}h threshold); manager notified per PD-3.",
                )

        return PolicyDecision(
            allowed=False, requires_approval=True, rule_id="R-FARE-01",
            reason="Fare class exceeds tier cap and does not qualify for the time-saving exception.",
        )


engine = PolicyEngine()
