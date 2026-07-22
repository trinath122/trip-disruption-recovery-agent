# Company Travel Policy

This document is retrieved by the agent at plan-time; the agent must cite a
chunk ID (e.g. `PD-3`) for any judgment call it makes, and every citation is
checked against what was actually retrieved before it's trusted. It does not
itself enforce anything -- enforcement lives in `rules.yaml` /
`app/policy/rules.py`. This doc exists so the agent (and a human reviewing
the audit trail) can see *why* a rule exists, in plain language.

## PD-1: Fare Class Policy

Employees must book within their tier's maximum fare class under normal
circumstances: standard tier flies economy, senior tier flies up to premium
economy, and executive tier flies up to business. This keeps average trip
cost predictable at scale.

## PD-2: Hotel and Ground Transport Policy

Hotel nightly rates and ground transport class are capped per tier to keep
spend predictable. Exceeding the nightly cap does not automatically block a
stay -- it routes the booking to manual approval instead, since sometimes the
cheapest available room genuinely is above the cap (e.g. during a
disruption, in a market with limited inventory).

## PD-3: Time-Saving Fare Exception

During trip disruptions specifically, an employee may book a fare above
their tier's cap if doing so saves more than 4 hours of total travel time
compared to the best fully policy-compliant alternative available at
rebooking time. This exists because the cost of an employee losing half a
business day is usually higher than the fare difference. When this exception
is used, the traveler's manager is notified automatically -- the exception
does not require pre-approval, but it is not silent either.

## PD-4: Manual Approval Thresholds

Any single segment priced above the traveler tier's auto-approve cost cap
requires manual approval before booking, regardless of whether it is
otherwise policy-compliant. The agent should still propose the best
available option in this case and mark it pending approval rather than
leaving the traveler without a plan.

## PD-5: Blocked Vendors

Some vendors are blocked entirely for compliance, safety, or contractual
reasons and must never be booked, at any price, under any exception. Blocked
vendors are excluded from consideration before any other policy check runs.

## PD-6: Disruption Rebooking Principles

When a flight is cancelled mid-trip, the agent should: (1) identify which
downstream hotel and ground-transport segments are actually affected by the
new travel dates -- not every disruption cascades; (2) prefer keeping
already-confirmed segments unchanged when the disruption doesn't affect
them; (3) never leave the traveler with a gap -- if a segment cannot be
rebooked automatically, it must be clearly flagged for manual follow-up
rather than silently dropped; and (4) never book a segment that fails a hard
policy check (blocked vendor, or an unjustified fare-class violation) even
if it is the only available option -- escalate for approval instead.
