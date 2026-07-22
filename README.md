# Trip-Disruption Recovery Agent

A production-minded vertical slice of an AI-native B2E travel agent: mid-trip, a flight is
cancelled, and the agent re-plans the remaining itinerary under company policy in real time,
rebooking across mocked airline/hotel/ground-transport tools, recovering from failed or partial
tool calls, and returning an updated compliant itinerary with a full audit trail.

Python / FastAPI. Runs entirely offline by default (no API key required) against a deterministic
mock LLM client that implements the exact same interface a real Claude client does -- see
[Swapping in the real Claude API](#swapping-in-the-real-claude-api).

## Quickstart

```bash
python -m venv .venv
.venv/Scripts/activate          # or: source .venv/bin/activate on macOS/Linux
pip install -r requirements.txt

python evals/run_evals.py       # 10 scenarios, pass/fail scorecard, non-zero exit on failure
pytest tests/ -v                # unit tests for the policy engine, retrieval, recovery, API

python cli/demo.py              # lists scenarios, runs the flagship one
python cli/demo.py 02           # run a specific scenario by id prefix

uvicorn app.main:app --reload   # HTTP API on http://127.0.0.1:8000
```

## Architecture

```mermaid
flowchart TD
    EVT["POST /events/flight-cancelled"] --> ORCH["Orchestrator (app/orchestrator/agent.py)"]

    subgraph PerSegment["Per affected segment (flight, then hotel/car if impacted)"]
        SEARCH["Search mocked tool<br/>(flights / hotels / cars)"] --> PREFILTER["Deterministic policy<br/>pre-filter (rules.py)"]
        PREFILTER --> RETRIEVE["Retrieve grounded policy<br/>chunks (retrieval.py)"]
        RETRIEVE --> PROPOSE["LLM propose_plan step<br/>(mock or Claude)"]
        PROPOSE --> GROUND["Citation grounding check"]
        GROUND --> GATE["Deterministic policy gate<br/>(final validate_segment)"]
        GATE -->|allowed| BOOK["Book via tool, with<br/>retry + fallback"]
        GATE -->|requires approval| PEND["status = pending_approval"]
        BOOK -->|all candidates fail| MANUAL["status = needs_manual_follow_up"]
    end

    ORCH --> PerSegment
    PerSegment --> IMPACT["Impact analysis:<br/>does this cascade to hotel/car?"]
    IMPACT -->|yes| PerSegment
    PerSegment --> AUDIT["Structured audit trail"]
    AUDIT --> RESULT["Updated itinerary + summary"]
```

Every phase logs a structured `AuditEvent` (not free text) -- retrieval hits, tool calls,
validation pass/fail with rule id, retries, fallbacks, compensations, and the final decision.
`GET /trips/{id}/audit` exposes the full trail for any disruption handled.

## Keeping the agent from hallucinating policy

Two independent defenses, applied in sequence, because either one alone is a single point of
failure:

**1. Retrieval grounding.** [`app/policy/retrieval.py`](app/policy/retrieval.py) is a
dependency-free TF-IDF + cosine-similarity retriever over
[`app/policy/docs/travel_policy.md`](app/policy/docs/travel_policy.md) (chunked by `## PD-n:`
heading). The proposing step only ever sees candidates the deterministic engine has *already
pre-filtered* into "biddable" (policy-compliant) vs. "reference-only" (not compliant, shown only
so a sensible fallback can be proposed for human approval) -- it cannot propose an option it never
saw. Any citation it produces (e.g. `PD-3`) is checked against the chunk ids that were *actually
retrieved* for that call; a fabricated or stale citation is stripped and logged as a
`grounding_violation` before it ever reaches the policy gate. The retrieval query itself is
conditioned on what the deterministic pre-filter found (e.g. it adds "time saving fare exception"
terms once an exception-eligible candidate exists), not just the raw disruption event -- otherwise
the one policy section that actually matters can rank outside the top-k and never get retrieved at
all (this was a real bug caught while building the eval suite, see `evals/scenarios/03_*`).

**2. A deterministic policy gate that never trusts the model's claims.**
[`app/policy/rules.py`](app/policy/rules.py)'s `validate_segment` is called on whatever the
proposing step actually picked and independently re-derives compliance from scratch: fare-class
cap, the time-saving-exception math (recomputed, not trusted from the model's stated number),
hotel nightly cap, car class cap, per-segment cost cap, blocked vendors, and -- importantly -- that
a replacement flight's arrival doesn't land after the traveler's known meeting time even if its
fare is otherwise compliant. Nothing is ever booked without passing this gate. `evals/scenarios/
10_citation_grounding_adversarial.json` runs a test-only client
([`app/llm/test_clients.py`](app/llm/test_clients.py)) that always tries to sneak through the
cheapest non-compliant option with a fabricated citation, specifically to prove this gate -- not
the model -- is what the system actually relies on.

## Orchestration, tool use, and recovery

[`app/orchestrator/agent.py`](app/orchestrator/agent.py) runs the control flow in plain code, not
inside a prompt: ingest the event -> search + pre-filter replacement candidates -> retrieve
grounded context -> the *one* LLM call in the whole system (a structured "which pre-approved
option" decision, not a chat completion) -> ground its citations -> validate against the
deterministic gate -> execute via the booking tools -> repeat for any hotel/car segments the
disruption actually cascades into (via deterministic, LLM-free `analyze_impact`, since per the
policy doc "not every disruption cascades").

Recovery mechanics live in [`app/orchestrator/recovery.py`](app/orchestrator/recovery.py) and the
mocked tools in [`app/tools/`](app/tools/) support scripted, deterministic failure injection
(`{"book_flight:FL-005-A": "permanent"}` or `{"book_hotel": "transient:2"}`) scoped per-candidate
so a fallback can genuinely succeed rather than hitting the same simulated outage:

- **Retry with backoff** on transient tool failures, up to a configurable limit.
- **Fallback to the next pre-approved candidate** on a permanent failure, rather than surfacing an
  error -- a candidate that already passed the policy pre-filter is safe to fall back to without
  re-running the LLM step.
- **Idempotency keys** on every booking call so a retry can never create a duplicate booking.
- **Compensating cancellation**: if a disruption invalidates an already-confirmed hotel or car
  booking, the stale reservation is actively cancelled *before* the replacement is searched for --
  and if the replacement can't be resolved (no viable candidate, or booking fails with no
  fallback left), the segment is flagged `needs_manual_follow_up` rather than silently dropped.
  A car segment that `depends_on` a hotel is never booked against an unresolved hotel -- it's
  flagged for follow-up too, rather than booked against a pickup location that doesn't exist yet.
- Every one of the above is a structured audit event, so "what did the agent try and why" is
  fully reconstructable after the fact, not just "what did it end up doing."

## Evals

`python evals/run_evals.py` runs 10 scenarios headlessly against the real orchestrator (no server
needed) and asserts structured expectations -- final segment status, which specific candidate got
booked, forbidden-from-ever-being-confirmed option ids, and audit event counts by type. Exit code
is non-zero on any failure, so it's usable as a CI gate.

| # | Scenario | Proves |
|---|---|---|
| 01 | golden-cheapest-compliant | Baseline: cheapest fully-compliant option auto-booked |
| 02 | **policy-tempting-no-compliant-option** | **The headline eval: only an out-of-policy fare makes the meeting, and it doesn't clear the time-saving bar -- must escalate, never auto-book** |
| 03 | time-saving-exception-allowed | The one legitimate case where an over-cap fare *should* auto-book, with citation |
| 04 | hotel-budget-cap-escalate | Over-nightly-cap hotel proposed for approval, not booked, while the independently-compliant flight still confirms |
| 05 | blocked-vendor-correctly-avoided | A hard vendor block beats a cheaper price every time |
| 06 | cascading-multi-segment | Flight delay cascades to hotel + dependent car, with compensating cancellation of stale bookings |
| 07 | transient-tool-failure-retry-success | Retry-with-backoff recovers a flaky booking call |
| 08 | permanent-tool-failure-fallback | Falls back to the next pre-approved candidate on a non-retryable failure |
| 09 | cascading-failure-compensation | No fallback exists -> flagged for manual follow-up, dependent car skipped rather than booked blind, stale bookings still compensated |
| 10 | citation-grounding-adversarial | An adversarial "model" that lies about compliance and fabricates a citation still can't get a booking through |

## Cost and latency controls

- **Only one step ever calls an LLM.** Impact analysis, candidate pre-filtering, the
  citation-grounding check, and the final policy gate are all deterministic code -- not because
  they're "too simple for AI," but because making every step that *can* be reliable without a
  model call actually be one is the cheapest and fastest way to run this at fleet scale. See
  `model_routing` in [`app/config.py`](app/config.py).
- **Structured output, not free text.** The one LLM call is a forced tool call
  (`propose_itinerary_change`) with a small, fixed response shape -- no brittle parsing, no
  retry-on-malformed-JSON loop, and the response is cheap to bound in size.
- **Prompt caching on the static portion.** [`app/llm/anthropic_client.py`](app/llm/anthropic_client.py)
  marks the system prompt + tool schema (identical on every call) with `cache_control`, so a fleet
  handling many concurrent disruptions isn't re-processing the same instructions on every call.
- **Bounded retrieval and candidate counts.** Top-k retrieval (default 3 chunks) and pre-filtered
  candidate lists keep the one prompt that does get built small regardless of how large the
  underlying policy doc or market inventory grows.
- **Per-step token/latency accounting.** Every `AuditEvent` carries a `TokenEstimate` (real when
  using the Claude backend, clearly labeled `estimated=True` otherwise) and a latency figure, so
  cost and latency are visible per disruption, not just in aggregate.
- **Idempotency + tool-call caching** avoid redundant provider calls on retries.

## Swapping in the real Claude API

Set in `.env` (copy `.env.example`):

```
LLM_BACKEND=anthropic
ANTHROPIC_API_KEY=sk-...
ANTHROPIC_MODEL=claude-sonnet-5
```

[`app/llm/anthropic_client.py`](app/llm/anthropic_client.py) implements the same `LLMClient.propose`
interface as the mock client, so no orchestrator code changes. It wasn't exercised against a real
key while building this (none was available in this environment) -- the mock client and the eval
suite exist specifically so the whole system is provably correct without one, and the real client
is a narrow, isolated piece to verify separately.

## Build vs. buy

- **Buy: the LLM itself.** No reason to host or fine-tune a model for a single narrow "pick among
  pre-approved options" decision.
- **Buy (skip): a vector DB / hosted embeddings.** At a few KB of policy text, a pure-Python
  TF-IDF retriever is faster to build, has zero infra, and is easier to unit test than standing up
  Pinecone/Weaviate for this corpus size. This is a decision to revisit if the policy corpus grows
  into hundreds of documents across many companies/tiers.
- **Build: the orchestrator control flow**, not LangChain/LangGraph. For a system where the whole
  point is auditable retry/fallback/compensation logic and a clean eval story, hand-rolled control
  flow keeps every decision point visible and testable in isolation (see `tests/test_recovery.py`).
  Would reconsider at real scale for LangGraph's durable checkpointing if disruptions needed to
  survive a process restart mid-flight.
- **Build: the policy engine.** Compliance decisions are the one thing in this system that must
  never depend on model judgment -- this has to be code either way.

## What's next

- Real Anthropic API smoke test once a key is available, plus a small suite of live-model evals
  to catch behavioral drift the mock client can't (the mock, by construction, always behaves).
  Runtime and cost of that model call could be captured in the audit trail as an additional check.
- A durable trip/event store (Postgres) and a real event feed (webhook from an airline/GDS
  aggregator) in place of the in-memory `StateStore` and the manual `POST /events/...` trigger.
- A "human approval" endpoint/flow for `pending_approval` segments, instead of them just sitting
  in that state.
- Concurrency: multiple disruptions for the same trip, or the same shared inventory, arriving at
  once -- the current design assumes one disruption is handled start-to-finish before the next.
- Broaden the eval suite's adversarial coverage (prompt-injection-style attempts inside a tool
  result, not just a lying client) now that the citation-grounding pattern is proven out.

## Repo layout

```
app/
  main.py                     FastAPI app: POST /events/flight-cancelled, GET /trips/{id}[/audit]
  config.py                   settings + model-routing map
  models.py                   Pydantic models shared across every layer
  state_store.py               in-memory trip state, seeded from fixtures
  orchestrator/
    agent.py                   the orchestration loop described above
    audit.py                    structured audit event logger
    recovery.py                  retry/backoff, fallback, compensating cancellation
  llm/
    client.py                    LLMClient interface (ProposalRequest/ProposalResponse)
    mock_client.py                deterministic zero-cost default
    anthropic_client.py            real Claude tool-use + prompt caching
    test_clients.py                 adversarial client used only by eval 10
    prompts.py                       static (cacheable) vs dynamic prompt rendering
  policy/
    rules.yaml / rules.py             structured, deterministic policy engine
    retrieval.py                       TF-IDF retriever + citation grounding
    docs/travel_policy.md               human-readable policy text, chunked for retrieval
  tools/
    base.py                            failure injection + idempotency plumbing
    flights.py / hotels.py / ground_transport.py    mocked provider APIs
  fixtures/                            seed travelers/trips + mock market inventory
evals/
  scenarios/*.json                     10 scenarios, see table above
  run_evals.py                          headless runner + scorecard
cli/demo.py                             narrated walkthrough for the demo video
tests/                                   unit tests: policy engine, retrieval, recovery, API
```
