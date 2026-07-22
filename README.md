# Trip-Disruption Recovery Agent

A production-minded vertical slice of an AI-native B2E travel agent: mid-trip, a flight is
cancelled, and the agent re-plans the remaining itinerary under company policy in real time,
rebooking across mocked airline/hotel/ground-transport tools, recovering from failed or partial
tool calls, and returning an updated compliant itinerary with a full audit trail.

Python / FastAPI. Runs entirely offline by default (no API key required) against a deterministic
mock LLM client that implements the exact same interface two real clients do --
[Anthropic Claude](#swapping-in-a-real-llm-backend) and
[Groq](#swapping-in-a-real-llm-backend) (free tier, OpenAI-compatible tool calling).

## Quickstart

```bash
python -m venv .venv
.venv/Scripts/activate          # or: source .venv/bin/activate on macOS/Linux
pip install -r requirements.txt

python evals/run_evals.py       # 10 scenarios, pass/fail scorecard, non-zero exit on failure
pytest tests/ -v                # unit tests: policy engine, retrieval, recovery, resilience, API, approvals, metrics

python cli/demo.py              # lists scenarios, runs the flagship one
python cli/demo.py 02           # run a specific scenario by id prefix

uvicorn app.main:app --reload   # HTTP API on http://127.0.0.1:8000
python scripts/load_test.py     # (with the server running) real throughput/latency numbers
```

State persists to `data/trips.db` (SQLite) across restarts -- delete it, or `POST /admin/reset`,
to get back to the seed fixtures.

## Architecture

```mermaid
flowchart TD
    EVT["POST /events/flight-cancelled"] --> ORCH["Orchestrator (app/orchestrator/agent.py)"]

    subgraph PerSegment["Per affected segment (flight, then hotel/car if impacted)"]
        SEARCH["Search mocked tool<br/>(flights / hotels / cars)"] --> PREFILTER["Deterministic policy<br/>pre-filter (rules.py)"]
        PREFILTER --> RETRIEVE["Retrieve grounded policy<br/>chunks (retrieval.py)"]
        RETRIEVE --> PROPOSE["LLM propose_plan step<br/>(mock / Claude / Groq)<br/>wrapped in timeout+retry<br/>(resilience.py)"]
        PROPOSE --> GROUND["Citation grounding check"]
        GROUND --> GATE["Deterministic policy gate<br/>(final validate_segment)"]
        GATE -->|allowed| BOOK["Book via tool, with<br/>retry + fallback"]
        GATE -->|requires approval| PEND["status = pending_approval"]
        BOOK -->|all candidates fail| MANUAL["status = needs_manual_follow_up"]
    end

    ORCH --> PerSegment
    PerSegment --> IMPACT["Impact analysis:<br/>does this cascade to hotel/car?"]
    IMPACT -->|yes| PerSegment
    PerSegment --> AUDIT["Structured audit trail<br/>(SQLite, durable)"]
    AUDIT --> RESULT["Updated itinerary + summary"]

    PEND --> HUMAN["POST .../approve or /reject<br/>(approvals.py)"]
    HUMAN -->|approve| BOOK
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

A tool failure and an LLM failure are different failure modes and get different handling.
[`app/orchestrator/resilience.py`](app/orchestrator/resilience.py) wraps the one LLM call in a
timeout + bounded retry; if the provider is genuinely unreachable there's no policy-approved
candidate to fall back to the way there is for a flaky booking call, so the only safe response is
to escalate (`requires_approval=True`, no guess) rather than let an exception propagate or, worse,
silently retry forever.

Every datetime is timezone-aware, not naive -- [`app/timezones.py`](app/timezones.py) localizes
fixture and mocked-market-inventory datetimes to the correct IANA zone for their airport/city at
the two points data enters the system, so a cross-timezone itinerary (e.g. SFO -> DEN) compares
meeting deadlines and computes the time-saving-exception math correctly by construction rather
than by coincidence of how a fixture happened to be authored.

## Human approval workflow

A `pending_approval` segment already carries everything needed to book it -- the policy gate
produced it from a specific, already-searched candidate, so approving it doesn't re-run
search/retrieval/the LLM step. [`app/orchestrator/approvals.py`](app/orchestrator/approvals.py):

- `GET /approvals` -- every pending segment across every trip (the ops-facing "what needs a human"
  view).
- `POST /trips/{id}/segments/{id}/approve` -- books the specific candidate a human signed off on.
- `POST /trips/{id}/segments/{id}/reject` -- records the decision; the agent does not
  auto-substitute something else on its own initiative.

There's no real Slack/email integration here (needs credentials this environment doesn't have) --
each escalation instead logs a first-class `notify` audit event naming the traveler's manager, so
the "who gets told, and when" story is real and testable even without a live notification channel.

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
  using a real backend, clearly labeled `estimated=True` otherwise) and a real measured
  `latency_ms` for every search/propose/book call, so cost and latency are visible per
  disruption, not just in aggregate -- this is what backs the numbers in
  [Observability](#observability) and the [load test](#load-testing--real-numbers) below.
- **Bounded LLM-call resilience.** A 10s timeout and 2 retries (`resilience.py`) cap how long and
  how much a single disruption can spend trying to reach the LLM before escalating instead --
  without this, a hung provider call could block a request indefinitely at zero additional value.
- **Idempotency + tool-call caching** avoid redundant provider calls on retries.

## Observability

`GET /metrics` exposes a Prometheus text-exposition endpoint
([`app/metrics.py`](app/metrics.py)): disruptions handled, auto-resolved vs. escalated counts,
retry/fallback/compensation/grounding-violation counts by type, cumulative token usage, and
per-disruption latency percentiles -- all derived from the same audit trail the orchestrator
already produces, so the orchestrator itself stays metrics-agnostic. It's an in-memory registry
(single-process), not `prometheus_client` -- swap that in directly if this needs to survive a
multi-worker deployment.

## Load testing -- real numbers

`scripts/load_test.py` hits a running instance over HTTP and reports real throughput/latency, not
estimates. Measured on this machine, mock LLM backend (SQLite-backed, single `uvicorn` worker):

| Concurrency | Requests | Throughput | p50 | p95 | p99 |
|---|---|---|---|---|---|
| 10 | 100 | 54.3 req/s | 173ms | 248ms | 534ms |
| 50 | 300 | 64.8 req/s | 758ms | 884ms | 1118ms |

Throughput plateaus around ~55-65 req/s as concurrency rises from 10 to 50, while client-observed
latency balloons (173ms -> 758ms p50) even though the server-side per-disruption processing time
(reported by `/metrics`, `disruption_latency_ms_p50`) barely moves (112ms -> 157ms). That gap is
requests queuing, not requests getting slower to process -- consistent with the two bottlenecks
called out in `state_store.py` and `scripts/load_test.py`: SQLite is single-writer, and the DB
calls are synchronous and block the event loop instead of yielding via `asyncio.to_thread` or an
async driver. Both are known, not hidden -- see [What's next](#whats-next).

## Swapping in a real LLM backend

Two real clients exist behind the same `LLMClient.propose` interface as the mock, selected via
`LLM_BACKEND` in `.env` (copy `.env.example`):

**Groq** (free tier, OpenAI-compatible tool calling, low latency):
```
LLM_BACKEND=groq
GROQ_API_KEY=gsk_...      # free at https://console.groq.com
GROQ_MODEL=llama-3.3-70b-versatile
```

**Anthropic Claude** (tool use + prompt caching):
```
LLM_BACKEND=anthropic
ANTHROPIC_API_KEY=sk-...
ANTHROPIC_MODEL=claude-sonnet-5
```

[`app/llm/groq_client.py`](app/llm/groq_client.py) and
[`app/llm/anthropic_client.py`](app/llm/anthropic_client.py) implement the same interface as the
mock client, so no orchestrator code changes either way -- `app/tools/registry.py`'s
`to_openai_tool_schema()` keeps one tool-schema source of truth instead of hand-duplicating it per
provider's tool-calling convention. Groq has no prompt-caching equivalent to Anthropic's
`cache_control`, so its cost/latency story is "free tier + fast inference" rather than caching.
Neither has been exercised against a live key in this environment -- the mock client and the eval
suite exist specifically so the whole system is provably correct without one, and each real client
is a narrow, isolated piece to verify separately once a key is available.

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

- **Fix the load-test bottleneck**: move `state_store.py`'s SQLite calls behind
  `asyncio.to_thread` (or swap to an async driver / Postgres), and add per-trip locking so two
  concurrent disruptions for the same trip can't race each other -- the current design assumes one
  disruption is handled start-to-finish before the next touches that trip.
- Live-model evals once a Groq/Anthropic key is exercised against the real APIs, to catch
  behavioral drift the mock client can't (the mock, by construction, always behaves).
- A real event feed (webhook from an airline/GDS aggregator) in place of the manual
  `POST /events/...` trigger.
- A real notification channel (Slack/email) wired to the `notify` audit event, instead of it just
  being logged.
- AuthN/authZ on the API -- it's wide open right now; a traveler should only be able to trigger
  events for their own trip, and `/approvals` should require an approver role.
- Broaden the eval suite's adversarial coverage (prompt-injection-style attempts inside a tool
  result, not just a lying client) now that the citation-grounding pattern is proven out.

## Repo layout

```
app/
  main.py                     FastAPI app: disruption events, trips/audit, approvals, /metrics
  config.py                   settings + model-routing map
  models.py                   Pydantic models shared across every layer
  state_store.py               SQLite-backed trip/traveler/audit state, seeded from fixtures
  metrics.py                   in-memory counters + Prometheus text-exposition renderer
  timezones.py                 airport/city -> IANA timezone localization
  orchestrator/
    agent.py                   the orchestration loop described above
    audit.py                    structured audit event logger
    recovery.py                  retry/backoff, fallback, compensating cancellation
    resilience.py                 timeout/retry around the LLM call itself
    approvals.py                   human approve/reject workflow
  llm/
    client.py                    LLMClient interface (ProposalRequest/ProposalResponse)
    mock_client.py                deterministic zero-cost default
    anthropic_client.py            real Claude tool-use + prompt caching
    groq_client.py                  real Groq tool-use (OpenAI-compatible, free tier)
    test_clients.py                  adversarial client used only by eval 10
    prompts.py                        static (cacheable) vs dynamic prompt rendering
  policy/
    rules.yaml / rules.py             structured, deterministic policy engine
    retrieval.py                       TF-IDF retriever + citation grounding
    docs/travel_policy.md               human-readable policy text, chunked for retrieval
  tools/
    base.py                            failure injection + idempotency plumbing
    flights.py / hotels.py / ground_transport.py    mocked provider APIs
    registry.py                          tool schema (+ OpenAI-format adapter for Groq)
  fixtures/                            seed travelers/trips + mock market inventory
evals/
  scenarios/*.json                     10 scenarios, see table above
  run_evals.py                          headless runner + scorecard
cli/demo.py                             narrated walkthrough for the demo video
scripts/load_test.py                    real throughput/latency numbers against a live server
tests/                                   policy engine, retrieval, recovery, resilience, approvals, metrics, API
```
