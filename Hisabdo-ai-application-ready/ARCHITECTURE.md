# Architecture & Integration Document
## HisabDo – Smart Expense Categorization (Day 12 update)

This extends Day 11 (input contract, validation, low-confidence fallback).
Day 12 makes the feature application-ready: every failure path now returns
a structured error instead of crashing or leaking a stack trace, both the
ML model's and the LLM fallback's *output* is validated (not just input),
basic rate limiting is enforced, and the exact application integration
flow is documented below alongside cost/latency/security research
(see `RESEARCH.md`).

### Day 12 additions at a glance

| Area | Day 11 | Day 12 |
|---|---|---|
| Model-not-loaded | Server would crash or 500 unpredictably | `/health` reports `"degraded"`, endpoints return a clean `503` |
| Unhandled exceptions | Raw 500 / stack trace risk | Global exception handler → structured JSON + `request_id`, never a stack trace to the client |
| LLM fallback output | Trusted as-is once JSON-parsed | `response_validator.py` rejects hallucinated categories / malformed JSON, falls back to the keyword heuristic |
| ML model output | Not checked | `validate_prediction_output()` sanity-checks category + confidence before returning |
| Rate limiting | None | Per-IP sliding window: 30 req/min (`/predict`), 5 req/min (`/predict-bulk`), returns `429` |
| Bulk size | Unbounded | Capped at 500 items/request |
| Observability | Minimal | Structured logs + `request_id` on every response for support/debugging |
| Demo/tests | `run_demo.py` duplicated prediction logic | `run_demo.py` now calls the *same* `app.py` code path the real API uses |

---

### 1. What changed since Day 10

| Day 10 | Day 11 |
|---|---|
| `/predict` accepted any JSON shape | `schema.py` defines and enforces the exact required input structure |
| No validation — bad input would just get a (misleading) prediction | Invalid/incomplete input is rejected with field-level error messages (HTTP 422) before it reaches the model |
| Single prediction only | Added `/predict-bulk` for batches (e.g. CSV import, backfilling old expenses) |
| Low-confidence predictions were shown as-is | `llm_fallback.py` kicks in below a confidence threshold and returns a second opinion + reasoning |
| — | 3 documented realistic use cases (see `USE_CASES.md`) |

---

### 2. Required input data structure

Every request to `/predict` must match this shape (enforced by `schema.py`):

```json
{
  "description": "Uber ride to university",   // required, 3–300 chars
  "amount": 800,                                 // required, > 0, <= 10,000,000
  "currency": "PKR",                             // optional, default "PKR"
  "date": "2026-08-10",                          // optional
  "user_id": "user_101",                         // optional
  "payment_method": "wallet"                     // optional
}
```

`/predict-bulk` accepts a JSON array of the same object shape.

---

### 3. End-to-end flow (updated)

```
 ┌────────────┐   description + amount (+meta)   ┌────────────────────┐
 │   Client    │ ─────────────────────────────────▶│   FastAPI server    │
 │ (Website /  │        POST /predict               │      app.py          │
 │  Web App /  │                                     └────────┬─────────────┘
 │  Mobile App)│                                              │
 └──────┬──────┘                                              ▼
        │                                        ┌──────────────────────────┐
        │                                        │ 1. schema.py validates    │
        │                                        │    the request             │
        │                                        └────────────┬─────────────┘
        │                                          invalid │           │ valid
        │                                                  ▼           ▼
        │                                     422 + field  ┌─────────────────────┐
        │                                     errors        │ 2. TF-IDF vectorize  │
        │                                                    │    + model.predict   │
        │                                                    └──────────┬──────────┘
        │                                                               │
        │                                                    confidence < 0.3?
        │                                                     │yes            │no
        │                                                     ▼                ▼
        │                                      ┌───────────────────────┐  return
        │                                      │ 3. llm_fallback.py      │  category +
        │                                      │  (prompt engineering    │  confidence
        │                                      │  or keyword heuristic)  │
        │                                      └────────────┬────────────┘
        │                                                    ▼
        │                                       return category + confidence
        │                                       + fallback_suggestion
        ◀──────────────────────────────────────────────────────────────────┘
   Client shows suggested category; user accepts/edits it
```

---

### 4. Handling invalid or incomplete input

Validation happens in `schema.py`, entirely before the ML model runs.
Examples proven in `sample_data/sample_input.json` / `sample_output.json`:

| Bad input | What happens |
|---|---|
| Empty `description` | Rejected: "description cannot be empty" |
| Negative `amount` (-1500) | Rejected: "amount must be greater than 0" |
| Unsupported `currency` ("JPY") | Rejected: "currency must be one of [...]" |
| `amount` as text ("twelve hundred") | Rejected: type coercion error |
| Missing `description` or `amount` entirely | Rejected: field required |

The API never crashes on bad input — it always returns a structured
`{"success": false, "error": ..., "details": [...]}` response with HTTP 422
(validation) or 400 (malformed request body), so the client can show
inline form errors.

---

### 5. Processing & validating the AI's own response

Before returning a result to the client, the API also checks the model's
own output quality:

- `confidence` is computed from `predict_proba` (a real probability, 0–1).
- If `confidence < CONFIDENCE_THRESHOLD` (0.3), the response includes
  `"low_confidence_warning": true` plus a `fallback_suggestion` from
  `llm_fallback.py`, so the client can visually flag "AI isn't sure — please
  confirm" instead of silently trusting a shaky guess.
- This is itself a form of output validation: the system doesn't just
  trust the model, it checks whether the model's own confidence clears a
  bar before presenting it as fact.

---

### 6. Integration Planning: User → Website/Web App/Mobile App → Backend/API → AI Service → AI Model/API → Response

```
┌──────┐    ┌───────────────────────────┐    ┌────────────────┐    ┌───────────────────────┐    ┌──────────────────────┐    ┌──────────┐
│ User │───▶│ Website / Web App /        │───▶│  Backend/API    │───▶│  AI Service            │───▶│ AI Model/API           │───▶│ Response │
│      │    │ Mobile App                 │    │  (app.py,       │    │  (schema.py validate,  │    │ model.pkl (local) OR   │    │  (JSON)  │
│      │    │ "Add Expense" form          │    │  FastAPI)       │    │   rate_limiter.py,     │    │ Claude API (fallback,  │    │          │
│      │    │                             │    │                 │    │   response_validator)  │    │  network call)         │    │          │
└──────┘    └───────────────┬─────────────┘    └────────┬────────┘    └───────────┬────────────┘    └───────────┬────────────┘    └────┬─────┘
     ▲                       │  POST /predict            │  1. rate-limit check    │  3. TF-IDF vectorize          │                      │
     │                       │  { description, amount }  │  2. schema.py validate  │     + model.predict_proba     │                      │
     │                       │                            │  (422 if invalid)       │  4. validate_prediction_output│                      │
     │                       │                            │  (503 if model down)    │  5. if confidence < 0.3:      │                      │
     │                       │                            │                         │     call AI Model/API step ──┼─────────────────────▶│
     │                       │                            │                         │     validate_fallback_response│  (or offline keyword │
     │                       │                            │                         │     (reject hallucinated cat) │   heuristic if no key │
     │                       │                            │                         │                                │   / call fails)       │
     │                       │                            │                         │                                │                       │
     │     Renders suggested category + confidence;       │                        structured JSON: category,        │                       │
     │     shows "AI isn't fully sure" if flagged;         │                        confidence, low_confidence_       │                       │
     │     user accepts/corrects before saving             │                        warning, fallback_suggestion,    │                       │
     └───────────────────────────────────────────────────┴────────────────────────  or {success:false, error, ─────┴───────────────────────┘
                                                                                       request_id, details}
```

- **User**: types an expense description + amount into the app (or uploads
  a bank CSV for bulk import).
- **Website / Web App / Mobile App**: the same client-side contract for
  all three platforms — collect fields matching the schema in §2, call the
  backend over HTTPS. No platform talks to the AI Model/API directly; they
  only ever call the Backend/API.
- **Backend/API** (`app.py`, FastAPI): the single entry point and trust
  boundary. It rate-limits, validates input (`schema.py`), and is the only
  layer aware of both HTTP concerns (status codes, JSON shape) and the AI
  Service internals.
- **AI Service**: the orchestration layer inside `app.py` +
  `llm_fallback.py` + `response_validator.py` — decides whether the local
  ML model's answer is trustworthy enough to return as-is, or whether to
  call out to the AI Model/API for a second opinion, and validates
  whatever comes back either way.
- **AI Model/API**: two possible engines, both abstracted behind
  `get_fallback_category()` — the local `model.pkl`/`vectorizer.pkl`
  (TF-IDF + Logistic Regression, no network call, the default/primary
  path) and the external Claude API (only for the low-confidence fallback,
  a real network call, gated behind `ANTHROPIC_API_KEY`).
- **Response**: always a single structured JSON object going back up the
  same chain — either a `{success: true, prediction: {...}}` or a
  `{success: false, error, request_id, details}` — so the Website/Web
  App/Mobile App layer has one consistent contract to build a UI against,
  regardless of which engine actually produced the answer or which step
  failed.

All three client platforms (website, web app backend, mobile app) talk to
the *same* `/predict` and `/predict-bulk` endpoints — there is one backend
contract, not one per platform.

---

### 7. Component requirements checklist

| Component | Required? | Notes |
|---|---|---|
| External AI API | Optional | Anthropic Claude API used only as the low-confidence fallback (`llm_fallback.py`), gated behind `ANTHROPIC_API_KEY`. The core categorization does not need it. |
| ML model | **Yes** | TF-IDF + Logistic Regression (`train_model.py`, `model/model.pkl`) — this is the primary AI engine. |
| Database | Not in this POC | Production version stores each expense + its `(category, confidence, was_corrected)` for retraining and reporting — see next steps. |
| Prompt engineering | Yes (for the fallback path) | `llm_fallback.py` builds a structured prompt with a fixed category list and a strict JSON contract. |
| Python service | **Yes** | `app.py`, FastAPI. |
| Background processing | Not required for single/bulk requests today | Needed later for periodic retraining on corrected labels, and for very large bulk imports (queue with Celery/RQ). |

---

### 8. Known limitations (unchanged from Day 10, still accurate)

- Dataset is small (105 rows, 15/category) → real accuracy on held-out
  data is ~52% in this run (see `model/training_metrics.json`). This is
  expected for a POC-sized dataset and is exactly why the low-confidence
  fallback exists.
- No multilingual (Roman Urdu) support yet.
- No automatic retraining loop yet — corrected labels aren't fed back in.

### 9. Next steps

- Add a database to persist expenses + user corrections.
- Build a scheduled retraining job using corrected labels (background
  processing).
- Expand the dataset significantly with real, anonymized user data.
- Add authentication before any production exposure (rate limiting is now
  in place as of Day 12, but is per-process/per-IP — see limitation below).
- Move rate limiting to a shared store (Redis) once deployed across
  multiple server instances.
- Process bulk-import fallback calls concurrently instead of sequentially.

### 10. Data privacy / cost / latency / rate limits / security / hallucination research

See `RESEARCH.md` for the full write-up. Summary:

- **Privacy**: only `description`/`amount`/`currency`/`date` leave the
  client; only `description` is ever sent to the external LLM, and only on
  the low-confidence path. No request data is persisted in this POC.
- **Cost**: the ML path is free (local inference); cost only accrues on
  the LLM fallback path, which is bounded by a bulk-size cap (500) and a
  tighter bulk rate limit (5/min).
- **Latency**: ML path is sub-10ms; LLM fallback path adds real network
  latency, bounded by an 8-second timeout that degrades to the instant
  keyword heuristic on timeout/failure.
- **Rate limits**: 30 req/min (`/predict`) and 5 req/min (`/predict-bulk`)
  per client IP, enforced in `rate_limiter.py`; known limitation is that
  this is per-process, not shared across instances yet.
- **Security**: input validated before touching any model or prompt;
  fallback category output is restricted to a fixed allow-list to bound
  prompt-injection impact; no stack traces are ever returned to a client.
- **Hallucination handling**: both the ML model's and the LLM fallback's
  output are structurally validated (`response_validator.py`) before being
  trusted; any validation failure degrades to the offline keyword
  heuristic rather than failing the request or returning bad data.
