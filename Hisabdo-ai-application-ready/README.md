# HisabDo – Smart Expense Categorization (AI POC)

Give it an expense description like `"Uber ride to university"`, it tells
you the category — `"Transport"` — with a confidence score. If it's not
confident, it says so and offers a second-opinion suggestion instead of
silently guessing.

**Day 10** built the working ML model + API.
**Day 11** added a strict input contract, validation of invalid/incomplete
input, a low-confidence fallback, a bulk endpoint, and documented use cases.
**Day 12 (today)** makes it application-ready: every AI response (from
both the ML model and the LLM fallback) is now validated before being
trusted, every failure path returns a structured error instead of
crashing, requests are rate limited, and the full integration architecture
+ privacy/cost/security research is documented for wiring this into the
wider Capstone app.

---

## 1. What's inside this folder

```
hisabdo-expense-ai/
├── data/
│   └── expenses_dataset.csv     # 105 labeled expenses, 7 categories
├── model/
│   ├── model.pkl                 # trained Logistic Regression model
│   ├── vectorizer.pkl             # trained TF-IDF vectorizer
│   └── training_metrics.json      # accuracy / precision / recall / F1
├── train_model.py                 # STEP 1: trains the AI model
├── schema.py                      # [Day 11] required INPUT structure + validation
├── llm_fallback.py                # [Day 11] low-confidence fallback (prompt engineering)
│                                   # [Day 12] validated output, timeout, never raises
├── response_validator.py          # [Day 12] validates AI OUTPUT (ML + LLM) before trusting it
├── rate_limiter.py                # [Day 12] per-IP sliding-window rate limiting
├── app.py                         # STEP 2: FastAPI server (/predict, /predict-bulk)
│                                   # [Day 12] structured errors, rate limits, global
│                                   # exception handler, request IDs, degraded-mode /health
├── run_demo.py                    # STEP 3: runs the full pipeline, no server needed
│                                   # [Day 12] now reuses app.py's real pipeline
├── test_live_api.py               # tests against a real running server
│                                   # [Day 12] + rate-limit and malformed-body tests
├── sample_data/
│   ├── sample_input.json          # [Day 11] realistic + intentionally invalid records
│   └── sample_output.json         # [Day 11] actual generated output (proof)
├── requirements.txt
├── ARCHITECTURE.md                # full architecture + integration planning
├── RESEARCH.md                    # [Day 12] privacy, cost, latency, rate limits, security, hallucination
├── USE_CASES.md                   # [Day 11] 3 realistic use cases
└── README.md                      # this file
```

## 2. How it works (one paragraph)

`data/expenses_dataset.csv` has ~105 labeled expenses across 7 categories
(Food & Groceries, Transport, Utilities, Entertainment, Shopping, Health &
Medical, Education). `train_model.py` turns each description into numbers
with **TF-IDF**, then trains a **Logistic Regression** model on those
numbers. `app.py` loads that trained model behind a FastAPI server. Before
anything reaches the model, `schema.py` checks the request is well-formed
(non-empty description, positive amount, known currency, etc.) — invalid
data is rejected immediately with a clear error, never silently guessed at.
If the model itself isn't confident about a valid input, `llm_fallback.py`
provides a second opinion instead of returning a shaky answer as fact.

## 3. Setup

```bash
cd hisabdo-expense-ai
python3 -m venv venv && venv\Scripts\Activate   # optional but recommended
pip install -r requirements.txt
```

## 4. Train the model

```bash
python train_model.py
```
Loads the dataset, trains, prints accuracy/precision/recall/F1, and saves
`model/model.pkl` + `model/vectorizer.pkl` + `model/training_metrics.json`.
Re-run this whenever the dataset changes.

Actual result from this run: **52.4% accuracy** on held-out test data (small
POC-sized dataset — see `ARCHITECTURE.md` §8 for why, and how the
low-confidence fallback compensates for it).

## 5. Try it instantly (no server needed)

```bash
python run_demo.py
```

Runs every record in `sample_data/sample_input.json` — a mix of realistic
and deliberately broken data — through validation and the model, prints
results, and saves them to `sample_data/sample_output.json`. Example of
what you'll see:

```
--- Record 1: {'description': 'Uber ride to university', 'amount': 800, ...} ---
  -> category=Transport confidence=0.31 low_confidence=False

--- Record 6: {'description': '', 'amount': 400, ...} ---
  INVALID INPUT. Errors:
    - description: Value error, description cannot be empty
```

## 6. Run it as a real API server

```bash
uvicorn app:app --reload
```

- **http://127.0.0.1:8000/docs** — interactive Swagger UI, click "Try it out"
- **http://127.0.0.1:8000/health** — liveness check

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"description": "Bought groceries from supermarket", "amount": 3500}'
```

```json
{
  "success": true,
  "prediction": {
    "category": "Food & Groceries",
    "confidence": 0.27,
    "engine_used": "ml_model",
    "currency": "PKR",
    "amount": 3500.0,
    "low_confidence_warning": true,
    "fallback_suggestion": {
      "category": "Food & Groceries",
      "reasoning": "Matched by keyword heuristic (offline fallback).",
      "engine_used": "keyword_fallback"
    }
  }
}
```

Invalid input example:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" -d '{"description": "", "amount": 400}'
```

```json
{
  "success": false,
  "error": "Validation failed",
  "details": [{"field": "description", "message": "description cannot be empty"}]
}
```

For a batch: `POST /predict-bulk` with a JSON array (see
`sample_data/sample_input.json`). While the server is running,
`python test_live_api.py` in a second terminal exercises `/health`,
`/predict`, `/predict-bulk`, and (as of Day 12) the rate-limit and
malformed-request error paths exactly like a real client would.

### Day 12: error handling & rate limiting

Every response — success or failure — is a structured JSON object with a
`request_id` for support/debugging:

```json
// Too many requests (429) — 30/min on /predict, 5/min on /predict-bulk
{ "success": false, "error": "Rate limit exceeded. Retry after 60s.", "request_id": "77efe8c1c456" }
```

```json
// Model not loaded / AI service down (503)
{ "success": false, "error": "AI service is unavailable (model not loaded). Try again shortly.", "request_id": "..." }
```

```json
// Anything unexpected (500) — never a raw stack trace
{ "success": false, "error": "Internal server error. Please try again or contact support with the request_id.", "request_id": "..." }
```

The LLM fallback's own output is also validated before being trusted —
see `response_validator.py`: if the LLM returns malformed JSON or an
invented category, it's rejected and the offline keyword heuristic is
used instead, silently and safely.

## 7. Required input data structure

```json
{
  "description": "Uber ride to university",
  "amount": 800,
  "currency": "PKR",
  "date": "2026-08-10",
  "user_id": "user_101",
  "payment_method": "wallet"
}
```
`description` and `amount` are required; everything else is optional with
sensible defaults. Full validation rules are in `schema.py` and
`ARCHITECTURE.md` §2.

## 8. Optional: enable the real LLM fallback

By default, low-confidence predictions use an offline keyword heuristic.
To use the real Claude API instead:

```bash
export ANTHROPIC_API_KEY=your_key_here  # Windows: set ANTHROPIC_API_KEY=your_key_here
uvicorn app:app --reload
```

## 9. Use cases & architecture

See `USE_CASES.md` for 3 realistic use cases, `ARCHITECTURE.md` for the
full integration diagram (User → Website/Web App/Mobile App →
Backend/API → AI Service → AI Model/API → Response) and component
checklist, and `RESEARCH.md` for privacy, cost, latency, rate limit,
security, and hallucination-handling research.

## 10. Next steps for a production version

- Persist expenses + AI results in a database.
- Add a scheduled retraining job on user-corrected labels.
- Add multilingual (Roman Urdu) support.
- Add authentication (rate limiting is now in place as of Day 12, but is
  per-process — move to a shared store like Redis once multi-instance).
- Process bulk-import fallback calls concurrently instead of sequentially.
