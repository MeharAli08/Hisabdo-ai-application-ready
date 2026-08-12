"""
app.py
------
The API server -- the "Backend/API" + "AI Service" layer in:
    User -> Website/Web App/Mobile App -> Backend/API -> AI Service
         -> AI Model/API -> Response

Endpoints:
    GET  /health           - liveness + readiness check
    POST /predict           - categorize ONE expense
    POST /predict-bulk      - categorize a LIST of expenses (e.g. CSV import)

Flow per request:
    Client -> [rate limit check] -> [validate: schema.py] -> TF-IDF vectorize
           -> model.predict_proba -> [validate model output: response_validator.py]
           -> if confident: return category + confidence
           -> if NOT confident: ask llm_fallback (validates its own output too)
           -> return structured JSON to client, OR a structured error

[Day 12] changes from Day 11:
    - Every failure path (bad input, model not loaded, model exception,
      LLM/network failure, unexpected bug) now returns a structured JSON
      error with an appropriate HTTP status code -- the API never returns
      a raw 500 stack trace to a client.
    - Basic rate limiting per client IP on both endpoints.
    - A request ID is attached to every response for support/debugging.
    - Structured logging of every request's outcome.
    - The ML model's own output is validated (response_validator.py)
      before being returned, not just the LLM fallback's output.

Run:
    uvicorn app:app --reload
"""

import os
import logging
import uuid
from typing import List, Optional

import joblib
from fastapi import FastAPI, Body, Request
from fastapi.responses import JSONResponse

from schema import validate_expense, ExpenseInput
from llm_fallback import get_fallback_category, CONFIDENCE_THRESHOLD, CATEGORIES
from response_validator import validate_prediction_output, ResponseValidationError
from rate_limiter import default_limiter, bulk_limiter

MODEL_PATH = "model/model.pkl"
VECTORIZER_PATH = "model/vectorizer.pkl"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("hisabdo")

app = FastAPI(title="HisabDo Expense Categorization API", version="1.2.0")

# ---- Load trained model + vectorizer once, at startup ----
model = None
vectorizer = None
MODEL_LOAD_ERROR: Optional[str] = None


@app.on_event("startup")
def load_artifacts():
    global model, vectorizer, MODEL_LOAD_ERROR
    try:
        if not (os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH)):
            raise FileNotFoundError(
                "Model artifacts not found. Run `python train_model.py` first."
            )
        model = joblib.load(MODEL_PATH)
        vectorizer = joblib.load(VECTORIZER_PATH)
        logger.info("Model artifacts loaded successfully.")
    except Exception as e:
        # [Day 12] Don't crash the whole process on a bad deploy -- come up
        # in a degraded state and report it clearly on /health and on every
        # request, rather than failing unpredictably mid-request.
        MODEL_LOAD_ERROR = str(e)
        logger.error(f"Failed to load model artifacts: {e}")


def _request_id() -> str:
    return uuid.uuid4().hex[:12]


def _error_response(status_code: int, error: str, request_id: str, details=None):
    body = {"success": False, "error": error, "request_id": request_id}
    if details is not None:
        body["details"] = details
    return JSONResponse(status_code=status_code, content=body)


# ---- Global safety net: no unhandled exception should ever produce a
# raw 500 with a stack trace visible to the client. ----
@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    rid = _request_id()
    logger.exception(f"[{rid}] Unhandled error on {request.url.path}: {exc}")
    return _error_response(
        500, "Internal server error. Please try again or contact support with the request_id.", rid
    )


@app.get("/health")
def health():
    return {
        "status": "ok" if model is not None else "degraded",
        "model_loaded": model is not None,
        "model_load_error": MODEL_LOAD_ERROR,
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "categories": CATEGORIES,
    }


def _client_key(request: Request) -> str:
    # In production, prefer an authenticated user_id when available so
    # limits track real users, not shared NAT/proxy IPs.
    return request.client.host if request.client else "unknown"


def _predict_single(expense: ExpenseInput, request_id: str) -> dict:
    """
    Runs the ML model on one validated expense, validates the model's own
    output, and applies the low-confidence fallback if needed. Any failure
    here is caught by the caller and turned into a structured error --
    this function is allowed to raise.
    """
    vec = vectorizer.transform([expense.description])
    probs = model.predict_proba(vec)[0]
    classes = model.classes_

    best_idx = probs.argmax()
    category = classes[best_idx]
    confidence = round(float(probs[best_idx]), 2)

    # [Day 12] Validate the model's own output before trusting it -- this
    # would only fail if there's a bug (e.g. class list out of sync), but
    # it's cheap insurance against silently returning garbage.
    try:
        validate_prediction_output(category, confidence, valid_categories=list(classes))
    except ResponseValidationError as e:
        logger.error(f"[{request_id}] Model output failed validation: {e.reason}")
        raise

    result = {
        "category": category,
        "confidence": confidence,
        "engine_used": "ml_model",
        "currency": expense.currency,
        "amount": expense.amount,
    }

    if confidence < CONFIDENCE_THRESHOLD:
        fallback = get_fallback_category(expense.description)  # never raises
        result["low_confidence_warning"] = True
        result["fallback_suggestion"] = fallback
    else:
        result["low_confidence_warning"] = False

    return result


@app.post("/predict")
def predict(request: Request, raw_data: dict = Body(...)):
    rid = _request_id()

    allowed, retry_after = default_limiter.is_allowed(_client_key(request))
    if not allowed:
        logger.warning(f"[{rid}] Rate limit exceeded for {_client_key(request)}")
        return _error_response(
            429, f"Rate limit exceeded. Retry after {retry_after}s.", rid
        )

    if model is None or vectorizer is None:
        return _error_response(
            503, "AI service is unavailable (model not loaded). Try again shortly.", rid
        )

    is_valid, result = validate_expense(raw_data)
    if not is_valid:
        logger.info(f"[{rid}] Validation failed: {result}")
        return _error_response(422, "Validation failed", rid, details=result)

    try:
        prediction = _predict_single(result, rid)
    except Exception as e:
        logger.exception(f"[{rid}] Prediction failed: {e}")
        return _error_response(500, "Prediction failed. Please try again.", rid)

    logger.info(f"[{rid}] predict OK -> {prediction['category']} ({prediction['confidence']})")
    return {"success": True, "request_id": rid, "prediction": prediction}


@app.post("/predict-bulk")
def predict_bulk(request: Request, raw_list: List[dict] = Body(...)):
    rid = _request_id()

    allowed, retry_after = bulk_limiter.is_allowed(_client_key(request))
    if not allowed:
        return _error_response(
            429, f"Bulk rate limit exceeded. Retry after {retry_after}s.", rid
        )

    if model is None or vectorizer is None:
        return _error_response(
            503, "AI service is unavailable (model not loaded). Try again shortly.", rid
        )

    if not isinstance(raw_list, list):
        return _error_response(400, "Request body must be a JSON array.", rid)

    MAX_BULK_SIZE = 500  # [Day 12] guard against unbounded batch jobs
    if len(raw_list) > MAX_BULK_SIZE:
        return _error_response(
            400, f"Bulk request too large (max {MAX_BULK_SIZE} items, got {len(raw_list)}).", rid
        )

    results = []
    for idx, raw_data in enumerate(raw_list):
        is_valid, result = validate_expense(raw_data)
        if not is_valid:
            results.append({
                "index": idx,
                "success": False,
                "error": "Validation failed",
                "details": result,
            })
            continue
        try:
            prediction = _predict_single(result, rid)
            results.append({"index": idx, "success": True, "prediction": prediction})
        except Exception as e:
            logger.exception(f"[{rid}] Bulk item {idx} failed: {e}")
            results.append({
                "index": idx,
                "success": False,
                "error": "Prediction failed for this item.",
            })

    ok_count = sum(1 for r in results if r["success"])
    logger.info(f"[{rid}] predict-bulk OK: {ok_count}/{len(results)}")
    return {
        "success": True,
        "request_id": rid,
        "count": len(results),
        "succeeded": ok_count,
        "failed": len(results) - ok_count,
        "results": results,
    }
