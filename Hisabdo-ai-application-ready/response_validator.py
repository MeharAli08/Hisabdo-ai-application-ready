"""
response_validator.py
----------------------
[Day 12] Validates AI-generated OUTPUT before it is trusted or returned to
a client. This is the counterpart to schema.py (which validates INPUT).

Why this exists: schema.py stops garbage from reaching the model, but
nothing was checking whether the model's own output — especially the LLM
fallback's free-text JSON — is actually well-formed and safe to hand back.
An LLM can return malformed JSON, an invented category, or drift off the
requested schema entirely. This module is the guardrail for that.

Used by:
- llm_fallback.py, to validate Claude's response before returning it.
- app.py, to validate the ML model's own output shape as a final check
  before it goes out over the wire.
"""

from typing import Optional
from llm_fallback import CATEGORIES  # single source of truth for valid labels


class ResponseValidationError(Exception):
    """Raised when an AI-generated response fails structural or content checks."""
    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(reason)


def validate_fallback_response(data: dict) -> dict:
    """
    Validates the JSON returned by the LLM fallback (or keyword heuristic).
    Enforces:
      - it's a dict with the required keys
      - 'category' is one of the known categories (never an invented label)
      - 'reasoning' is a short, non-empty string (guards against the model
        dumping an essay, or leaking something it shouldn't)

    Raises ResponseValidationError on any violation. Callers are expected to
    catch this and fall back to the offline keyword heuristic, so a
    malformed/hallucinated LLM response never reaches the client.
    """
    if not isinstance(data, dict):
        raise ResponseValidationError("fallback response is not a JSON object")

    category = data.get("category")
    reasoning = data.get("reasoning")

    if not category or not isinstance(category, str):
        raise ResponseValidationError("missing or invalid 'category' field")

    if category not in CATEGORIES:
        raise ResponseValidationError(
            f"hallucinated category '{category}' not in allowed set {CATEGORIES}"
        )

    if not reasoning or not isinstance(reasoning, str):
        raise ResponseValidationError("missing or invalid 'reasoning' field")

    if len(reasoning) > 400:
        # Truncate rather than reject outright -- an overlong reasoning
        # string is a quality issue, not a trust issue.
        reasoning = reasoning[:400].rstrip() + "..."

    return {"category": category, "reasoning": reasoning}


def validate_prediction_output(category: str, confidence: float, valid_categories: Optional[list] = None) -> None:
    """
    Sanity-checks the ML model's own output before it's returned.
    Raises ResponseValidationError if the model produced something
    structurally impossible (which would indicate a bug, not user error).
    """
    allowed = valid_categories or CATEGORIES
    if category not in allowed:
        raise ResponseValidationError(f"model produced unknown category '{category}'")
    if not isinstance(confidence, (int, float)) or not (0.0 <= confidence <= 1.0):
        raise ResponseValidationError(f"model produced an invalid confidence value: {confidence}")
