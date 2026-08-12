"""
llm_fallback.py
----------------
Implements the "low-confidence fallback" mentioned in ARCHITECTURE.md's
next steps: when the ML model isn't confident (< CONFIDENCE_THRESHOLD),
ask an LLM to make a judgment call instead of showing the user a shaky
guess.

- Uses PROMPT ENGINEERING: a structured prompt with a fixed category list
  and a strict JSON output contract, so responses are always parsable.
- If ANTHROPIC_API_KEY is not set (or the call fails), falls back to a
  transparent keyword-matching heuristic, so the feature never breaks.
"""

import os
import re
import json

CATEGORIES = [
    "Food & Groceries", "Transport", "Utilities", "Entertainment",
    "Shopping", "Health & Medical", "Education",
]

CONFIDENCE_THRESHOLD = 0.3

# Simple keyword map used only as the offline fallback heuristic
_KEYWORD_MAP = {
    "Food & Groceries": ["food", "grocer", "restaurant", "lunch", "dinner", "cafe", "snack", "meal"],
    "Transport": ["uber", "careem", "taxi", "fuel", "petrol", "bus", "ride", "fare", "rickshaw"],
    "Utilities": ["bill", "electricity", "gas", "internet", "wifi", "water", "mobile"],
    "Entertainment": ["movie", "netflix", "cinema", "concert", "game", "spotify"],
    "Shopping": ["bought", "purchase", "shopping", "mall", "clothes", "shoes"],
    "Health & Medical": ["doctor", "medicine", "hospital", "clinic", "pharmacy", "checkup"],
    "Education": ["tuition", "school", "course", "university", "book", "fee"],
}


def build_prompt(description: str) -> str:
    return f"""You are an expense-categorization assistant for a personal finance app.
Classify the expense description into EXACTLY ONE of these categories:
{", ".join(CATEGORIES)}

Expense description: "{description}"

Return ONLY valid JSON with this exact structure, nothing else:
{{
  "category": "<one of the categories above, exactly as written>",
  "reasoning": "<one short sentence>"
}}"""


def _keyword_fallback(description: str) -> dict:
    text = description.lower()
    for category, keywords in _KEYWORD_MAP.items():
        if any(kw in text for kw in keywords):
            return {
                "category": category,
                "reasoning": "Matched by keyword heuristic (offline fallback).",
                "engine_used": "keyword_fallback",
            }
    return {
        "category": "Uncategorized",
        "reasoning": "No confident match found; needs manual review.",
        "engine_used": "keyword_fallback",
    }


LLM_TIMEOUT_SECONDS = 8  # [Day 12] fail fast rather than hang a client request


def call_claude_for_category(description: str) -> dict:
    """
    Calls the Claude API and returns a dict shaped like
    {"category": ..., "reasoning": ...}. Raises on any failure
    (network, timeout, malformed JSON, hallucinated category) --
    callers must catch and fall back. Never returns unvalidated data.
    """
    import anthropic
    from response_validator import validate_fallback_response, ResponseValidationError

    client = anthropic.Anthropic(timeout=LLM_TIMEOUT_SECONDS)
    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=200,
        messages=[{"role": "user", "content": build_prompt(description)}],
    )
    text = response.content[0].text.strip()
    text = re.sub(r"^```json|```$", "", text, flags=re.MULTILINE).strip()

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as e:
        raise RuntimeError(f"LLM did not return valid JSON: {e}") from e

    # [Day 12] Response validation: never trust the LLM's output shape or
    # its chosen category without checking it against the known category
    # set first. This is what stops a hallucinated/off-contract answer
    # from silently reaching the client.
    try:
        validated = validate_fallback_response(parsed)
    except ResponseValidationError as e:
        raise RuntimeError(f"LLM response failed validation: {e.reason}") from e

    validated["engine_used"] = "claude_api"
    return validated


def get_fallback_category(description: str) -> dict:
    """
    Main entry point: try the LLM, fall back to the offline keyword
    heuristic on ANY failure (missing key, network error, timeout,
    malformed JSON, or a hallucinated/invalid category). The caller is
    always guaranteed a well-formed dict -- this function itself never
    raises, so a flaky AI Model/API can never take the whole request down.
    """
    if os.environ.get("ANTHROPIC_API_KEY"):
        try:
            return call_claude_for_category(description)
        except Exception as e:
            result = _keyword_fallback(description)
            result["fallback_reason"] = f"LLM call failed or was rejected: {e}"
            return result
    return _keyword_fallback(description)
