"""
schema.py
---------
Defines the REQUIRED INPUT DATA STRUCTURE for the Smart Expense
Categorization feature, and validates incoming requests before they reach
the AI model. This is what a real HisabDo client (website / web app /
mobile app) is expected to send.

Why this matters: the ML model can't tell you "your input was garbage" —
it will just try to predict something. Validation has to happen BEFORE the
model, so bad data never silently produces a misleading category.
"""

from pydantic import BaseModel, field_validator
from typing import Optional
from datetime import date as date_type


class ExpenseInput(BaseModel):
    # ---- Required fields ----
    description: str
    amount: float

    # ---- Optional fields (with sensible defaults) ----
    currency: Optional[str] = "PKR"
    date: Optional[date_type] = None
    user_id: Optional[str] = None
    payment_method: Optional[str] = None  # e.g. "cash", "card", "wallet"

    @field_validator("description")
    @classmethod
    def description_must_be_meaningful(cls, v):
        if v is None or not v.strip():
            raise ValueError("description cannot be empty")
        if len(v.strip()) < 3:
            raise ValueError("description is too short to categorize (min 3 characters)")
        if len(v.strip()) > 300:
            raise ValueError("description is too long (max 300 characters)")
        return v.strip()

    @field_validator("amount")
    @classmethod
    def amount_must_be_positive(cls, v):
        if v is None:
            raise ValueError("amount is required")
        if v <= 0:
            raise ValueError("amount must be greater than 0")
        if v > 10_000_000:
            raise ValueError("amount looks unrealistic (over 10,000,000) — please check")
        return v

    @field_validator("currency")
    @classmethod
    def currency_known(cls, v):
        allowed = {"PKR", "USD", "AED", "GBP", "EUR"}
        if v and v.upper() not in allowed:
            raise ValueError(f"currency must be one of {sorted(allowed)}")
        return v.upper() if v else v


def validate_expense(raw_data: dict):
    """
    Validates a raw dict against ExpenseInput.
    Returns: (is_valid: bool, data_or_errors)
    """
    from pydantic import ValidationError
    try:
        validated = ExpenseInput(**raw_data)
        return True, validated
    except ValidationError as e:
        errors = [
            {"field": ".".join(str(x) for x in err["loc"]), "message": err["msg"]}
            for err in e.errors()
        ]
        return False, errors
