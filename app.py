"""FastAPI service for fraud risk scoring.

The API loads the saved pipeline once at startup (never trains per request),
validates the JSON body, and returns the fraud probability, risk band and
business decision.

Run with:
    uvicorn app:app --reload

Docs: http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import json
import sys
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

# Allow "python app.py" and "pytest" to import the src package.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from src.data import MODEL_PATH, THRESHOLDS_PATH
from src.features import LOCATIONS, MERCHANT_CATEGORIES, RAW_COLUMNS
from src.risk import band_and_decision


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------

class Transaction(BaseModel):
    """One transaction exactly as the model needs it."""

    amount: float = Field(..., gt=0, le=100_000,
                          description="Transaction amount in USD (0 < amount <= 100,000)")
    transaction_time: datetime = Field(..., description="Timestamp, e.g. 2025-12-01T02:14:00")
    merchant_category: str = Field(..., description="One of the 12 known merchant categories")
    customer_age: int = Field(..., ge=18, le=100, description="Customer age in years")
    previous_transactions: int = Field(..., ge=0, le=100_000,
                                       description="Number of earlier transactions on the account")
    failed_attempts: int = Field(..., ge=0, le=12,
                                 description="Failed authorization attempts for this transaction (0-12)")
    location: str = Field(..., description="One of the 24 known transaction locations")

    @field_validator("merchant_category")
    @classmethod
    def validate_category(cls, value: str) -> str:
        """Normalise the text and reject categories the model has never seen."""
        normalised = value.strip().title()
        if normalised not in MERCHANT_CATEGORIES:
            raise ValueError(f"unknown merchant_category: {value!r}")
        return normalised

    @field_validator("location")
    @classmethod
    def validate_location(cls, value: str) -> str:
        normalised = value.strip().title()
        if normalised not in LOCATIONS:
            raise ValueError(f"unknown location: {value!r}")
        return normalised


class Prediction(BaseModel):
    """Scoring result for one transaction."""

    fraud_probability: float
    risk_band: str
    decision: str
    review_threshold: float
    block_threshold: float


class BatchRequest(BaseModel):
    """One or more transactions to score in a single call."""

    transactions: list[Transaction] = Field(..., min_length=1, max_length=1000)


class BatchResponse(BaseModel):
    predictions: list[Prediction]


# ---------------------------------------------------------------------------
# App lifecycle
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model and thresholds once, when the server starts."""
    app.state.model = None
    app.state.thresholds = None

    if MODEL_PATH.exists() and THRESHOLDS_PATH.exists():
        app.state.model = joblib.load(MODEL_PATH)
        app.state.thresholds = json.loads(THRESHOLDS_PATH.read_text(encoding="utf-8"))

    yield


app = FastAPI(
    title="Fraud Risk Scoring API",
    description=(
        "Scores transactions with a saved scikit-learn pipeline. "
        "Risk bands: LOW -> APPROVE, MEDIUM -> REVIEW, HIGH -> BLOCK."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _to_frame(transactions: list[Transaction]) -> pd.DataFrame:
    """Map API fields back to the raw column names the pipeline expects."""
    rows = [
        {
            "Amount": transaction.amount,
            "TransactionTime": transaction.transaction_time,
            "MerchantCategory": transaction.merchant_category,
            "CustomerAge": transaction.customer_age,
            "PreviousTransactions": transaction.previous_transactions,
            "FailedAttempts": transaction.failed_attempts,
            "Location": transaction.location,
        }
        for transaction in transactions
    ]
    return pd.DataFrame(rows, columns=RAW_COLUMNS)


def _score(transactions: list[Transaction]) -> list[Prediction]:
    """Run the saved pipeline and turn probabilities into bands/decisions."""
    if app.state.model is None or app.state.thresholds is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")

    frame = _to_frame(transactions)
    probabilities = app.state.model.predict_proba(frame)[:, 1]

    review = app.state.thresholds["review_threshold"]
    block = app.state.thresholds["block_threshold"]

    results = []
    for probability in probabilities:
        # Round first, then band, so the displayed probability and the band
        # always agree (a value like 0.6149526 displays as 0.6150 and would
        # otherwise be banded LOW while showing MEDIUM in the table).
        probability = round(float(probability), 4)
        band, decision = band_and_decision(probability, review, block)
        results.append(
            Prediction(
                fraud_probability=probability,
                risk_band=band,
                decision=decision,
                review_threshold=review,
                block_threshold=block,
            )
        )
    return results


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
def health() -> dict:
    """Check that the service is up and the model is available."""
    if app.state.model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")
    return {
        "status": "ok",
        "model_loaded": True,
        "model_file": str(MODEL_PATH.name),
        "thresholds": app.state.thresholds,
    }


@app.post("/predict", response_model=Prediction)
def predict(transaction: Transaction) -> Prediction:
    """Score a single transaction."""
    return _score([transaction])[0]


@app.post("/predict-batch", response_model=BatchResponse)
def predict_batch(request: BatchRequest) -> BatchResponse:
    """Score a batch of transactions (1 to 1000 per request)."""
    return BatchResponse(predictions=_score(request.transactions))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
