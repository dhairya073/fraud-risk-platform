"""Risk-band rules shared by the evaluation script and the API.

The thresholds are *learned* from the validation set (see ``src/train.py``)
and stored in ``models/thresholds.json``. This module only turns a
probability into a band and a band into a business decision, so the API and
the report can never disagree.
"""

from __future__ import annotations

# Every band maps to one action.
#   APPROVE -> let the transaction through
#   REVIEW  -> send it to a human analyst
#   BLOCK   -> decline the transaction automatically
BAND_TO_DECISION = {
    "LOW": "APPROVE",
    "MEDIUM": "REVIEW",
    "HIGH": "BLOCK",
}


def risk_band(probability: float, review_threshold: float, block_threshold: float) -> str:
    """Return LOW / MEDIUM / HIGH for a fraud probability."""
    if probability >= block_threshold:
        return "HIGH"
    if probability >= review_threshold:
        return "MEDIUM"
    return "LOW"


def decision_for_band(band: str) -> str:
    """Return the action for a risk band."""
    return BAND_TO_DECISION[band]


def band_and_decision(
    probability: float, review_threshold: float, block_threshold: float
) -> tuple[str, str]:
    """Convenience helper: probability -> (risk band, decision)."""
    band = risk_band(probability, review_threshold, block_threshold)
    return band, decision_for_band(band)
