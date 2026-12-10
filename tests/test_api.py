r"""API tests for the fraud-risk FastAPI service in ``app.py``.

Run from the project root:

    .\.venv\Scripts\python.exe -m pytest tests -v

Every test uses ``fastapi.testclient.TestClient`` inside a ``with`` block so
the FastAPI lifespan (which loads the saved model once) really runs, exactly
like it does for a real uvicorn server.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

# Make "import app" work no matter where pytest is started from.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app as app_module  # noqa: E402  (import after sys.path tweak)
from src.data import THRESHOLDS_PATH  # noqa: E402
from src.risk import BAND_TO_DECISION  # noqa: E402

# A complete, valid payload. 250 USD at 02:00 from a Crypto Exchange with 4
# failed attempts is the "suspicious" example used in the project demo.
VALID_TRANSACTION = {
    "amount": 250.0,
    "transaction_time": "2025-12-01T02:14:00",
    "merchant_category": "Crypto Exchange",
    "customer_age": 34,
    "previous_transactions": 1,
    "failed_attempts": 4,
    "location": "Mumbai",
}

# Other valid transactions, used to check that results keep their order in a
# batch and that different inputs really score differently.
LOW_RISK_TRANSACTION = {
    "amount": 40.0,
    "transaction_time": "2025-11-24T13:05:00",
    "merchant_category": "Groceries",
    "customer_age": 45,
    "previous_transactions": 80,
    "failed_attempts": 0,
    "location": "Pune",
}

HIGHER_RISK_TRANSACTION = {
    "amount": 9500.0,
    "transaction_time": "2025-12-06T03:30:00",
    "merchant_category": "Crypto Exchange",
    "customer_age": 27,
    "previous_transactions": 0,
    "failed_attempts": 7,
    "location": "New York",
}

PREDICTION_KEYS = {
    "fraud_probability",
    "risk_band",
    "decision",
    "review_threshold",
    "block_threshold",
}

ALL_FIELDS = list(VALID_TRANSACTION)


def transaction(**overrides) -> dict:
    """Return a copy of ``VALID_TRANSACTION`` with some fields changed."""
    payload = dict(VALID_TRANSACTION)
    payload.update(overrides)
    return payload


@pytest.fixture(scope="module")
def client():
    """One app instance for the tests that only read from the service."""
    with TestClient(app_module.app) as test_client:
        yield test_client


@pytest.fixture(scope="module")
def thresholds() -> dict:
    """The thresholds that were saved when the model was trained."""
    return json.loads(THRESHOLDS_PATH.read_text(encoding="utf-8"))


def expected_band(probability: float, thresholds: dict) -> str:
    """Apply the documented rule: probability -> LOW / MEDIUM / HIGH."""
    if probability >= thresholds["block_threshold"]:
        return "HIGH"
    if probability >= thresholds["review_threshold"]:
        return "MEDIUM"
    return "LOW"


# ---------------------------------------------------------------------------
# 1. Health check
# ---------------------------------------------------------------------------

def test_health_reports_model_loaded(client):
    response = client.get("/health")

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True, "the lifespan should have loaded the model"


# ---------------------------------------------------------------------------
# 2. A valid /predict call
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "payload",
    [VALID_TRANSACTION, LOW_RISK_TRANSACTION, HIGHER_RISK_TRANSACTION],
    ids=["crypto-night", "groceries", "large-crypto"],
)
def test_predict_valid_transaction(client, thresholds, payload):
    response = client.post("/predict", json=payload)

    assert response.status_code == 200, response.text
    prediction = response.json()

    assert PREDICTION_KEYS <= set(prediction), (
        f"missing keys: {PREDICTION_KEYS - set(prediction)}"
    )
    probability = prediction["fraud_probability"]
    assert 0.0 <= probability <= 1.0, f"probability out of range: {probability}"

    # The API must echo the thresholds stored in models/thresholds.json.
    assert prediction["review_threshold"] == pytest.approx(
        thresholds["review_threshold"]
    )
    assert prediction["block_threshold"] == pytest.approx(
        thresholds["block_threshold"]
    )

    # The band must follow the thresholds, and the decision must follow the band.
    band = expected_band(probability, thresholds)
    assert prediction["risk_band"] == band, (
        f"probability {probability} should be {band}, "
        f"got {prediction['risk_band']} (review="
        f"{thresholds['review_threshold']}, block={thresholds['block_threshold']})"
    )
    assert prediction["decision"] == BAND_TO_DECISION[band]


# ---------------------------------------------------------------------------
# 3. Missing required fields -> 422
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("field", ALL_FIELDS)
def test_predict_missing_field_is_rejected(client, field):
    payload = transaction()
    del payload[field]

    response = client.post("/predict", json=payload)

    assert response.status_code == 422, (
        f"payload without {field!r} should be rejected, got {response.status_code}"
    )


# ---------------------------------------------------------------------------
# 4. Wrong field types -> 422
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "field, bad_value",
    [
        ("amount", "abc"),
        ("customer_age", "old"),
        ("transaction_time", "not-a-date"),
        ("failed_attempts", "four"),
    ],
    ids=["amount-text", "age-text", "bad-datetime", "failed-attempts-text"],
)
def test_predict_wrong_type_is_rejected(client, field, bad_value):
    payload = transaction(**{field: bad_value})

    response = client.post("/predict", json=payload)

    assert response.status_code == 422, (
        f"{field!r}={bad_value!r} should be rejected, got {response.status_code}"
    )


# ---------------------------------------------------------------------------
# 5. Values the model has never seen -> 422
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "field, bad_value",
    [
        ("merchant_category", "Space Tourism"),
        ("location", "Atlantis"),
    ],
    ids=["unknown-category", "unknown-location"],
)
def test_predict_unknown_category_or_location_is_rejected(client, field, bad_value):
    payload = transaction(**{field: bad_value})

    response = client.post("/predict", json=payload)

    assert response.status_code == 422, (
        f"unknown {field} {bad_value!r} should be rejected, got {response.status_code}"
    )


# ---------------------------------------------------------------------------
# 6. Batch scoring keeps the order and matches single predictions
# ---------------------------------------------------------------------------

def test_predict_batch_matches_single_predictions(client):
    batch = [VALID_TRANSACTION, LOW_RISK_TRANSACTION, HIGHER_RISK_TRANSACTION]

    batch_response = client.post("/predict-batch", json={"transactions": batch})
    assert batch_response.status_code == 200, batch_response.text
    predictions = batch_response.json()["predictions"]

    assert len(predictions) == len(batch), "one prediction per transaction"

    for index, payload in enumerate(batch):
        single_response = client.post("/predict", json=payload)
        assert single_response.status_code == 200, single_response.text
        single = single_response.json()

        # Same order: prediction at position i belongs to transaction i.
        assert predictions[index]["fraud_probability"] == pytest.approx(
            single["fraud_probability"]
        ), f"batch result {index} does not match its single prediction"
        assert predictions[index]["risk_band"] == single["risk_band"]
        assert predictions[index]["decision"] == single["decision"]


# ---------------------------------------------------------------------------
# 7 and 8. Invalid batch bodies -> 422
# ---------------------------------------------------------------------------

def test_predict_batch_empty_list_is_rejected(client):
    response = client.post("/predict-batch", json={"transactions": []})

    assert response.status_code == 422, "an empty batch must be rejected"


def test_predict_batch_without_transactions_key_is_rejected(client):
    response = client.post("/predict-batch", json={"rows": [VALID_TRANSACTION]})

    assert response.status_code == 422, "a body without 'transactions' must be rejected"


# ---------------------------------------------------------------------------
# 9. The lifespan loads the model again for every new app start
# ---------------------------------------------------------------------------

def test_health_after_client_restart():
    with TestClient(app_module.app) as first_client:
        first_response = first_client.get("/health")

    # The first context is now closed; a fresh one must load the model again.
    with TestClient(app_module.app) as second_client:
        second_response = second_client.get("/health")

    assert first_response.status_code == 200, first_response.text
    assert second_response.status_code == 200, second_response.text
    assert first_response.json()["model_loaded"] is True
    assert second_response.json()["model_loaded"] is True


# ---------------------------------------------------------------------------
# 10. Missing model file -> 503
# ---------------------------------------------------------------------------

def test_missing_model_returns_503(tmp_path):
    missing_model = tmp_path / "no_such_model.joblib"
    assert not missing_model.exists()

    with pytest.MonkeyPatch.context() as patcher:
        # The lifespan reads app.MODEL_PATH, so patch it there.
        patcher.setattr(app_module, "MODEL_PATH", missing_model)

        with TestClient(app_module.app) as client:
            health_response = client.get("/health")
            predict_response = client.post("/predict", json=VALID_TRANSACTION)

        assert health_response.status_code == 503, health_response.text
        assert predict_response.status_code == 503, predict_response.text

    # The patch is undone here; the next lifespan must load the real model.
    with TestClient(app_module.app) as restored_client:
        assert restored_client.get("/health").status_code == 200
