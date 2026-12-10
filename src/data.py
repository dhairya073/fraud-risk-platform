"""Loading and splitting the dataset.

Keeping these helpers in one place guarantees that training, evaluation and
tests use exactly the same rows, in the same order.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

# Project folders (this file lives in <project>/src/).
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "synthetic_fraud_transactions.csv"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
MODEL_PATH = MODELS_DIR / "fraud_model.joblib"
THRESHOLDS_PATH = MODELS_DIR / "thresholds.json"
METADATA_PATH = MODELS_DIR / "model_metadata.json"


def load_data(path: Path | str = DATA_PATH) -> pd.DataFrame:
    """Read the CSV, remove duplicate records, and sort by time.

    The raw dataset contains 150 duplicate rows on purpose (a double-loaded
    batch). A duplicated row would give the model the same transaction twice
    and would also leak between train and test if the two copies ended up on
    different sides of the split, so we remove them before anything else.
    """
    df = pd.read_csv(path)

    before = len(df)
    df = df.drop_duplicates(subset="TransactionID", keep="first")
    print(f"Removed {before - len(df)} duplicate records")

    df["TransactionTime"] = pd.to_datetime(df["TransactionTime"], errors="coerce")
    df = df.dropna(subset=["TransactionTime"])
    df = df.sort_values("TransactionTime").reset_index(drop=True)
    return df


def chronological_split(
    df: pd.DataFrame,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
) -> tuple[dict[str, pd.DataFrame], dict]:
    """Split by time: first 70% train, next 15% validation, last 15% test.

    Fraud models are deployed on *future* transactions, so a random split
    would be too optimistic (it lets the model see the future). A
    chronological split copies the real deployment setting.
    """
    n = len(df)
    train_end = int(n * train_fraction)
    validation_end = int(n * (train_fraction + validation_fraction))

    parts = {
        "train": df.iloc[:train_end].copy(),
        "validation": df.iloc[train_end:validation_end].copy(),
        "test": df.iloc[validation_end:].copy(),
    }

    info = {
        "train": {
            "rows": len(parts["train"]),
            "fraud": int(parts["train"]["IsFraud"].sum()),
            "start": str(parts["train"]["TransactionTime"].min()),
            "end": str(parts["train"]["TransactionTime"].max()),
        },
        "validation": {
            "rows": len(parts["validation"]),
            "fraud": int(parts["validation"]["IsFraud"].sum()),
            "start": str(parts["validation"]["TransactionTime"].min()),
            "end": str(parts["validation"]["TransactionTime"].max()),
        },
        "test": {
            "rows": len(parts["test"]),
            "fraud": int(parts["test"]["IsFraud"].sum()),
            "start": str(parts["test"]["TransactionTime"].min()),
            "end": str(parts["test"]["TransactionTime"].max()),
        },
    }
    return parts, info
