"""Feature engineering for the fraud detection project.

This module turns a raw transaction row into the columns the model uses.
It is deliberately written in small, readable steps so that the same code
can be used for training and for the API.

Key idea
--------
We never change the target column (`IsFraud`) and we never use the
`TransactionID` as a feature: IDs only identify rows, they do not describe
the transaction, so using them would be leakage.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Columns that arrive in the raw CSV. The model only sees these inputs.
RAW_COLUMNS = [
    "Amount",
    "TransactionTime",
    "MerchantCategory",
    "CustomerAge",
    "PreviousTransactions",
    "FailedAttempts",
    "Location",
]

TARGET_COLUMN = "IsFraud"

# The 12 merchant categories used by the dataset.
MERCHANT_CATEGORIES = [
    "Groceries",
    "Dining",
    "Fuel",
    "Online Retail",
    "Electronics",
    "Travel",
    "Entertainment",
    "Healthcare",
    "Utilities",
    "Jewelry",
    "Crypto Exchange",
    "Gambling",
]

# The 24 transaction locations used by the dataset.
LOCATIONS = [
    "Mumbai",
    "Delhi",
    "Bengaluru",
    "Hyderabad",
    "Chennai",
    "Kolkata",
    "Pune",
    "Ahmedabad",
    "Jaipur",
    "Kochi",
    "Singapore",
    "Dubai",
    "London",
    "New York",
    "Toronto",
    "Sydney",
    "Tokyo",
    "Frankfurt",
    "Amsterdam",
    "Hong Kong",
    "Bangkok",
    "Kuala Lumpur",
    "Johannesburg",
    "Sao Paulo",
]

# Every column the model is allowed to use after feature engineering.
NUMERIC_FEATURES = [
    "Amount",
    "LogAmount",
    "CustomerAge",
    "PreviousTransactions",
    "FailedAttempts",
    "TransactionHour",
    "IsWeekend",
    "IsNight",
    "NewCustomer",
]

CATEGORICAL_FEATURES = ["MerchantCategory", "Location"]

# Feature columns that the model actually uses (raw + derived).
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Rules for cleaning invalid values. They are defined once so that training,
# evaluation and the API all use exactly the same definition.
MAX_VALID_AMOUNT = 100_000.0
MIN_VALID_AGE = 18
MAX_VALID_AGE = 100
MAX_VALID_FAILED_ATTEMPTS = 12


def clean_text_column(series: pd.Series) -> pd.Series:
    """Trim spaces and standardise the casing of a text column.

    The result is plain ``object`` dtype with ``np.nan`` for missing values.
    scikit-learn's imputers handle that dtype reliably (pandas' newer
    ``string`` dtype with ``pd.NA`` can trip them up).
    """
    cleaned = series.astype("string").str.strip().str.title()
    return pd.Series(
        cleaned.to_numpy(dtype=object, na_value=np.nan),
        index=series.index,
        name=series.name,
    )


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the raw columns and add derived features.

    Parameters
    ----------
    df : DataFrame with at least the columns in ``RAW_COLUMNS``.

    Returns
    -------
    A new DataFrame with cleaned values and the derived columns listed in
    ``NUMERIC_FEATURES`` / ``CATEGORICAL_FEATURES``.
    """
    data = df.copy()

    # ------------------------------------------------------------------
    # 1. Clean the numeric columns.
    #    pd.to_numeric(errors="coerce") turns text or bad values into NaN,
    #    which the imputer in the pipeline can fill safely.
    # ------------------------------------------------------------------
    data["Amount"] = pd.to_numeric(data["Amount"], errors="coerce").astype(float)
    data.loc[data["Amount"] <= 0, "Amount"] = np.nan
    data.loc[data["Amount"] > MAX_VALID_AMOUNT, "Amount"] = np.nan

    data["CustomerAge"] = pd.to_numeric(data["CustomerAge"], errors="coerce").astype(float)
    data.loc[~data["CustomerAge"].between(MIN_VALID_AGE, MAX_VALID_AGE), "CustomerAge"] = np.nan

    data["PreviousTransactions"] = pd.to_numeric(
        data["PreviousTransactions"], errors="coerce"
    ).astype(float)
    data.loc[data["PreviousTransactions"] < 0, "PreviousTransactions"] = np.nan

    data["FailedAttempts"] = pd.to_numeric(
        data["FailedAttempts"], errors="coerce"
    ).astype(float)
    # 99 is an old "unknown" code, not a real count.
    data.loc[data["FailedAttempts"] > MAX_VALID_FAILED_ATTEMPTS, "FailedAttempts"] = np.nan

    # ------------------------------------------------------------------
    # 2. Clean the text columns ("  mumbai " and "MUMBAI" are the same
    #    place as "Mumbai").
    # ------------------------------------------------------------------
    for column in CATEGORICAL_FEATURES:
        data[column] = clean_text_column(data[column])

    # ------------------------------------------------------------------
    # 3. Derived features. These are the "at least two" extras required by
    #    the brief: transaction hour, weekend flag, night flag, log amount
    #    and new-customer flag.
    # ------------------------------------------------------------------
    data["TransactionTime"] = pd.to_datetime(data["TransactionTime"], errors="coerce")
    data["TransactionHour"] = data["TransactionTime"].dt.hour
    data["IsWeekend"] = (data["TransactionTime"].dt.day_of_week >= 5).astype(int)

    # 22:00-05:59 is the unusual-hours window for a retail transaction.
    hour = data["TransactionHour"]
    data["IsNight"] = ((hour <= 5) | (hour >= 22)).astype(int)

    # Log amount makes the heavy right tail easier for linear models.
    data["LogAmount"] = np.log1p(data["Amount"])

    # A customer with 0-2 previous transactions is "new" and riskier.
    data["NewCustomer"] = (data["PreviousTransactions"] <= 2).astype(float)
    # If the history count is missing we do not guess: leave it missing so
    # the imputer handles it like every other missing number.
    data.loc[data["PreviousTransactions"].isna(), "NewCustomer"] = np.nan

    return data


def make_api_dataframe(payload: dict) -> pd.DataFrame:
    """Build a one-row DataFrame with the same columns the pipeline expects.

    The API receives a flat JSON object; this helper maps it back to the raw
    column names so the model can be reused without any extra preprocessing.
    """
    row = {
        "Amount": payload["amount"],
        "TransactionTime": payload["transaction_time"],
        "MerchantCategory": payload["merchant_category"],
        "CustomerAge": payload["customer_age"],
        "PreviousTransactions": payload["previous_transactions"],
        "FailedAttempts": payload["failed_attempts"],
        "Location": payload["location"],
    }
    return pd.DataFrame([row], columns=RAW_COLUMNS)
