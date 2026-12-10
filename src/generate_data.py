#!/usr/bin/env python3
"""
Synthetic financial-transaction fraud dataset generator.

Produces a reproducible, fully synthetic dataset with the schema requested by
"Advanced Challenge: Fraud Detection & Risk Scoring":

    TransactionID, Amount, TransactionTime, MerchantCategory, CustomerAge,
    PreviousTransactions, FailedAttempts, Location, IsFraud

No real transactions, customers, or personal data are used. Every row is
sampled from the explicit generative process documented in reports/dataset_card.md and
implemented below, so the dataset can be regenerated bit-for-bit with the
same seed.

Usage:
    python src/generate_data.py                 # 50,000 clean rows + messiness, seed 42
    python src/generate_data.py --rows 100000 --seed 7
    python src/generate_data.py --clean         # pristine version, no injected issues
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Generative parameters (see README.md for the rationale behind each block)
# --------------------------------------------------------------------------

# Merchant category -> (sampling weight, median amount in USD, lognormal sigma,
#                       additive log-odds of fraud)
CATEGORY_PROFILE = {
    "Groceries":       (0.18, 45.0, 0.55, -0.90),
    "Dining":          (0.14, 32.0, 0.60, -0.75),
    "Fuel":            (0.10, 55.0, 0.40, -0.60),
    "Online Retail":   (0.16, 70.0, 0.85,  0.20),
    "Electronics":     (0.07, 420.0, 0.90,  0.55),
    "Travel":          (0.06, 560.0, 1.00,  0.45),
    "Entertainment":   (0.08, 28.0, 0.65, -0.20),
    "Healthcare":      (0.06, 130.0, 0.75, -0.50),
    "Utilities":       (0.07, 95.0, 0.45, -0.60),
    "Jewelry":         (0.02, 950.0, 1.00,  0.60),
    "Crypto Exchange": (0.03, 700.0, 1.10,  0.95),
    "Gambling":        (0.03, 150.0, 0.95,  0.85),
}

# Transaction location -> (sampling weight, additive log-odds of fraud).
# These are synthetic "acquirer geography" placeholders, NOT empirical risk
# ratings for the named cities. Weights are renormalised at run time.
LOCATION_PROFILE = {
    "Mumbai":       (0.085,  0.00),
    "Delhi":        (0.080,  0.05),
    "Bengaluru":    (0.075, -0.05),
    "Hyderabad":    (0.050,  0.00),
    "Chennai":      (0.048,  0.00),
    "Kolkata":      (0.040,  0.05),
    "Pune":         (0.038, -0.05),
    "Ahmedabad":    (0.030,  0.05),
    "Jaipur":       (0.020,  0.05),
    "Kochi":        (0.018,  0.00),
    "Singapore":    (0.045, -0.05),
    "Dubai":        (0.040,  0.05),
    "London":       (0.040,  0.10),
    "New York":     (0.045,  0.15),
    "Toronto":      (0.030, -0.10),
    "Sydney":       (0.028, -0.05),
    "Tokyo":        (0.038, -0.15),
    "Frankfurt":    (0.030,  0.00),
    "Amsterdam":    (0.022,  0.05),
    "Hong Kong":    (0.030,  0.10),
    "Bangkok":      (0.022,  0.15),
    "Kuala Lumpur": (0.020,  0.10),
    "Johannesburg": (0.016,  0.15),
    "Sao Paulo":    (0.016,  0.10),
}

# Relative transaction volume by hour of day (24 values).
HOUR_WEIGHTS = np.array(
    [0.50, 0.35, 0.25, 0.20, 0.25, 0.35, 0.60, 0.90,
     1.20, 1.40, 1.60, 1.70, 1.80, 1.70, 1.60, 1.60,
     1.50, 1.60, 1.80, 1.90, 1.80, 1.50, 1.10, 0.80]
)

# Fraud log-odds by time-of-day band and account tenure.
NIGHT_EFF = 0.55          # 00:00-05:59
LATE_EFF = 0.20           # 22:00-23:59
WEEKEND_EFF = 0.10
NEW_ACCOUNT_EFF = 0.55    # 0-2 prior transactions
YOUNG_ACCOUNT_EFF = 0.15  # 3-9 prior transactions
ESTABLISHED_EFF = -0.20   # 100+ prior transactions


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------

def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable logistic function."""
    out = np.empty_like(x, dtype=float)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def calibrate_intercept(base_logit: np.ndarray, target_rate: float) -> float:
    """Bisection for the intercept that makes the mean predicted rate match."""
    lo, hi = -30.0, 10.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if sigmoid(base_logit + mid).mean() < target_rate:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Rank-based AUC (no scikit-learn dependency)."""
    labels = np.asarray(labels).astype(int)
    ranks = pd.Series(scores).rank(method="average").to_numpy()
    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


# --------------------------------------------------------------------------
# Generator
# --------------------------------------------------------------------------

def inject_messiness(
    df: pd.DataFrame,
    rng: np.random.Generator,
    duplicate_rate: float = 0.003,
) -> tuple[pd.DataFrame, dict]:
    """Add the defects a real raw transaction feed would contain.

    Everything is deliberate and counted, so the EDA can discover it and the
    preprocessing pipeline can clean it. The label column is never corrupted.
    """
    df = df.copy()
    n = len(df)
    issues: dict = {"missing": {}, "invalid": {}, "duplicate_rows": 0,
                    "text_noise_rows": 0}

    # Keep numeric columns as floats so missing values / bad values can be
    # inserted without dtype warnings.
    for column in ["Amount", "CustomerAge", "PreviousTransactions", "FailedAttempts"]:
        df[column] = df[column].astype(float)

    # --- 1. Missing cells (a raw feed with partial data entry failures) -----
    missing_plan = {
        "Amount": 0.002,
        "MerchantCategory": 0.012,
        "CustomerAge": 0.010,
        "PreviousTransactions": 0.004,
        "FailedAttempts": 0.003,
        "Location": 0.015,
    }
    for column, rate in missing_plan.items():
        k = int(round(n * rate))
        idx = rng.choice(n, size=k, replace=False)
        df.loc[idx, column] = np.nan
        issues["missing"][column] = k

    def pick_rows(column: str, k: int) -> np.ndarray:
        """Rows where `column` has a value (so we do not overwrite a NaN)."""
        valid = df.index[df[column].notna()].to_numpy()
        return rng.choice(valid, size=k, replace=False)

    # --- 2. Invalid / suspicious values ------------------------------------
    idx = pick_rows("Amount", 40)
    df.loc[idx, "Amount"] = np.round(rng.uniform(-500.0, -1.0, 40), 2)

    idx = pick_rows("Amount", 25)
    df.loc[idx, "Amount"] = 0.0

    idx = pick_rows("Amount", 40)
    df.loc[idx, "Amount"] = np.round(rng.uniform(100_000.0, 999_999.0, 40), 2)

    idx = pick_rows("CustomerAge", 15)
    df.loc[idx, "CustomerAge"] = 0.0

    idx = pick_rows("CustomerAge", 10)
    df.loc[idx, "CustomerAge"] = 150.0

    idx = pick_rows("PreviousTransactions", 20)
    df.loc[idx, "PreviousTransactions"] = rng.integers(-5, 0, size=20)

    idx = pick_rows("FailedAttempts", 12)
    df.loc[idx, "FailedAttempts"] = 99.0  # "unknown" sentinel from old system

    issues["invalid"] = {
        "Amount <= 0": 65,
        "Amount > 100000": 40,
        "CustomerAge <= 0": 15,
        "CustomerAge >= 100": 10,
        "PreviousTransactions < 0": 20,
        "FailedAttempts == 99": 12,
    }

    # --- 3. Inconsistent text formatting (case and whitespace) -------------
    for column in ["MerchantCategory", "Location"]:
        idx = pick_rows(column, int(round(n * 0.04)))
        values = df.loc[idx, column].astype(str).tolist()
        modes = rng.integers(0, 3, size=len(values))
        noisy = []
        for value, mode in zip(values, modes):
            if mode == 0:
                noisy.append(value.lower())
            elif mode == 1:
                noisy.append(value.upper())
            else:
                noisy.append(f"  {value}  ")
        df.loc[idx, column] = noisy
        issues["text_noise_rows"] += len(values)

    # --- 4. Exact duplicate records (double-loaded batch) -------------------
    k = int(round(n * duplicate_rate))
    dup_idx = rng.choice(n, size=k, replace=False)
    df = pd.concat([df, df.iloc[dup_idx].copy()], ignore_index=True)
    issues["duplicate_rows"] = k

    # Real exports are rarely sorted; shuffle so duplicates are not all at
    # the bottom of the file.
    df = df.iloc[rng.permutation(len(df))].reset_index(drop=True)

    # Count/age columns look nicer as nullable integers in the CSV.
    for column in ["CustomerAge", "PreviousTransactions", "FailedAttempts"]:
        df[column] = df[column].astype("Int64")
    return df, issues


def generate(
    rows: int = 50_000,
    seed: int = 42,
    fraud_rate: float = 0.026,
    accounts: int = 6_000,
    messy: bool = True,
) -> tuple[pd.DataFrame, dict]:
    if rows < 1_000:
        raise ValueError("rows must be >= 1,000")
    if not 0.0 < fraud_rate < 0.5:
        raise ValueError("fraud_rate must be between 0 and 0.5")
    if accounts < 100:
        raise ValueError("accounts must be >= 100")

    rng = np.random.default_rng(seed)

    # ---- 1. Account population -------------------------------------------
    # Age is a customer attribute; it is deliberately NOT used to predict
    # fraud (see README: "control variable, no fraud signal").
    age = np.clip(np.rint(rng.normal(38.0, 13.0, accounts)), 18, 85).astype(int)

    # Activity is heavy-tailed: a few accounts transact far more than others.
    activity = rng.lognormal(mean=0.0, sigma=0.9, size=accounts)
    counts = rng.multinomial(rows, activity / activity.sum())
    account_of_row = np.repeat(np.arange(accounts), counts)

    # ---- 2. Transaction timestamps ---------------------------------------
    day = rng.integers(0, 365, size=rows)
    hour = rng.choice(24, size=rows, p=HOUR_WEIGHTS / HOUR_WEIGHTS.sum())
    minute = rng.integers(0, 60, size=rows)
    second = rng.integers(0, 60, size=rows)

    ts = (
        pd.Timestamp("2025-01-01 00:00:00")
        + pd.to_timedelta(day, unit="D")
        + pd.to_timedelta(hour, unit="h")
        + pd.to_timedelta(minute, unit="m")
        + pd.to_timedelta(second, unit="s")
    )

    ledger = pd.DataFrame({"account": account_of_row, "ts": ts})
    # Order each account's transactions in time so PreviousTransactions is
    # exactly the number of earlier transactions on that account.
    ledger = ledger.sort_values(["account", "ts"], kind="mergesort").reset_index(drop=True)
    ledger["previous_transactions"] = ledger.groupby("account", sort=False).cumcount()
    # Final ledger order = chronological, with the account's age attached.
    ledger = ledger.sort_values("ts", kind="mergesort").reset_index(drop=True)
    ledger["customer_age"] = age[ledger["account"].to_numpy()]

    ts = ledger["ts"]
    hour = ts.dt.hour.to_numpy()
    weekday = ts.dt.weekday.to_numpy()
    prev = ledger["previous_transactions"].to_numpy()
    customer_age = ledger["customer_age"].to_numpy()

    # ---- 3. Categorical context ------------------------------------------
    cat_names = list(CATEGORY_PROFILE)
    cat_weights = np.array([v[0] for v in CATEGORY_PROFILE.values()])
    cat_median = np.array([v[1] for v in CATEGORY_PROFILE.values()])
    cat_sigma = np.array([v[2] for v in CATEGORY_PROFILE.values()])
    cat_eff = np.array([v[3] for v in CATEGORY_PROFILE.values()])
    cat_index = rng.choice(len(cat_names), size=rows, p=cat_weights / cat_weights.sum())

    loc_names = list(LOCATION_PROFILE)
    loc_weights = np.array([v[0] for v in LOCATION_PROFILE.values()])
    loc_eff = np.array([v[1] for v in LOCATION_PROFILE.values()])
    loc_index = rng.choice(len(loc_names), size=rows, p=loc_weights / loc_weights.sum())

    # ---- 4. Fraud propensity ---------------------------------------------
    hour_eff = np.where(hour <= 5, NIGHT_EFF, np.where(hour >= 22, LATE_EFF, 0.0))
    tenure_eff = np.where(
        prev <= 2, NEW_ACCOUNT_EFF,
        np.where(prev <= 9, YOUNG_ACCOUNT_EFF,
                 np.where(prev >= 100, ESTABLISHED_EFF, 0.0)),
    )
    base_logit = (
        cat_eff[cat_index]
        + loc_eff[loc_index]
        + hour_eff
        + WEEKEND_EFF * (weekday >= 5)
        + tenure_eff
    )
    intercept = calibrate_intercept(base_logit, fraud_rate)
    p_fraud = sigmoid(base_logit + intercept)
    is_fraud = (rng.random(rows) < p_fraud).astype(int)

    # ---- 5. Amount --------------------------------------------------------
    amount = cat_median[cat_index] * rng.lognormal(0.0, cat_sigma[cat_index], size=rows)

    fraud_mask = is_fraud == 1
    # 25% of frauds are small "card-testing" probes; the rest skew large.
    probe = fraud_mask & (rng.random(rows) < 0.25)
    amount[probe] = rng.uniform(0.75, 6.0, size=int(probe.sum()))

    big = fraud_mask & ~probe
    amount[big] *= rng.lognormal(0.55, 0.75, size=int(big.sum()))

    # Humans like round numbers: 20% whole-dollar, 10% multiples of five.
    whole = rng.random(rows) < 0.20
    amount[whole] = np.round(amount[whole])
    fives = (~whole) & (rng.random(rows) < 0.10)
    amount[fives] = np.round(amount[fives] / 5.0) * 5.0

    amount = np.clip(np.round(amount, 2), 0.50, 30_000.0)

    # ---- 6. Failed attempts ----------------------------------------------
    failed = np.zeros(rows, dtype=int)
    legit = ~fraud_mask
    failed[legit] = rng.poisson(0.18, size=int(legit.sum()))

    # ~2% of legitimate customers are "fumbling" users (forgotten PIN,
    # insufficient funds, expired card). This overlap keeps FailedAttempts
    # a strong but imperfect signal instead of a perfect class separator.
    strugglers = legit & (rng.random(rows) < 0.02)
    failed[strugglers] += rng.poisson(1.30, size=int(strugglers.sum()))

    fraud_idx = np.flatnonzero(fraud_mask)
    stealth = rng.random(fraud_idx.size) < 0.25  # frauds that look clean
    failed[fraud_idx[stealth]] = rng.poisson(0.25, size=int(stealth.sum()))
    failed[fraud_idx[~stealth]] = rng.poisson(1.60, size=int((~stealth).sum()))
    failed = np.clip(failed, 0, 12)

    # ---- 7. Assemble ------------------------------------------------------
    df = pd.DataFrame(
        {
            "TransactionID": [f"TXN{i:08d}" for i in range(1, rows + 1)],
            "Amount": amount,
            "TransactionTime": ts.dt.strftime("%Y-%m-%d %H:%M:%S"),
            "MerchantCategory": np.array(cat_names)[cat_index],
            "CustomerAge": customer_age,
            "PreviousTransactions": prev,
            "FailedAttempts": failed,
            "Location": np.array(loc_names)[loc_index],
            "IsFraud": is_fraud,
        }
    )

    clean_rows = len(df)
    if messy:
        df, issues = inject_messiness(df, rng)
    else:
        issues = {"missing": {}, "invalid": {}, "duplicate_rows": 0,
                  "text_noise_rows": 0}

    meta = {
        "seed": seed,
        "rows": len(df),
        "rows_clean": clean_rows,
        "messy": messy,
        "accounts": accounts,
        "date_start": str(ts.min()),
        "date_end": str(ts.max()),
        "target_fraud_rate": fraud_rate,
        "expected_fraud_rate": float(p_fraud.mean()),
        "realized_fraud_rate": float(df["IsFraud"].mean()),
        "intercept": float(intercept),
        "data_quality": issues,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    return df, meta


# --------------------------------------------------------------------------
# Profiling / validation report
# --------------------------------------------------------------------------

def _clean_text(series: pd.Series) -> pd.Series:
    """Normalise messy free-text labels: trim spaces and fix the casing."""
    return series.astype("string").str.strip().str.title()


def build_profile(df: pd.DataFrame, meta: dict) -> str:
    lines: list[str] = []
    add = lines.append
    quality = meta["data_quality"]
    ts = pd.to_datetime(df["TransactionTime"], format="%Y-%m-%d %H:%M:%S")

    add("=" * 78)
    add("SYNTHETIC FRAUD DATASET - PROFILE AND VALIDATION REPORT")
    add("=" * 78)
    add(f"Generated (UTC)        : {meta['generated_at']}")
    add(f"Seed                   : {meta['seed']}")
    add(f"Clean transactions     : {meta['rows_clean']:,}")
    add(f"Rows in final CSV      : {len(df):,}  (includes duplicate records)")
    add(f"Accounts simulated     : {meta['accounts']:,}")
    add(f"Date range             : {meta['date_start']}  ->  {meta['date_end']}")
    add(f"Target fraud rate      : {meta['target_fraud_rate']:.4%}")
    add(f"Expected fraud rate    : {meta['expected_fraud_rate']:.4%}")
    add(f"Realized fraud rate    : {meta['realized_fraud_rate']:.4%}")
    if meta["messy"]:
        add("Messiness              : ENABLED (real-world defects injected on purpose)")

    add("")
    add("-" * 78)
    add("DATA QUALITY - BY DESIGN")
    add("-" * 78)
    add("The raw feed is deliberately imperfect. Your EDA must find these and")
    add("your preprocessing must clean them; the target column is never touched.")
    add("")
    add(f"{'Column':<22}{'Missing':>9}{'Missing %':>12}")
    missing = df.isna().sum()
    for column in df.columns:
        count = int(missing[column])
        add(f"{column:<22}{count:>9,}{count / len(df):>11.2%}")

    add("")
    add(f"Rows with a duplicate TransactionID : {int(df['TransactionID'].duplicated().sum()):,}")
    add(f"Unique TransactionIDs               : {df['TransactionID'].nunique():,}")

    add("")
    add("Invalid / suspicious values:")
    amount_le_zero = int((df["Amount"] <= 0).fillna(False).sum())
    amount_huge = int((df["Amount"] > 100_000).fillna(False).sum())
    age_le_zero = int((df["CustomerAge"] <= 0).fillna(False).sum())
    age_old = int((df["CustomerAge"] >= 100).fillna(False).sum())
    prev_negative = int((df["PreviousTransactions"] < 0).fillna(False).sum())
    failed_sentinel = int((df["FailedAttempts"] == 99).fillna(False).sum())
    invalid_rows = [
        ("Amount <= 0", amount_le_zero),
        ("Amount > 100,000", amount_huge),
        ("CustomerAge <= 0", age_le_zero),
        ("CustomerAge >= 100", age_old),
        ("PreviousTransactions < 0", prev_negative),
        ("FailedAttempts == 99 (sentinel)", failed_sentinel),
    ]
    for label, count in invalid_rows:
        add(f"  {label:<32}{count:>7,} rows")

    add("")
    add("Inconsistent text labels:")
    for column in ["MerchantCategory", "Location"]:
        raw = int(df[column].nunique(dropna=True))
        cleaned = int(_clean_text(df[column]).nunique(dropna=True))
        add(f"  {column:<18} {raw:>3} raw variants -> {cleaned:>3} after strip/title")

    add("")
    add("-" * 78)
    add("TARGET / STRUCTURAL CHECKS")
    add("-" * 78)
    checks = [
        ("IsFraud has no missing values",
         int(df["IsFraud"].isna().sum()) == 0, "0 nulls"),
        ("IsFraud in {0,1}", set(df["IsFraud"].unique()) <= {0, 1},
         f"{sorted(int(v) for v in df['IsFraud'].unique())}"),
        ("TransactionTime complete", int(df["TransactionTime"].isna().sum()) == 0,
         "0 nulls"),
        ("TransactionTime parses", bool(ts.notna().all()),
         "YYYY-MM-DD HH:MM:SS"),
        ("TransactionID complete", int(df["TransactionID"].isna().sum()) == 0,
         "0 nulls"),
        ("Duplicate TransactionIDs as injected",
         int(df["TransactionID"].duplicated().sum()) == quality["duplicate_rows"],
         f"{quality['duplicate_rows']} duplicates"),
    ]
    for name, ok, detail in checks:
        add(f"[{'PASS' if ok else 'FAIL'}] {name:<42} {detail}")
    failures = [check for check in checks if not check[1]]
    if failures:
        raise RuntimeError(f"dataset validation failed: {failures}")

    add("")
    add("-" * 78)
    add("CLASS BALANCE (ALL ROWS)")
    add("-" * 78)
    counts = df["IsFraud"].value_counts().sort_index()
    for label, name in [(0, "Legitimate"), (1, "Fraudulent")]:
        n = int(counts.get(label, 0))
        add(f"{name:<12} {n:>8,}  ({n / len(df):.3%})")
    add(f"{'Total':<12} {len(df):>8,}  (100.000%)")

    deduped = df.drop_duplicates(subset="TransactionID")
    add("")
    add(f"After removing {len(df) - len(deduped):,} duplicate records:")
    for label, name in [(0, "Legitimate"), (1, "Fraudulent")]:
        n = int((deduped["IsFraud"] == label).sum())
        add(f"{name:<12} {n:>8,}  ({n / len(deduped):.3%})")

    add("")
    add("-" * 78)
    add("NUMERIC SUMMARY (RAW - INCLUDES INVALID VALUES)")
    add("-" * 78)
    desc = df[["Amount", "CustomerAge", "PreviousTransactions", "FailedAttempts"]].describe(
        percentiles=[0.01, 0.25, 0.50, 0.75, 0.99]
    )
    add(desc.round(2).to_string())

    add("")
    add("-" * 78)
    add("FRAUD RATE BY MERCHANT CATEGORY (CLEANED TEXT)")
    add("-" * 78)
    work = df.assign(category=_clean_text(df["MerchantCategory"]))
    cat = (
        work.groupby("category", dropna=True)
        .agg(transactions=("IsFraud", "size"), frauds=("IsFraud", "sum"),
             fraud_rate=("IsFraud", "mean"))
        .sort_values("fraud_rate", ascending=False)
    )
    for name, row in cat.iterrows():
        add(f"{str(name):<18} {int(row.transactions):>7,} txns  {int(row.frauds):>5,} frauds  "
            f"{row.fraud_rate:>7.3%}")

    add("")
    add("-" * 78)
    add("FRAUD RATE BY FAILED ATTEMPTS (VALID 0-12 ONLY)")
    add("-" * 78)
    valid_failed = df[df["FailedAttempts"].between(0, 12)]
    for k in range(0, 7):
        subset = valid_failed[valid_failed["FailedAttempts"] == k]
        if len(subset):
            add(f"FailedAttempts == {k}: {len(subset):>7,} txns  "
                f"{subset['IsFraud'].mean():>7.3%} fraud")
    high = valid_failed[valid_failed["FailedAttempts"] >= 6]
    add(f"FailedAttempts >= 6: {len(high):>7,} txns  {high['IsFraud'].mean():>7.3%} fraud")

    add("")
    add("-" * 78)
    add("UNIVARIATE SIGNAL (single-feature ROC AUC vs IsFraud)")
    add("-" * 78)

    def add_auc(label: str, mask: pd.Series, score: pd.Series) -> None:
        mask = np.array(mask.fillna(False), dtype=bool)
        values = score.to_numpy(dtype="float64", na_value=np.nan)
        mask &= ~np.isnan(values)
        add(f"{label:<34} AUC = {roc_auc(df['IsFraud'].to_numpy()[mask], values[mask]):.3f}"
            f"  (n={int(mask.sum()):,})")

    add_auc("Amount", df["Amount"].between(0.01, 100_000), df["Amount"])
    add_auc("FailedAttempts", df["FailedAttempts"].between(0, 12), df["FailedAttempts"])
    add_auc("PreviousTransactions (inverted)",
            df["PreviousTransactions"] >= 0, -df["PreviousTransactions"])
    add_auc("Night transaction (00-05h)",
            df["TransactionTime"].notna(), (ts.dt.hour <= 5).astype(int))
    add_auc("Weekend", df["TransactionTime"].notna(), (ts.dt.day_of_week >= 5).astype(int))
    add_auc("New account (<=2 prior)",
            df["PreviousTransactions"] >= 0,
            df["PreviousTransactions"] <= 2)

    add("")
    add("-" * 78)
    add("AMOUNT BY CLASS (VALID AMOUNTS ONLY)")
    add("-" * 78)
    valid_amount = df[df["Amount"].between(0.01, 100_000)]
    by_class = valid_amount.groupby("IsFraud")["Amount"].describe(
        percentiles=[0.25, 0.50, 0.75, 0.95]
    ).round(2)
    by_class.index = ["Legitimate", "Fraudulent"]
    add(by_class.to_string())

    add("")
    add("-" * 78)
    add("TOP LOCATIONS AND FRAUD RATE (CLEANED TEXT)")
    add("-" * 78)
    work = df.assign(city=_clean_text(df["Location"]))
    loc = (
        work.groupby("city", dropna=True)
        .agg(transactions=("IsFraud", "size"), fraud_rate=("IsFraud", "mean"))
        .sort_values("transactions", ascending=False)
    )
    for name, row in loc.head(8).iterrows():
        add(f"{str(name):<14} {int(row.transactions):>7,} txns  {row.fraud_rate:>7.3%} fraud")

    add("")
    add("Note: this is synthetic data. City effects are simulated placeholders for")
    add("acquirer/merchant geography risk, not real-world risk rankings.")
    add("")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=50_000,
                        help="number of transactions (default: 50000)")
    parser.add_argument("--seed", type=int, default=42,
                        help="random seed (default: 42)")
    parser.add_argument("--fraud-rate", type=float, default=0.026,
                        help="target fraud prevalence (default: 0.026)")
    parser.add_argument("--accounts", type=int, default=6_000,
                        help="simulated accounts (default: 6000)")
    parser.add_argument("--clean", action="store_true",
                        help="skip the real-world messiness injection")
    parser.add_argument("--out", type=Path,
                        default=Path("data/raw/synthetic_fraud_transactions.csv"),
                        help="output CSV path")
    args = parser.parse_args()

    df, meta = generate(
        rows=args.rows,
        seed=args.seed,
        fraud_rate=args.fraud_rate,
        accounts=args.accounts,
        messy=not args.clean,
    )

    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, float_format="%.2f")

    profile = build_profile(df, meta)
    profile_path = out.with_name("dataset_profile.txt")
    profile_path.write_text(profile + "\n", encoding="utf-8")

    summary_path = out.with_name("dataset_summary.json")
    valid_amounts = df.loc[df["Amount"].between(0.01, 100_000), "Amount"].astype(float)
    summary = {
        **meta,
        "columns": list(df.columns),
        "fraud_count": int(df["IsFraud"].sum()),
        "amount_usd_valid": {
            "count": int(valid_amounts.size),
            "min": float(valid_amounts.min()),
            "median": float(valid_amounts.median()),
            "mean": round(float(valid_amounts.mean()), 2),
            "max": float(valid_amounts.max()),
        },
        "csv_bytes": out.stat().st_size,
    }
    summary_path.write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")

    print(profile)
    print(f"\nSaved dataset : {out.resolve()}")
    print(f"Saved profile : {profile_path.resolve()}")
    print(f"Saved summary : {summary_path.resolve()}")


if __name__ == "__main__":
    main()
