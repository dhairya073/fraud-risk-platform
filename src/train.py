"""Train, compare, tune and save the fraud model.

Workflow
--------
1. Load and de-duplicate the raw data, then split it chronologically:
   train (first 70%) -> validation (next 15%) -> test (last 15%).
2. Train four models: Dummy, Logistic Regression, Random Forest,
   HistGradientBoosting. Every model is fitted on the training rows only.
3. Tune one hyper-parameter per tunable model with time-series
   cross-validation *on the training set only*.
4. Compare models on the validation set and pick the best PR-AUC.
5. Choose the review/block thresholds from the validation probabilities of
   that train-only model.
6. Refit the winner on train + validation, score the test set exactly once,
   save the whole pipeline with joblib and write the evaluation report.

Run with:
    python -m src.train        (or: python src/train.py)
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

# Allow "python src/train.py" as well as "python -m src.train".
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit

from src.data import (
    DATA_PATH,
    METADATA_PATH,
    MODELS_DIR,
    MODEL_PATH,
    REPORTS_DIR,
    THRESHOLDS_PATH,
    chronological_split,
    load_data,
)
from src.evaluate import (
    compute_metrics,
    find_block_threshold,
    find_review_threshold,
    plot_confusion_matrix,
    plot_feature_importance,
    plot_roc_pr_curves,
    write_report,
)
from src.features import RAW_COLUMNS, TARGET_COLUMN
from src.preprocessing import build_model_pipeline

SEED = 42
# Business assumption: missing a fraud is 10x worse than a manual review.
FALSE_NEGATIVE_COST = 10.0
FALSE_POSITIVE_COST = 1.0


def make_candidates() -> dict:
    """Create one (pipeline, hyper-parameter grid) pair per model."""
    return {
        "Dummy (baseline)": (
            build_model_pipeline(DummyClassifier(strategy="prior")),
            {},
        ),
        "Logistic Regression": (
            build_model_pipeline(
                LogisticRegression(
                    max_iter=2000, class_weight="balanced", random_state=SEED
                )
            ),
            # alpha is the inverse of the old C: alpha = 1 / C.
            {"classifier__alpha": [0.1, 1.0, 10.0]},
        ),
        "Random Forest": (
            build_model_pipeline(
                RandomForestClassifier(
                    n_estimators=200,
                    min_samples_leaf=2,
                    class_weight="balanced_subsample",
                    n_jobs=-1,
                    random_state=SEED,
                )
            ),
            {"classifier__max_depth": [6, 10, 18]},
        ),
        "HistGradientBoosting": (
            build_model_pipeline(
                HistGradientBoostingClassifier(
                    max_iter=200,
                    learning_rate=0.08,
                    class_weight="balanced",
                    random_state=SEED,
                )
            ),
            {},  # optional model, kept with sensible defaults
        ),
    }


def tune(model, grid: dict, X_train, y_train):
    """Tune one hyper-parameter with time-series cross-validation."""
    if not grid:
        return model.fit(X_train, y_train), {}

    search = GridSearchCV(
        estimator=model,
        param_grid=grid,
        scoring="average_precision",  # PR-AUC, the right score for rare fraud
        cv=TimeSeriesSplit(n_splits=3),
        n_jobs=1,  # keep it simple and reproducible on Windows
        refit=True,
        error_score="raise",
    )
    search.fit(X_train, y_train)
    return search.best_estimator_, search.best_params_


def main() -> None:
    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Data and chronological split
    # ------------------------------------------------------------------
    df = load_data(DATA_PATH)
    parts, split_info = chronological_split(df)

    X_train = parts["train"][RAW_COLUMNS]
    y_train = parts["train"][TARGET_COLUMN]
    X_validation = parts["validation"][RAW_COLUMNS]
    y_validation = parts["validation"][TARGET_COLUMN]
    X_test = parts["test"][RAW_COLUMNS]
    y_test = parts["test"][TARGET_COLUMN]

    print(f"Train: {len(X_train):,} rows | "
          f"Validation: {len(X_validation):,} rows | "
          f"Test: {len(X_test):,} rows")

    # ------------------------------------------------------------------
    # 2-3. Train and tune every candidate on the training rows only.
    #      The test set is NOT touched here: models are compared on the
    #      validation rows, and the test rows are scored exactly once at
    #      the end, by the final refitted model.
    # ------------------------------------------------------------------
    fitted_models: dict[str, object] = {}
    validation_probabilities: dict[str, np.ndarray] = {}
    comparison_rows = []

    for name, (pipeline, grid) in make_candidates().items():
        print(f"\nTraining {name} ...")
        model, best_params = tune(pipeline, grid, X_train, y_train)
        fitted_models[name] = model

        validation_prob = model.predict_proba(X_validation)[:, 1]
        validation_probabilities[name] = validation_prob

        validation_metrics = compute_metrics(y_validation, validation_prob, 0.5)

        comparison_rows.append(
            {
                "model": name,
                "best_params": json.dumps(best_params),
                "validation_pr_auc": validation_metrics["pr_auc"],
                "validation_roc_auc": validation_metrics["roc_auc"],
            }
        )
        print(f"  validation PR-AUC={validation_metrics['pr_auc']:.3f} "
              f"ROC-AUC={validation_metrics['roc_auc']:.3f}")

    comparison = pd.DataFrame(comparison_rows).sort_values(
        ["validation_pr_auc", "validation_roc_auc"], ascending=False
    ).reset_index(drop=True)
    comparison.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)

    # ------------------------------------------------------------------
    # 4. Select by validation PR-AUC (never by test performance)
    # ------------------------------------------------------------------
    selected_name = comparison.iloc[0]["model"]
    selected_model = fitted_models[selected_name]
    selected_params = json.loads(comparison.iloc[0]["best_params"])
    print(f"\nSelected model: {selected_name} (validation PR-AUC)")

    # ------------------------------------------------------------------
    # 5. Pick thresholds on the validation probabilities of the train-only
    #    model, using the business cost. (The final model below is refit on
    #    train + validation, so its calibration shifts slightly; the
    #    thresholds stay the documented operating point.)
    # ------------------------------------------------------------------
    validation_prob = validation_probabilities[selected_name]
    review_threshold, validation_cost = find_review_threshold(
        y_validation, validation_prob,
        false_negative_cost=FALSE_NEGATIVE_COST,
        false_positive_cost=FALSE_POSITIVE_COST,
    )
    block_threshold = find_block_threshold(y_validation, validation_prob, min_precision=0.90)
    if block_threshold <= review_threshold:
        block_threshold = min(0.99, review_threshold + 0.10)

    print(f"Review threshold: {review_threshold:.3f} | "
          f"Block threshold: {block_threshold:.3f} | "
          f"Validation cost: {validation_cost:.0f}")

    # ------------------------------------------------------------------
    # 6. Refit on train + validation, score the test set exactly once
    # ------------------------------------------------------------------
    X_fit = pd.concat([X_train, X_validation])
    y_fit = pd.concat([y_train, y_validation])

    final_model = clone(selected_model)
    final_model.fit(X_fit, y_fit)

    test_prob = final_model.predict_proba(X_test)[:, 1]
    test_metrics = compute_metrics(y_test, test_prob, review_threshold)
    test_metrics_default = compute_metrics(y_test, test_prob, 0.50)

    print("\nTest-set results at the chosen threshold:")
    for key in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]:
        print(f"  {key:>10}: {test_metrics[key]:.4f}")
    print(f"  confusion : TP={test_metrics['true_positives']}, "
          f"FP={test_metrics['false_positives']}, "
          f"FN={test_metrics['false_negatives']}, "
          f"TN={test_metrics['true_negatives']}")

    # ------------------------------------------------------------------
    # 7. Save the complete pipeline + thresholds + metadata
    # ------------------------------------------------------------------
    joblib.dump(final_model, MODEL_PATH)
    thresholds = {
        "review_threshold": review_threshold,
        "block_threshold": block_threshold,
        "false_negative_cost": FALSE_NEGATIVE_COST,
        "false_positive_cost": FALSE_POSITIVE_COST,
        "selected_model": selected_name,
        "chosen_on": "validation probabilities of the train-only model",
    }
    THRESHOLDS_PATH.write_text(json.dumps(thresholds, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # 8. Figures and report
    # ------------------------------------------------------------------
    figures = []
    plot_confusion_matrix(y_test, test_prob, review_threshold,
                          REPORTS_DIR / "confusion_matrix.png", selected_name)
    figures.append("confusion_matrix.png")

    plot_roc_pr_curves(y_test, test_prob, review_threshold,
                       REPORTS_DIR / "roc_pr_curves.png", selected_name)
    figures.append("roc_pr_curves.png")

    if plot_feature_importance(final_model, REPORTS_DIR / "feature_importance.png"):
        figures.append("feature_importance.png")

    n_features = len(final_model.named_steps["preprocessing"].get_feature_names_out())
    dataset_info = {
        "raw_rows": int(len(pd.read_csv(DATA_PATH, usecols=["TransactionID"]))),
        "rows": len(df),
        "fraud_rate": float(df[TARGET_COLUMN].mean()),
        "n_features": n_features,
    }

    write_report(
        REPORTS_DIR / "evaluation_report.md",
        dataset_info=dataset_info,
        split_info=split_info,
        comparison=comparison,
        selected_model=selected_name,
        best_params=selected_params,
        thresholds=thresholds,
        validation_metrics=compute_metrics(y_validation, validation_prob, review_threshold),
        test_metrics=test_metrics,
        test_metrics_default=test_metrics_default,
        figures=figures,
    )

    metadata = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "random_state": SEED,
        "selected_model": selected_name,
        "best_params": selected_params,
        "thresholds": thresholds,
        # Metrics of the train-only model on validation, before the final
        # refit on train + validation. Kept for transparency.
        "validation_metrics_at_threshold_train_only_model": compute_metrics(
            y_validation, validation_prob, review_threshold
        ),
        "test_metrics_at_threshold": test_metrics,
        "test_metrics_at_default": test_metrics_default,
        "split": split_info,
        "dataset": dataset_info,
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")

    print(f"\nSaved model      : {MODEL_PATH}")
    print(f"Saved thresholds : {THRESHOLDS_PATH}")
    print(f"Saved metadata   : {METADATA_PATH}")
    print(f"Report           : {REPORTS_DIR / 'evaluation_report.md'}")


if __name__ == "__main__":
    main()
