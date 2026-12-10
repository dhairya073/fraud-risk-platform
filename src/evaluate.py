"""Model evaluation, risk-threshold selection and reporting.

Why not accuracy?
-----------------
With ~2.6% fraud, a model that predicts "legitimate" for every transaction
is 97.4% accurate but catches zero fraud. We therefore report precision,
recall, F1, ROC-AUC and PR-AUC (average precision), and we choose the
decision threshold from the *business cost* of mistakes:

- A false negative (missed fraud) costs about 10x a manual review.
- A false positive (good customer sent to review) costs about 1x a review.

The exact ratio is an assumption; it is written in the report so it can be
challenged and changed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Allow "python src/evaluate.py" as well as "python -m src.evaluate".
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import matplotlib

matplotlib.use("Agg")  # render to files without needing a screen
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.data import (
    DATA_PATH,
    MODEL_PATH,
    REPORTS_DIR,
    THRESHOLDS_PATH,
    chronological_split,
    load_data,
)
from src.features import RAW_COLUMNS, TARGET_COLUMN

# Colours used in every figure.
FRAUD_COLOR = "#C0392B"
LEGIT_COLOR = "#2E86C1"
plt.rcParams.update({
    "figure.dpi": 120,
    "font.size": 10,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(y_true, y_prob, threshold: float) -> dict:
    """Return every metric the brief asks for, at one decision threshold."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "predicted_fraud": int((y_pred == 1).sum()),
    }


def threshold_grid(y_prob) -> np.ndarray:
    """Candidate thresholds taken from the predicted probabilities."""
    probabilities = np.asarray(y_prob, dtype=float)
    candidates = np.quantile(probabilities, np.linspace(0.0, 1.0, 201))
    return np.unique(np.round(candidates, 6))


def find_review_threshold(
    y_true,
    y_prob,
    false_negative_cost: float = 10.0,
    false_positive_cost: float = 1.0,
) -> tuple[float, float]:
    """Choose the threshold that minimises the total business cost.

    Returns ``(best_threshold, best_cost)``.
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)

    best_threshold, best_cost = 0.5, float("inf")
    for threshold in threshold_grid(y_prob):
        predicted = y_prob >= threshold
        false_negatives = int(((y_true == 1) & ~predicted).sum())
        false_positives = int(((y_true == 0) & predicted).sum())
        cost = false_negatives * false_negative_cost + false_positives * false_positive_cost
        if cost < best_cost:
            best_threshold, best_cost = float(threshold), float(cost)
    return best_threshold, best_cost


def find_block_threshold(
    y_true,
    y_prob,
    min_precision: float = 0.90,
    min_alerts: int = 10,
) -> float:
    """Smallest threshold whose precision is at least ``min_precision``.

    "HIGH" risk means we block automatically, so we only do that when at
    least 90% of the alerts at that threshold really are fraud (on the
    validation set).
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)

    for threshold in threshold_grid(y_prob):  # ascending
        predicted = y_prob >= threshold
        alerts = int(predicted.sum())
        if alerts < min_alerts:
            continue
        precision = float(y_true[predicted].mean())
        if precision >= min_precision:
            return float(threshold)
    return 0.9  # fallback when validation has too few positives


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def plot_confusion_matrix(y_true, y_prob, threshold: float, path: Path,
                          model_name: str) -> None:
    """Save a labelled confusion matrix."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    matrix = np.array([[tn, fp], [fn, tp]])
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks([0, 1], ["Predicted legit", "Predicted fraud"])
    ax.set_yticks([0, 1], ["Actual legit", "Actual fraud"])
    ax.set_title(f"{model_name} - confusion matrix\n(threshold = {threshold:.2f})")

    total = matrix.sum()
    for row in range(2):
        for column in range(2):
            value = matrix[row, column]
            share = value / total * 100
            colour = "white" if value > matrix.max() / 2 else "black"
            ax.text(column, row, f"{value:,}\n({share:.1f}%)",
                    ha="center", va="center", color=colour, fontsize=11)
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_roc_pr_curves(y_true, y_prob, threshold: float, path: Path,
                       model_name: str) -> None:
    """Save ROC and precision-recall curves side by side."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    base_rate = y_true.mean()

    predicted = y_prob >= threshold
    point_precision = float(y_true[predicted].mean()) if predicted.any() else 0.0
    point_recall = float(predicted[y_true == 1].mean()) if (y_true == 1).any() else 0.0

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))

    axes[0].plot(fpr, tpr, color=FRAUD_COLOR, lw=2,
                 label=f"ROC-AUC = {roc_auc_score(y_true, y_prob):.3f}")
    axes[0].plot([0, 1], [0, 1], "--", color="grey", lw=1)
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate (recall)")
    axes[0].set_title("ROC curve")
    axes[0].legend(loc="lower right")

    axes[1].plot(recall, precision, color=LEGIT_COLOR, lw=2,
                 label=f"PR-AUC = {average_precision_score(y_true, y_prob):.3f}")
    axes[1].axhline(base_rate, ls="--", color="grey", lw=1,
                    label=f"Baseline = {base_rate:.3f}")
    axes[1].scatter([point_recall], [point_precision], color=FRAUD_COLOR, zorder=5,
                    label=f"Chosen threshold = {threshold:.2f}")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-recall curve")
    axes[1].legend(loc="upper right")

    fig.suptitle(f"{model_name} - held-out test set")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_feature_importance(pipeline, path: Path, top_n: int = 15) -> bool:
    """Save a bar chart of the most important transformed features.

    Works for tree models (``feature_importances_``) and linear models
    (absolute coefficients). Returns False for models that expose neither.
    """
    classifier = pipeline.named_steps["classifier"]
    if hasattr(classifier, "feature_importances_"):
        values = np.asarray(classifier.feature_importances_)
    elif hasattr(classifier, "coef_"):
        values = np.abs(np.asarray(classifier.coef_[0]))
    else:
        return False

    names = pipeline.named_steps["preprocessing"].get_feature_names_out()
    names = [name.split("__")[-1].replace("_", " ") for name in names]
    order = np.argsort(values)[-top_n:]

    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.barh(np.array(names)[order], values[order], color=LEGIT_COLOR)
    ax.set_xlabel("Importance")
    ax.set_title(f"Top {top_n} features - {type(classifier).__name__}")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return True


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _metrics_table(rows: list[tuple[str, dict]]) -> str:
    lines = [
        "| Metric | " + " | ".join(name for name, _ in rows) + " |",
        "| --- | " + " | ".join("---:" for _ in rows) + " |",
    ]
    metric_keys = [
        ("Accuracy", "accuracy", "percent"),
        ("Precision", "precision", "percent"),
        ("Recall", "recall", "percent"),
        ("F1-score", "f1", "percent"),
        ("ROC-AUC", "roc_auc", "number"),
        ("PR-AUC", "pr_auc", "number"),
        ("True positives", "true_positives", "int"),
        ("False positives", "false_positives", "int"),
        ("False negatives", "false_negatives", "int"),
        ("True negatives", "true_negatives", "int"),
    ]
    for label, key, kind in metric_keys:
        cells = []
        for _, metrics in rows:
            value = metrics[key]
            if kind == "percent":
                cells.append(f"{value:.2%}")
            elif kind == "int":
                cells.append(f"{int(value):,}")
            else:
                cells.append(f"{value:.3f}")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(
    path: Path,
    *,
    dataset_info: dict,
    split_info: dict,
    comparison: pd.DataFrame,
    selected_model: str,
    best_params: dict,
    thresholds: dict,
    validation_metrics: dict,
    test_metrics: dict,
    test_metrics_default: dict,
    figures: list[str],
) -> None:
    """Write the evaluation report as Markdown."""
    review = thresholds["review_threshold"]
    block = thresholds["block_threshold"]

    comparison_lines = [
        "| Model | Validation PR-AUC | Validation ROC-AUC |",
        "| --- | ---: | ---: |",
    ]
    for _, row in comparison.iterrows():
        comparison_lines.append(
            f"| {row['model']} | {row['validation_pr_auc']:.3f} | "
            f"{row['validation_roc_auc']:.3f} |"
        )

    report = f"""# Fraud Detection - Evaluation Report

Generated by `src/train.py` on {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}.

## 1. Dataset

| Item | Value |
| --- | ---: |
| Raw rows in CSV | {dataset_info['raw_rows']:,} |
| Unique transactions after de-duplication | {dataset_info['rows']:,} |
| Fraud rate | {dataset_info['fraud_rate']:.2%} |
| Features used | {dataset_info['n_features']} (after encoding) |

The dataset is synthetic and contains deliberately messy raw data (missing
cells, duplicate records, invalid values, inconsistent text). Cleaning
happens inside the fitted pipeline, so the test set is transformed with
statistics learned from the training set only.

## 2. Chronological split

| Split | Rows | Fraud cases | Period |
| --- | ---: | ---: | --- |
| Train | {split_info['train']['rows']:,} | {split_info['train']['fraud']:,} | {split_info['train']['start'][:10]} to {split_info['train']['end'][:10]} |
| Validation | {split_info['validation']['rows']:,} | {split_info['validation']['fraud']:,} | {split_info['validation']['start'][:10]} to {split_info['validation']['end'][:10]} |
| Test | {split_info['test']['rows']:,} | {split_info['test']['fraud']:,} | {split_info['test']['start'][:10]} to {split_info['test']['end'][:10]} |

The split is chronological because the model will score future
transactions. While comparing models, every pipeline is fitted on the
training rows only. Hyperparameters and the decision threshold were chosen
on the training/validation data; the winner is then refit on train +
validation (never test), and the test set is scored exactly once, at the
end, for reporting.

## 3. Models compared

Four models were trained on the same training rows and compared on the same
validation rows. The test set was not used during this step:

- **DummyClassifier** - predicts the training fraud rate for every row. This
  is the "do nothing smart" baseline.
- **Logistic Regression** - linear, interpretable baseline with balanced
  class weights.
- **Random Forest** - non-linear model that can learn interactions, with
  balanced sub-sample weights.
- **HistGradientBoosting** - gradient-boosted trees (optional third model).

{chr(10).join(comparison_lines)}

**Selected model: `{selected_model}`** (chosen by validation PR-AUC, the best
summary of precision/recall for rare events). Best parameters:
`{best_params}`.

The decision threshold was learned from the validation probabilities of
this train-only model; the final deployed model below is the winner refit
on train + validation, which shifts its calibration slightly.

## 4. Decision threshold

Fraud detection is a cost problem, not an accuracy problem. We assume:

- a missed fraud (false negative) costs **10 units** (chargeback, refund,
  investigation, reputational damage);
- a manual review (false positive) costs **1 unit** (analyst time and
  customer friction).

The threshold minimising `10 x FN + 1 x FP` on the validation set is
**{review:.3f}**. The automatic-block threshold is **{block:.3f}**, the
lowest threshold whose validation precision is at least 90%.

| Fraud probability | Risk band | Decision |
| --- | --- | --- |
| < {review:.3f} | LOW | APPROVE |
| {review:.3f} - {block:.3f} | MEDIUM | REVIEW |
| >= {block:.3f} | HIGH | BLOCK |

## 5. Test-set metrics (selected model)

{_metrics_table([(selected_model + " (chosen threshold)", test_metrics),
                 (selected_model + " (default 0.50)", test_metrics_default)])}

The chosen threshold catches {test_metrics['recall']:.1%} of fraud cases
while flagging {test_metrics['predicted_fraud']:,} transactions. The default
0.50 threshold is shown for comparison only.

## 6. Figures

{chr(10).join(f'- `{figure}`' for figure in figures)}

- The confusion matrix shows the cost of each mistake in raw counts.
- The ROC curve measures ranking ability across all thresholds.
- The PR curve is the honest view when fraud is rare: its baseline is the
  fraud rate ({dataset_info['fraud_rate']:.2%}), not 50%.
- The feature-importance chart shows what the selected model relies on.

## 7. False positives vs false negatives

- **False negatives** are fraudulent transactions the model lets through.
  They are the expensive mistake: the bank pays the fraud amount and loses
  customer trust. This is why the threshold is tuned with a 10:1 cost.
- **False positives** are legitimate customers sent to review or blocked.
  They cost analyst time and can annoy customers, but the loss is bounded.
  At the chosen threshold the model makes {test_metrics['false_positives']:,}
  false positives and {test_metrics['false_negatives']:,} false negatives on
  the test set.

Accuracy is reported but is not used for selection: with a
{dataset_info['fraud_rate']:.2%} fraud rate, predicting "legitimate" for
everything already gives {1 - dataset_info['fraud_rate']:.1%} accuracy.

## 8. Limitations and failure cases

- **Stealth fraud.** About a quarter of frauds in this dataset are generated
  with clean signals (few failed attempts, normal hour, normal amount), so
  some will always be missed.
- **Synthetic data.** The labels come from a known model; real fraud is
  adversarial and drifts. Performance here is an upper bound, not a
  production promise.
- **Missing identifiers.** There is no customer, merchant, device or card
  ID, so velocity and account-history features cannot be built.
- **No temporal drift.** The generator is stationary, so the model is not
  tested against changing fraud tactics.
- **Threshold costs are assumptions.** Changing the 10:1 ratio changes the
  operating point; the code exposes the cost as a parameter.

## 9. Reproducibility

```bash
python src/train.py
python src/evaluate.py     # regenerates test metrics and figures from the saved model
```

All randomness is seeded (`random_state=42`), and the split is determined by
`TransactionTime`, so the same data always produces the same test set.
"""
    path.write_text(report, encoding="utf-8")


# ---------------------------------------------------------------------------
# CLI: re-score the saved model on the test set
# ---------------------------------------------------------------------------

def main() -> None:
    model = joblib.load(MODEL_PATH)
    thresholds = json.loads(THRESHOLDS_PATH.read_text(encoding="utf-8"))
    df = load_data(DATA_PATH)
    parts, _ = chronological_split(df)

    X_test = parts["test"][RAW_COLUMNS]
    y_test = parts["test"][TARGET_COLUMN].to_numpy()
    probabilities = model.predict_proba(X_test)[:, 1]

    metrics = compute_metrics(y_test, probabilities, thresholds["review_threshold"])
    print(f"Test rows: {len(y_test):,} | fraud: {int(y_test.sum()):,}")
    for key in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]:
        print(f"{key:>10}: {metrics[key]:.4f}")
    print(f"Confusion matrix: TN={metrics['true_negatives']}, FP={metrics['false_positives']}, "
          f"FN={metrics['false_negatives']}, TP={metrics['true_positives']}")

    REPORTS_DIR.mkdir(exist_ok=True)
    plot_confusion_matrix(y_test, probabilities, thresholds["review_threshold"],
                          REPORTS_DIR / "confusion_matrix.png", "Saved model")
    plot_roc_pr_curves(y_test, probabilities, thresholds["review_threshold"],
                       REPORTS_DIR / "roc_pr_curves.png", "Saved model")

    (REPORTS_DIR / "test_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    print(f"\nUpdated {REPORTS_DIR / 'confusion_matrix.png'}")
    print(f"Updated {REPORTS_DIR / 'roc_pr_curves.png'}")
    print(f"Saved   {REPORTS_DIR / 'test_metrics.json'}")


if __name__ == "__main__":
    main()
