"""Reusable, leakage-safe preprocessing pipeline.

The golden rule
---------------
Preprocessing is **fitted on the training data only**. The pipeline below is
a scikit-learn ``Pipeline``: when we call ``fit`` on the training set, the
imputers, the scaler and the encoder learn their statistics from the
training rows only. Calling ``predict`` on validation/test rows reuses those
learned statistics. This is how we avoid data leakage.

The pipeline has three steps:

1. ``features``  -> add derived columns (see ``src/features.py``)
2. ``preprocessing`` -> impute missing values, scale numbers, one-hot encode
3. ``classifier`` -> the machine-learning model

Because everything is one object, saving it with joblib saves the exact
same cleaning steps that the API will use.
"""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.features import add_features, CATEGORICAL_FEATURES, NUMERIC_FEATURES


def build_preprocessor() -> ColumnTransformer:
    """Create the column-wise cleaning and encoding steps.

    - Numeric columns: fill missing values with the median, then scale.
    - Categorical columns: fill missing values with "Unknown", then one-hot
      encode. ``handle_unknown="ignore"`` means an unseen category at
      prediction time becomes an all-zero block instead of an error.
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",  # drop anything we did not explicitly ask for
    )


def build_model_pipeline(classifier) -> Pipeline:
    """Combine feature engineering + preprocessing + a classifier."""
    return Pipeline(
        steps=[
            # FunctionTransformer simply applies our function to the incoming
            # DataFrame. validate=False lets a DataFrame pass through as-is.
            ("features", FunctionTransformer(add_features, validate=False)),
            ("preprocessing", build_preprocessor()),
            ("classifier", classifier),
        ]
    )
