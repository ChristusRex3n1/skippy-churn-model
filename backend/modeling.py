from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class TrainingError(ValueError):
    pass


def _split_features_by_type(df: pd.DataFrame, features: List[str]) -> Tuple[List[str], List[str]]:
    numeric_cols: List[str] = []
    categorical_cols: List[str] = []
    for col in features:
        if pd.api.types.is_numeric_dtype(df[col]):
            numeric_cols.append(col)
        else:
            categorical_cols.append(col)
    return numeric_cols, categorical_cols


def train_logistic_regression(
    df: pd.DataFrame,
    target: str,
    features: List[str],
    test_size: float = 0.2,
    random_state: int = 42,
    class_weight: str | None = "balanced",
    max_iter: int = 300,
) -> Dict:
    if not features:
        raise TrainingError("Select at least one feature column.")
    if target not in df.columns:
        raise TrainingError(f"Target column '{target}' not found.")
    if target in features:
        raise TrainingError("Target column cannot also be a feature.")
    missing_features = [col for col in features if col not in df.columns]
    if missing_features:
        raise TrainingError(f"Feature columns not found: {', '.join(missing_features)}")

    # Drop rows where target is missing.
    df = df.dropna(subset=[target])

    y = df[target]
    if y.nunique() != 2:
        raise TrainingError("Target must be binary for logistic regression.")
    try:
        y = y.astype(float)
    except Exception as exc:
        raise TrainingError("Target column must be convertible to 0/1 values.") from exc
    unique_vals = set(np.unique(y))
    if not unique_vals.issubset({0.0, 1.0}):
        raise TrainingError("Target column must contain only 0 and 1 values.")

    X = df[features]
    numeric_cols, categorical_cols = _split_features_by_type(X, features)

    # Preprocessing pipelines for numeric and categorical inputs.
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                LogisticRegression(
                    max_iter=max_iter,
                    class_weight=class_weight,
                    solver="lbfgs",
                ),
            ),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="binary", zero_division=0
    )
    auc = roc_auc_score(y_test, y_proba)
    accuracy = accuracy_score(y_test, y_pred)

    # Map coefficients back to human-friendly feature names.
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]
    feature_names = preprocessor.get_feature_names_out()
    coefs = classifier.coef_[0]

    # Attempt to derive p-values using statsmodels on the preprocessed design matrix.
    p_values: List[float | None] = [None] * len(feature_names)
    r_values: List[float | None] = [None] * len(feature_names)
    try:
        X_design = preprocessor.transform(X)
        if hasattr(X_design, "toarray"):
            X_design = X_design.toarray()
        X_design = np.asarray(X_design, dtype=float)
        y_vector = y.to_numpy().astype(float)
        X_const = sm.add_constant(X_design, prepend=False)
        sm_logit = sm.Logit(y_vector, X_const)
        sm_result = sm_logit.fit(disp=False, maxiter=200)
        p_raw = sm_result.pvalues
        # Drop the constant term at the end.
        p_values = [float(val) if np.isfinite(val) else None for val in p_raw[:-1]]
        # Correlation (Pearson with binary target is point-biserial).
        for idx in range(X_design.shape[1]):
            col = X_design[:, idx]
            if np.std(col) == 0:
                r_values[idx] = None
                continue
            r = np.corrcoef(col, y_vector)[0, 1]
            r_values[idx] = float(r) if np.isfinite(r) else None
    except Exception:
        # Leave p_values and r_values as None where computation fails.
        pass

    ranked_features = sorted(
        [
            {
                "feature": _humanize_feature_name(fname),
                "raw_feature": fname,
                "coefficient": float(coef),
                "p_value": p_values[idx] if idx < len(p_values) else None,
                "r_value": r_values[idx] if idx < len(r_values) else None,
                "interpretation": _interpretation(fname, coef),
            }
            for idx, (fname, coef) in enumerate(zip(feature_names, coefs))
        ],
        key=lambda row: abs(row["coefficient"]),
        reverse=True,
    )

    return {
        "metrics": {
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "roc_auc": float(auc),
        },
        "feature_importance": ranked_features[:25],
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "probabilities": [
            {
                "probability": float(p),
                "actual": int(a),
                "set": "test",
                "index": idx,
            }
            for idx, (p, a) in enumerate(zip(y_proba, y_test))
        ][:500],
    }


def _humanize_feature_name(name: str) -> str:
    if name.startswith("num__"):
        return name.split("__", 1)[1]
    if name.startswith("cat__"):
        suffix = name.split("__", 1)[1]
        if "_" in suffix:
            base, level = suffix.split("_", 1)
            return f"{base} = {level}"
        return suffix
    return name


def _interpretation(name: str, coef: float) -> str:
    direction = "reduces churn odds" if coef < 0 else "increases churn odds"
    if name.startswith("num__"):
        base = name.split("__", 1)[1]
        return f"Higher {base} {direction}."
    if name.startswith("cat__"):
        suffix = name.split("__", 1)[1]
        if "_" in suffix:
            base, level = suffix.split("_", 1)
            return f"{base} = {level} {direction}."
    return f"{name} {direction}."
