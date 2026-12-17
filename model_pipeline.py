"""Training, evaluation, and inference utilities for the Loan Approval model."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "loan_data.csv"
ARTIFACT_PATH = BASE_DIR / "loan_model_bundle.joblib"

RAW_CATEGORICAL_COLS = [
    "Gender",
    "Married",
    "Dependents",
    "Education",
    "Self_Employed",
    "Property_Area",
]

RAW_NUMERIC_COLS = [
    "ApplicantIncome",
    "CoapplicantIncome",
    "LoanAmount",
    "Loan_Amount_Term",
    "Credit_History",
]

ENGINEERED_NUMERIC_COLS = [
    "TotalIncome",
    "LogTotalIncome",
    "LogLoanAmount",
    "MonthlyLoanRatio",
]

ALL_NUMERIC_COLS = RAW_NUMERIC_COLS + ENGINEERED_NUMERIC_COLS
REQUIRED_INPUT_COLS = RAW_CATEGORICAL_COLS + RAW_NUMERIC_COLS


@dataclass(frozen=True)
class ModelMetrics:
    """Evaluation summary for a trained classifier."""

    name: str
    cv_accuracy_mean: float
    cv_accuracy_std: float
    cv_roc_auc_mean: float
    test_accuracy: float
    test_precision: float
    test_recall: float
    test_f1: float
    test_roc_auc: float
    confusion_matrix: list[list[int]]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create stateless financial ratio features from raw loan application columns."""
    out = df.copy()

    for col in RAW_NUMERIC_COLS:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
        else:
            out[col] = np.nan

    for col in RAW_CATEGORICAL_COLS:
        if col in out.columns:
            out[col] = out[col].replace({"": np.nan, "nan": np.nan, "None": np.nan})
        else:
            out[col] = np.nan

    app_inc = out["ApplicantIncome"].fillna(0.0).clip(lower=0.0)
    coapp_inc = out["CoapplicantIncome"].fillna(0.0).clip(lower=0.0)
    total_income = app_inc + coapp_inc
    # Preserve NaN when both incomes were missing
    both_missing = out["ApplicantIncome"].isna() & out["CoapplicantIncome"].isna()
    total_income = total_income.where(~both_missing, np.nan)

    loan_amt = out["LoanAmount"].clip(lower=0.0)
    term = out["Loan_Amount_Term"].replace(0, np.nan)

    out["TotalIncome"] = total_income
    out["LogTotalIncome"] = np.log1p(total_income)
    out["LogLoanAmount"] = np.log1p(loan_amt)

    monthly_installment_proxy = (loan_amt * 1000.0) / term
    out["MonthlyLoanRatio"] = monthly_installment_proxy / total_income.replace(0, np.nan)
    return out[RAW_CATEGORICAL_COLS + ALL_NUMERIC_COLS]


def build_preprocessor() -> ColumnTransformer:
    """Build preprocessing pipeline for numeric and categorical loan features."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, ALL_NUMERIC_COLS),
            ("cat", categorical_transformer, RAW_CATEGORICAL_COLS),
        ]
    )


def get_candidate_estimators() -> dict[str, Any]:
    """Return candidate scikit-learn estimators to compare and expose in the UI."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=6,
            min_samples_leaf=4,
            random_state=42,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=120,
            learning_rate=0.05,
            max_depth=3,
            random_state=42,
        ),
    }


def extract_feature_importance(pipeline: Pipeline) -> pd.DataFrame:
    """Extract normalized feature importance or coefficient magnitude from a fitted pipeline."""
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    feature_names = preprocessor.get_feature_names_out()
    clean_names = [
        name.replace("num__", "").replace("cat__", "") for name in feature_names
    ]

    if hasattr(classifier, "feature_importances_"):
        raw_scores = np.asarray(classifier.feature_importances_, dtype=float)
        direction = np.ones_like(raw_scores)
    elif hasattr(classifier, "coef_"):
        coefs = np.asarray(classifier.coef_[0], dtype=float)
        raw_scores = np.abs(coefs)
        direction = np.sign(coefs)
    else:
        raw_scores = np.zeros(len(clean_names), dtype=float)
        direction = np.zeros(len(clean_names), dtype=float)

    total = raw_scores.sum()
    norm_scores = raw_scores / total if total > 0 else raw_scores

    df_imp = pd.DataFrame(
        {
            "feature": clean_names,
            "importance": norm_scores,
            "direction": direction,
        }
    ).sort_values("importance", ascending=False, ignore_index=True)
    return df_imp


def train_and_evaluate(
    data_path: Path = DATA_PATH,
    artifact_path: Path = ARTIFACT_PATH,
) -> dict[str, Any]:
    """Train candidate models on loan_data.csv, evaluate them, and save the bundle."""
    raw_df = pd.read_csv(data_path)
    if "Loan_Status" not in raw_df.columns:
        raise ValueError("Dataset must contain a 'Loan_Status' target column.")

    y = (raw_df["Loan_Status"].astype(str).str.strip().str.upper() == "Y").astype(int)
    X = engineer_features(raw_df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    trained_models: dict[str, Pipeline] = {}
    metrics_list: list[dict[str, Any]] = []
    feature_importances: dict[str, list[dict[str, Any]]] = {}

    for name, estimator in get_candidate_estimators().items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", estimator),
            ]
        )

        cv_acc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy")
        cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")

        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]

        metrics = ModelMetrics(
            name=name,
            cv_accuracy_mean=float(cv_acc.mean()),
            cv_accuracy_std=float(cv_acc.std()),
            cv_roc_auc_mean=float(cv_auc.mean()),
            test_accuracy=float(accuracy_score(y_test, y_pred)),
            test_precision=float(precision_score(y_test, y_pred, zero_division=0)),
            test_recall=float(recall_score(y_test, y_pred, zero_division=0)),
            test_f1=float(f1_score(y_test, y_pred, zero_division=0)),
            test_roc_auc=float(roc_auc_score(y_test, y_prob)),
            confusion_matrix=confusion_matrix(y_test, y_pred).tolist(),
        )
        metrics_list.append(metrics.__dict__)

        # Refit on full dataset for production inference
        full_pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", estimator),
            ]
        )
        full_pipe.fit(X, y)
        trained_models[name] = full_pipe
        feature_importances[name] = extract_feature_importance(full_pipe).to_dict(
            orient="records"
        )

    best_model = max(
        metrics_list,
        key=lambda m: (m["cv_roc_auc_mean"], m["cv_accuracy_mean"]),
    )["name"]

    bundle = {
        "models": trained_models,
        "metrics": metrics_list,
        "best_model_name": best_model,
        "feature_importances": feature_importances,
        "dataset_rows": int(len(raw_df)),
        "approval_rate": float(y.mean()),
    }
    joblib.dump(bundle, artifact_path)
    return bundle


def load_or_train_bundle(
    data_path: Path = DATA_PATH,
    artifact_path: Path = ARTIFACT_PATH,
) -> dict[str, Any]:
    """Load the saved model bundle from disk, or train it if missing."""
    if artifact_path.exists():
        return joblib.load(artifact_path)
    return train_and_evaluate(data_path=data_path, artifact_path=artifact_path)


def predict_applications(
    pipeline: Pipeline,
    applications_df: pd.DataFrame,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Run inference on one or more loan application rows."""
    features = engineer_features(applications_df)
    probs = pipeline.predict_proba(features)[:, 1]
    decisions = np.where(probs >= threshold, "Approved", "Rejected")

    result = applications_df.copy()
    result["Approval_Probability"] = np.round(probs, 4)
    result["Predicted_Status"] = decisions
    return result


def compute_emi(loan_amount_k: float, term_months: float, annual_rate_pct: float = 8.5) -> float:
    """Calculate estimated monthly EMI (in currency units matching ApplicantIncome)."""
    principal = max(float(loan_amount_k), 0.0) * 1000.0
    months = max(int(term_months), 1)
    monthly_rate = (annual_rate_pct / 100.0) / 12.0
    if monthly_rate == 0:
        return principal / months
    factor = (1.0 + monthly_rate) ** months
    return principal * monthly_rate * factor / (factor - 1.0)


if __name__ == "__main__":
    bundle = train_and_evaluate()
    print(f"Trained {len(bundle['models'])} models on {bundle['dataset_rows']} rows.")
    print(f"Best model: {bundle['best_model_name']}")
    for m in bundle["metrics"]:
        print(
            f"- {m['name']}: CV Acc={m['cv_accuracy_mean']:.3f}, "
            f"CV AUC={m['cv_roc_auc_mean']:.3f}, "
            f"Test Acc={m['test_accuracy']:.3f}, Test F1={m['test_f1']:.3f}"
        )
