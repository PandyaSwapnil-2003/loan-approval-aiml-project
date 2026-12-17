"""Automated tests for the loan approval ML pipeline and Streamlit UI."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from model_pipeline import (  # noqa: E402
    compute_emi,
    load_or_train_bundle,
    predict_applications,
)


def test_bundle_and_predictions() -> None:
    bundle = load_or_train_bundle()
    assert bundle["dataset_rows"] == 614
    assert bundle["best_model_name"] in bundle["models"]

    pipeline = bundle["models"][bundle["best_model_name"]]
    samples = pd.DataFrame(
        [
            {
                "Gender": "Male",
                "Married": "Yes",
                "Dependents": "1",
                "Education": "Graduate",
                "Self_Employed": "No",
                "ApplicantIncome": 7000,
                "CoapplicantIncome": 2000,
                "LoanAmount": 130,
                "Loan_Amount_Term": 360,
                "Credit_History": 1.0,
                "Property_Area": "Semiurban",
            },
            {
                "Gender": "Male",
                "Married": "Yes",
                "Dependents": "3+",
                "Education": "Not Graduate",
                "Self_Employed": "No",
                "ApplicantIncome": 2500,
                "CoapplicantIncome": 0,
                "LoanAmount": 250,
                "Loan_Amount_Term": 360,
                "Credit_History": 0.0,
                "Property_Area": "Rural",
            },
            {
                # Missing optional fields should be imputed without crashing
                "Gender": None,
                "Married": None,
                "Dependents": None,
                "Education": "Graduate",
                "Self_Employed": None,
                "ApplicantIncome": 5000,
                "CoapplicantIncome": 0,
                "LoanAmount": None,
                "Loan_Amount_Term": None,
                "Credit_History": 1.0,
                "Property_Area": "Urban",
            },
        ]
    )
    preds = predict_applications(pipeline, samples, threshold=0.5)
    assert list(preds["Predicted_Status"])[:2] == ["Approved", "Rejected"]
    assert preds["Approval_Probability"].between(0.0, 1.0).all()


def test_compute_emi() -> None:
    emi = compute_emi(120, 360, annual_rate_pct=8.5)
    assert 900 < emi < 950


def test_streamlit_app() -> None:
    at = AppTest.from_file(str(APP_DIR / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception, f"Unexpected exception on load: {at.exception}"
    assert len(at.tabs) == 3

    # Trigger High-Risk preset button in sidebar and verify rerun succeeds
    high_risk_btn = [b for b in at.sidebar.button if "High-Risk" in b.label][0]
    high_risk_btn.click().run()
    assert not at.exception, f"Unexpected exception on preset click: {at.exception}"


if __name__ == "__main__":
    test_bundle_and_predictions()
    test_compute_emi()
    test_streamlit_app()
    print("All tests passed.")
