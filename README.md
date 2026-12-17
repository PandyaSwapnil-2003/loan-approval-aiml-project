# Loan Approval Prediction App

A Streamlit web application and scikit-learn ML pipeline trained on the 614-row `loan_data.csv` dataset.

## Files

- `loan_data.csv` — Historical loan application dataset (614 rows).
- `model_pipeline.py` — Preprocessing, feature engineering, model training/evaluation (Logistic Regression, Random Forest, Gradient Boosting), and inference utilities.
- `app.py` — Streamlit UI with single-application prediction, batch CSV scoring, and model/dataset analytics.
- `requirements.txt` — Python dependencies.

## Setup & Run

```powershell
cd loan_approval_app
pip install -r requirements.txt
python model_pipeline.py
streamlit run app.py
```
