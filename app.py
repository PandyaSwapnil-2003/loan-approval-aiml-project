"""Streamlit UI for the Loan Approval Prediction model."""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from model_pipeline import (
    ARTIFACT_PATH,
    DATA_PATH,
    compute_emi,
    load_or_train_bundle,
    predict_applications,
    train_and_evaluate,
)

st.set_page_config(
    page_title="Loan Approval Predictor",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .decision-card {
        padding: 1.25rem 1.5rem;
        border-radius: 0.75rem;
        margin-bottom: 1rem;
        border-left: 6px solid;
    }
    .decision-approved {
        background-color: rgba(16, 185, 129, 0.12);
        border-left-color: #10b981;
    }
    .decision-rejected {
        background-color: rgba(239, 68, 68, 0.12);
        border-left-color: #ef4444;
    }
    .decision-title {
        font-size: 1.5rem;
        font-weight: 700;
        margin: 0 0 0.25rem 0;
    }
    .decision-subtitle {
        font-size: 0.95rem;
        opacity: 0.85;
        margin: 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

PRESETS = {
    "Strong Profile": {
        "Gender": "Male",
        "Married": "Yes",
        "Dependents": "1",
        "Education": "Graduate",
        "Self_Employed": "No",
        "ApplicantIncome": 6500,
        "CoapplicantIncome": 2200,
        "LoanAmount": 140,
        "Loan_Amount_Term": 360,
        "Credit_History": 1.0,
        "Property_Area": "Semiurban",
    },
    "Borderline Profile": {
        "Gender": "Female",
        "Married": "No",
        "Dependents": "2",
        "Education": "Not Graduate",
        "Self_Employed": "Yes",
        "ApplicantIncome": 2800,
        "CoapplicantIncome": 0,
        "LoanAmount": 160,
        "Loan_Amount_Term": 360,
        "Credit_History": 1.0,
        "Property_Area": "Rural",
    },
    "High-Risk Profile": {
        "Gender": "Male",
        "Married": "Yes",
        "Dependents": "3+",
        "Education": "Not Graduate",
        "Self_Employed": "No",
        "ApplicantIncome": 3000,
        "CoapplicantIncome": 1500,
        "LoanAmount": 210,
        "Loan_Amount_Term": 360,
        "Credit_History": 0.0,
        "Property_Area": "Urban",
    },
}


@st.cache_resource
def get_bundle() -> dict:
    return load_or_train_bundle(DATA_PATH, ARTIFACT_PATH)


@st.cache_data
def get_dataset() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


def init_form_state() -> None:
    defaults = PRESETS["Strong Profile"]
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def apply_preset(preset_name: str) -> None:
    for key, value in PRESETS[preset_name].items():
        st.session_state[key] = value


def risk_tier(prob: float) -> str:
    if prob >= 0.75:
        return "Low Risk"
    if prob >= 0.45:
        return "Moderate Risk"
    return "High Risk"


def build_underwriting_notes(row: dict, prob: float, emi: float, total_income: float) -> list[str]:
    notes: list[str] = []
    if float(row["Credit_History"]) == 1.0:
        notes.append("Credit history meets lending guidelines (historically ~80% approval rate in dataset).")
    else:
        notes.append("Credit history indicates past default/delinquency (historically <10% approval rate in dataset).")

    if total_income > 0:
        emi_ratio = (emi / total_income) * 100.0
        if emi_ratio <= 30:
            notes.append(f"Healthy estimated EMI burden ({emi_ratio:.1f}% of monthly household income).")
        elif emi_ratio <= 45:
            notes.append(f"Moderate estimated EMI burden ({emi_ratio:.1f}% of monthly household income).")
        else:
            notes.append(f"High estimated EMI burden ({emi_ratio:.1f}% of monthly household income).")
    else:
        notes.append("Total household income is zero; repayment capacity cannot be verified.")

    if row["Property_Area"] == "Semiurban":
        notes.append("Semiurban property location is associated with the highest historical approval rate.")
    elif row["Property_Area"] == "Rural":
        notes.append("Rural property location has slightly lower historical approval rates than Semiurban.")
    else:
        notes.append("Urban property location shows moderate historical approval rates.")

    if prob >= 0.75:
        notes.append("Overall model confidence is strong for approval.")
    elif prob <= 0.30:
        notes.append("Overall model confidence strongly favors rejection.")
    else:
        notes.append("Application falls in a borderline probability band; manual review is recommended.")
    return notes


def render_sidebar(bundle: dict) -> tuple[str, float, float]:
    st.sidebar.header("Model & Policy Controls")
    model_names = list(bundle["models"].keys())
    default_idx = (
        model_names.index(bundle["best_model_name"])
        if bundle["best_model_name"] in model_names
        else 0
    )
    selected_model = st.sidebar.selectbox(
        "Active Classifier",
        options=model_names,
        index=default_idx,
        help="Defaults to the top model by 5-fold cross-validated ROC-AUC.",
    )

    threshold = st.sidebar.slider(
        "Approval Probability Threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.05,
        help="Applications with predicted approval probability >= threshold are approved.",
    )

    annual_rate = st.sidebar.slider(
        "Reference Interest Rate (% p.a.)",
        min_value=5.0,
        max_value=18.0,
        value=8.5,
        step=0.25,
        help="Used only to calculate the estimated monthly EMI indicator.",
    )

    st.sidebar.divider()
    st.sidebar.subheader("Quick Test Scenarios")
    for preset_name in PRESETS:
        if st.sidebar.button(f"Load {preset_name}", width="stretch"):
            apply_preset(preset_name)
            st.rerun()

    st.sidebar.divider()
    if st.sidebar.button("Retrain Models on Dataset", width="stretch"):
        with st.spinner("Retraining models..."):
            train_and_evaluate(DATA_PATH, ARTIFACT_PATH)
        st.cache_resource.clear()
        st.cache_data.clear()
        st.success("Models retrained and saved.")
        st.rerun()

    return selected_model, threshold, annual_rate


def render_prediction_tab(bundle: dict, selected_model: str, threshold: float, annual_rate: float) -> None:
    st.subheader("Applicant Assessment")
    col_form, col_result = st.columns([1.15, 1.0], gap="large")

    with col_form:
        with st.form("loan_application_form"):
            st.markdown("#### Personal & Demographic Details")
            c1, c2, c3 = st.columns(3)
            with c1:
                gender = st.selectbox("Gender", ["Male", "Female"], key="Gender")
                education = st.selectbox("Education", ["Graduate", "Not Graduate"], key="Education")
            with c2:
                married = st.selectbox("Married", ["Yes", "No"], key="Married")
                self_employed = st.selectbox("Self Employed", ["No", "Yes"], key="Self_Employed")
            with c3:
                dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"], key="Dependents")
                property_area = st.selectbox(
                    "Property Area", ["Urban", "Semiurban", "Rural"], key="Property_Area"
                )

            st.markdown("#### Financial & Credit Details")
            f1, f2 = st.columns(2)
            with f1:
                applicant_income = st.number_input(
                    "Applicant Monthly Income",
                    min_value=0,
                    max_value=200000,
                    step=250,
                    key="ApplicantIncome",
                )
                loan_amount = st.number_input(
                    "Loan Amount (in thousands)",
                    min_value=1,
                    max_value=2000,
                    step=5,
                    key="LoanAmount",
                    help="Dataset stores LoanAmount in thousands (e.g., 140 = 140,000).",
                )
                credit_history = st.selectbox(
                    "Credit History",
                    options=[1.0, 0.0],
                    format_func=lambda v: "1.0 — Good (Meets Guidelines)"
                    if v == 1.0
                    else "0.0 — Poor / Past Default",
                    key="Credit_History",
                )
            with f2:
                coapplicant_income = st.number_input(
                    "Coapplicant Monthly Income",
                    min_value=0,
                    max_value=200000,
                    step=250,
                    key="CoapplicantIncome",
                )
                term_options = [360, 300, 240, 180, 120, 84, 60, 36, 12]
                if st.session_state["Loan_Amount_Term"] not in term_options:
                    term_options.append(int(st.session_state["Loan_Amount_Term"]))
                    term_options.sort(reverse=True)
                loan_term = st.selectbox(
                    "Loan Term (months)",
                    options=term_options,
                    key="Loan_Amount_Term",
                )

            st.form_submit_button("Predict Loan Approval", type="primary", width="stretch")

    payload = {
        "Gender": gender,
        "Married": married,
        "Dependents": dependents,
        "Education": education,
        "Self_Employed": self_employed,
        "ApplicantIncome": float(applicant_income),
        "CoapplicantIncome": float(coapplicant_income),
        "LoanAmount": float(loan_amount),
        "Loan_Amount_Term": float(loan_term),
        "Credit_History": float(credit_history),
        "Property_Area": property_area,
    }

    pipeline = bundle["models"][selected_model]
    pred_df = predict_applications(pipeline, pd.DataFrame([payload]), threshold=threshold)
    prob = float(pred_df.loc[0, "Approval_Probability"])
    decision = str(pred_df.loc[0, "Predicted_Status"])

    total_income = float(applicant_income) + float(coapplicant_income)
    requested_principal = float(loan_amount) * 1000.0
    emi = compute_emi(loan_amount, loan_term, annual_rate_pct=annual_rate)
    emi_ratio = (emi / total_income * 100.0) if total_income > 0 else np.nan
    loan_to_annual = (requested_principal / (total_income * 12.0)) if total_income > 0 else np.nan

    with col_result:
        st.markdown("#### Prediction Result")
        card_cls = "decision-approved" if decision == "Approved" else "decision-rejected"
        icon = "✅" if decision == "Approved" else "❌"
        st.markdown(
            f"""
            <div class="decision-card {card_cls}">
                <p class="decision-title">{icon} Loan {decision}</p>
                <p class="decision-subtitle">
                    Model: <strong>{selected_model}</strong> &nbsp;|&nbsp;
                    Approval Probability: <strong>{prob * 100:.1f}%</strong> &nbsp;|&nbsp;
                    Tier: <strong>{risk_tier(prob)}</strong>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(min(max(prob, 0.0), 1.0), text=f"Approval Score: {prob * 100:.1f}% (Threshold: {threshold * 100:.0f}%)")

        m1, m2, m3 = st.columns(3)
        m1.metric("Total Monthly Income", f"{total_income:,.0f}")
        m2.metric("Loan Principal", f"{requested_principal:,.0f}")
        m3.metric("Est. Monthly EMI", f"{emi:,.0f}")

        m4, m5, m6 = st.columns(3)
        m4.metric("EMI / Income", f"{emi_ratio:.1f}%" if not np.isnan(emi_ratio) else "N/A")
        m5.metric("Loan / Annual Income", f"{loan_to_annual:.2f}x" if not np.isnan(loan_to_annual) else "N/A")
        m6.metric("Term", f"{int(loan_term)} mo ({loan_term / 12:.1f} yr)")

        st.markdown("#### Underwriting Factors")
        for note in build_underwriting_notes(payload, prob, emi, total_income):
            st.markdown(f"- {note}")

        # Show cross-model consensus for transparency
        with st.expander("Compare All Trained Models on This Applicant"):
            comp_rows = []
            for m_name, m_pipe in bundle["models"].items():
                m_pred = predict_applications(m_pipe, pd.DataFrame([payload]), threshold=threshold)
                comp_rows.append(
                    {
                        "Model": m_name,
                        "Approval Probability": f"{float(m_pred.loc[0, 'Approval_Probability']) * 100:.1f}%",
                        "Decision": str(m_pred.loc[0, "Predicted_Status"]),
                    }
                )
            st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)


def render_batch_tab(bundle: dict, selected_model: str, threshold: float, raw_df: pd.DataFrame) -> None:
    st.subheader("Batch CSV Loan Scoring")
    st.write(
        "Upload a CSV file containing loan applications (matching the training schema, with or without `Loan_ID` and `Loan_Status`)."
    )

    sample_cols = [c for c in raw_df.columns if c != "Loan_Status"]
    sample_csv = raw_df[sample_cols].head(10).to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Sample Input CSV (10 rows)",
        data=sample_csv,
        file_name="sample_loan_applications.csv",
        mime="text/csv",
    )

    uploaded_file = st.file_uploader("Upload Loan Applications CSV", type=["csv"])
    if uploaded_file is None:
        st.info("Upload a CSV file above to generate batch predictions.")
        return

    try:
        batch_df = pd.read_csv(uploaded_file)
    except Exception as exc:
        st.error(f"Could not read CSV file: {exc}")
        return

    if batch_df.empty:
        st.warning("The uploaded CSV has no rows.")
        return

    pipeline = bundle["models"][selected_model]
    scored_df = predict_applications(pipeline, batch_df, threshold=threshold)

    total = len(scored_df)
    approved_count = int((scored_df["Predicted_Status"] == "Approved").sum())
    rejected_count = total - approved_count
    avg_prob = float(scored_df["Approval_Probability"].mean())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Applications", total)
    c2.metric("Predicted Approved", approved_count)
    c3.metric("Predicted Rejected", rejected_count)
    c4.metric("Avg Approval Prob.", f"{avg_prob * 100:.1f}%")

    st.dataframe(scored_df, width="stretch")

    output_csv = scored_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Scored Predictions CSV",
        data=output_csv,
        file_name="loan_predictions.csv",
        mime="text/csv",
        type="primary",
    )


def render_insights_tab(bundle: dict, selected_model: str, raw_df: pd.DataFrame) -> None:
    st.subheader("Model Evaluation & Dataset Analytics")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Training Dataset Rows", bundle["dataset_rows"])
    c2.metric("Historical Approval Rate", f"{bundle['approval_rate'] * 100:.1f}%")
    c3.metric("Recommended Model", bundle["best_model_name"])
    c4.metric("Missing Value Cells", int(raw_df.isna().sum().sum()))

    st.markdown("#### Classifier Benchmark (Stratified 5-Fold CV & 20% Holdout Test)")
    metrics_df = pd.DataFrame(bundle["metrics"]).copy()
    display_metrics = pd.DataFrame(
        {
            "Model": metrics_df["name"],
            "CV Accuracy": metrics_df["cv_accuracy_mean"].map(lambda v: f"{v * 100:.1f}%"),
            "CV ROC-AUC": metrics_df["cv_roc_auc_mean"].map(lambda v: f"{v:.3f}"),
            "Test Accuracy": metrics_df["test_accuracy"].map(lambda v: f"{v * 100:.1f}%"),
            "Test Precision": metrics_df["test_precision"].map(lambda v: f"{v:.3f}"),
            "Test Recall": metrics_df["test_recall"].map(lambda v: f"{v:.3f}"),
            "Test F1": metrics_df["test_f1"].map(lambda v: f"{v:.3f}"),
            "Test ROC-AUC": metrics_df["test_roc_auc"].map(lambda v: f"{v:.3f}"),
        }
    )
    st.dataframe(display_metrics, width="stretch", hide_index=True)

    col_imp, col_cm = st.columns([1.3, 0.9], gap="large")

    with col_imp:
        st.markdown(f"#### Top Feature Importances ({selected_model})")
        imp_df = pd.DataFrame(bundle["feature_importances"][selected_model]).head(12)
        imp_chart = (
            alt.Chart(imp_df)
            .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
            .encode(
                x=alt.X("importance:Q", title="Normalized Importance", axis=alt.Axis(format="%")),
                y=alt.Y("feature:N", sort="-x", title="Feature"),
                color=alt.condition(
                    alt.datum.direction < 0,
                    alt.value("#ef4444"),
                    alt.value("#2563eb"),
                ),
                tooltip=[
                    alt.Tooltip("feature:N", title="Feature"),
                    alt.Tooltip("importance:Q", title="Importance", format=".1%"),
                ],
            )
            .properties(height=340)
        )
        st.altair_chart(imp_chart, width="stretch")

    with col_cm:
        st.markdown(f"#### Holdout Confusion Matrix ({selected_model})")
        selected_metrics = next(m for m in bundle["metrics"] if m["name"] == selected_model)
        cm = selected_metrics["confusion_matrix"]
        cm_df = pd.DataFrame(
            [
                {"Actual": "Rejected (N)", "Predicted": "Rejected (N)", "Count": cm[0][0]},
                {"Actual": "Rejected (N)", "Predicted": "Approved (Y)", "Count": cm[0][1]},
                {"Actual": "Approved (Y)", "Predicted": "Rejected (N)", "Count": cm[1][0]},
                {"Actual": "Approved (Y)", "Predicted": "Approved (Y)", "Count": cm[1][1]},
            ]
        )
        cm_chart = (
            alt.Chart(cm_df)
            .mark_rect()
            .encode(
                x=alt.X("Predicted:N", title="Predicted"),
                y=alt.Y("Actual:N", title="Actual"),
                color=alt.Color("Count:Q", scale=alt.Scale(scheme="blues"), legend=None),
                tooltip=["Actual", "Predicted", "Count"],
            )
            .properties(height=280)
        )
        cm_text = cm_chart.mark_text(baseline="middle", fontSize=18, fontWeight="bold").encode(
            text="Count:Q",
            color=alt.condition(alt.datum.Count > 35, alt.value("white"), alt.value("black")),
        )
        st.altair_chart(cm_chart + cm_text, width="stretch")

    st.divider()
    st.markdown("#### Historical Dataset Patterns")
    eda_df = raw_df.copy()
    eda_df["Approved"] = (eda_df["Loan_Status"] == "Y").astype(int)
    eda_df["Credit_Label"] = eda_df["Credit_History"].map(
        {1.0: "Good (1.0)", 0.0: "Poor (0.0)"}
    ).fillna("Missing")

    ch1, ch2 = st.columns(2, gap="large")
    with ch1:
        credit_stats = (
            eda_df.groupby("Credit_Label", as_index=False)
            .agg(Approval_Rate=("Approved", "mean"), Count=("Approved", "count"))
        )
        c_chart = (
            alt.Chart(credit_stats)
            .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
            .encode(
                x=alt.X("Credit_Label:N", title="Credit History"),
                y=alt.Y("Approval_Rate:Q", title="Approval Rate", axis=alt.Axis(format="%")),
                color=alt.Color("Credit_Label:N", legend=None),
                tooltip=[
                    "Credit_Label",
                    alt.Tooltip("Approval_Rate:Q", format=".1%"),
                    "Count",
                ],
            )
            .properties(title="Approval Rate by Credit History", height=280)
        )
        st.altair_chart(c_chart, width="stretch")

    with ch2:
        area_stats = (
            eda_df.groupby(["Property_Area", "Education"], as_index=False)
            .agg(Approval_Rate=("Approved", "mean"), Count=("Approved", "count"))
        )
        a_chart = (
            alt.Chart(area_stats)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("Property_Area:N", title="Property Area"),
                xOffset="Education:N",
                y=alt.Y("Approval_Rate:Q", title="Approval Rate", axis=alt.Axis(format="%")),
                color=alt.Color("Education:N", title="Education"),
                tooltip=[
                    "Property_Area",
                    "Education",
                    alt.Tooltip("Approval_Rate:Q", format=".1%"),
                    "Count",
                ],
            )
            .properties(title="Approval Rate by Property Area & Education", height=280)
        )
        st.altair_chart(a_chart, width="stretch")

    scatter_df = eda_df.dropna(subset=["ApplicantIncome", "LoanAmount"]).copy()
    scatter_df["TotalIncome"] = scatter_df["ApplicantIncome"].fillna(0) + scatter_df["CoapplicantIncome"].fillna(0)
    scatter_chart = (
        alt.Chart(scatter_df[scatter_df["TotalIncome"] <= 25000])
        .mark_circle(size=55, opacity=0.7)
        .encode(
            x=alt.X("TotalIncome:Q", title="Total Monthly Income (capped at 25,000 for readability)"),
            y=alt.Y("LoanAmount:Q", title="Loan Amount (thousands)"),
            color=alt.Color(
                "Loan_Status:N",
                scale=alt.Scale(domain=["Y", "N"], range=["#10b981", "#ef4444"]),
                title="Loan Status",
            ),
            tooltip=["Loan_ID", "TotalIncome", "LoanAmount", "Credit_Label", "Property_Area", "Loan_Status"],
        )
        .properties(title="Total Income vs. Loan Amount by Historical Outcome", height=320)
        .interactive()
    )
    st.altair_chart(scatter_chart, width="stretch")


def main() -> None:
    init_form_state()
    bundle = get_bundle()
    raw_df = get_dataset()

    st.title("🏦 Loan Approval Prediction")
    st.caption(
        "Interactive machine-learning underwriting assistant trained on 614 historical loan applications."
    )

    selected_model, threshold, annual_rate = render_sidebar(bundle)

    tab_predict, tab_batch, tab_insights = st.tabs(
        ["Single Application", "Batch CSV Scoring", "Model & Data Insights"]
    )

    with tab_predict:
        render_prediction_tab(bundle, selected_model, threshold, annual_rate)

    with tab_batch:
        render_batch_tab(bundle, selected_model, threshold, raw_df)

    with tab_insights:
        render_insights_tab(bundle, selected_model, raw_df)


if __name__ == "__main__":
    main()
