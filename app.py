"""Streamlit demo: enter an application and get an approval prediction.

Run with:  streamlit run app.py
"""
from pathlib import Path

import streamlit as st

import model
from model import LoanPredictor, get_feature_importance

MODEL_PATH = Path("loan_model.pkl")

st.set_page_config(page_title="Loan Approval Predictor", page_icon="🏦", layout="centered")


@st.cache_resource(show_spinner="Training model (first run only)...")
def load_predictor() -> LoanPredictor:
    if not MODEL_PATH.exists():
        model.train_best_model(model_path=str(MODEL_PATH))
    predictor = LoanPredictor()
    predictor.load_model(str(MODEL_PATH))
    return predictor


predictor = load_predictor()

st.title("🏦 Loan Approval Predictor")
st.caption(f"Model: {predictor.model_type.replace('_', ' ').title()}, "
           "trained on 614 historical applications")

with st.form("application"):
    col1, col2 = st.columns(2)
    with col1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        married = st.selectbox("Married", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
        education = st.selectbox("Education", ["Graduate", "Not Graduate"])
        self_employed = st.selectbox("Self employed", ["No", "Yes"])
        property_area = st.selectbox("Property area", ["Urban", "Semiurban", "Rural"])
    with col2:
        applicant_income = st.number_input("Applicant monthly income", min_value=0, value=5000, step=500)
        coapplicant_income = st.number_input("Co-applicant monthly income", min_value=0, value=0, step=500)
        loan_amount = st.number_input("Loan amount (thousands)", min_value=1, value=120, step=10)
        loan_term = st.selectbox("Loan term (months)", [360, 300, 240, 180, 120, 84, 60, 36, 12], index=0)
        credit_history = st.radio("Credit history meets guidelines?", ["Yes", "No"], horizontal=True)
    submitted = st.form_submit_button("Predict", type="primary", use_container_width=True)

if submitted:
    result = predictor.predict({
        "Gender": gender, "Married": married, "Dependents": dependents,
        "Education": education, "Self_Employed": self_employed,
        "ApplicantIncome": applicant_income, "CoapplicantIncome": coapplicant_income,
        "LoanAmount": loan_amount, "Loan_Amount_Term": loan_term,
        "Credit_History": 1.0 if credit_history == "Yes" else 0.0,
        "Property_Area": property_area,
    })
    prob = result["approval_probability"]
    if result["prediction"] == 1:
        st.success(f"**Likely approved**: {prob:.0%} approval probability")
    else:
        st.error(f"**Likely rejected**: {prob:.0%} approval probability")
    st.progress(prob)

with st.expander("What drives the model?"):
    importance = get_feature_importance(predictor)
    st.bar_chart(dict(list(importance.items())[:8]))
    st.caption("Credit history dominates: applicants without a good credit history are rarely approved.")
