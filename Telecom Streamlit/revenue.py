import streamlit as st

# MUST be first Streamlit command
st.set_page_config(page_title="Telecom Revenue Leakage Detection", layout="centered")

import pandas as pd
import joblib
import base64

# =========================================================
# Background Image Function
# =========================================================
def set_background(image_path):
    with open(image_path, "rb") as img:
        encoded = base64.b64encode(img.read()).decode()
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: url("data:image/png;base64,{encoded}");
            background-size: cover;
            background-position: center;
            background-repeat: no-repeat;
        }}
        .block-container {{
            background-color: rgba(255,255,255,0.88);
            padding: 2rem;
            border-radius: 12px;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

# 🔴 Image must be in same folder as this file
set_background(r"C:\Users\MALINI M\OneDrive\Desktop\Revenue\istockphoto.jpg")

# =========================================================
# Load ML Artifacts
# =========================================================
@st.cache_resource
def load_artifacts():
    model = joblib.load("revenue_leakage_model.pkl")
    scaler = joblib.load("revenue_leakage_scaler.pkl")
    return model, scaler

model, scaler = load_artifacts()

# =========================================================
# SESSION STATE for Page Navigation
# =========================================================
if "page" not in st.session_state:
    st.session_state.page = "home"

# =========================================================
# HOME PAGE
# =========================================================
if st.session_state.page == "home":

    st.markdown(
        """
        <h1 style='text-align:center;'>📡 Telecom Revenue Leakage Detection</h1>
        <h4 style='text-align:center; color:#444;'>AI-Based Billing Risk Analysis System</h4>
        """,
        unsafe_allow_html=True
    )

    st.markdown("---")

    st.markdown(
        """
        <p style='font-size:17px;'>
        Detect potential <b>under-billing</b> and <b>over-billing</b> risks using machine learning to prevent revenue loss and customer dissatisfaction.
        </p>
        <ul style='font-size:16px;'>
        <li>💰 Identify revenue leakage</li>
        <li>⚠ Prevent over-billing complaints</li>
        <li>📊 Support financial control teams</li>
        </ul>
        """,
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        if st.button("🚀 Enter Dashboard"):
            st.session_state.page = "dashboard"
            st.rerun()

# =========================================================
# DASHBOARD PAGE
# =========================================================
if st.session_state.page == "dashboard":

    st.title(" Revenue Leakage Risk Dashboard")
    st.write("Enter customer and billing details to detect potential revenue leakage.")

    st.divider()

    # ==============================
    # User Input Section
    # ==============================
    st.header("🔢 Customer & Billing Details")

    tenure = st.number_input("Tenure (Months)", min_value=0, max_value=100, value=12)
    monthly_charges = st.number_input("Monthly Charges", min_value=0.0, value=70.0)
    total_charges = st.number_input("Total Charges", min_value=0.0, value=800.0)
    senior_citizen = st.selectbox("Senior Citizen", ["No", "Yes"])

    internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    payment_method = st.selectbox(
        "Payment Method",
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
    )
    churn = st.selectbox("Churn Status", ["No", "Yes"])

    # ==============================
    # Encode Inputs
    # ==============================
    input_dict = {
        "SeniorCitizen": 1 if senior_citizen == "Yes" else 0,
        "tenure": tenure,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
        "Contract_One year": 1 if contract == "One year" else 0,
        "Contract_Two year": 1 if contract == "Two year" else 0,
        "PaymentMethod_Credit card (automatic)": 1 if payment_method == "Credit card (automatic)" else 0,
        "PaymentMethod_Electronic check": 1 if payment_method == "Electronic check" else 0,
        "PaymentMethod_Mailed check": 1 if payment_method == "Mailed check" else 0,
        "InternetService_Fiber optic": 1 if internet_service == "Fiber optic" else 0,
        "InternetService_No": 1 if internet_service == "No" else 0,
        "Churn_Yes": 1 if churn == "Yes" else 0
    }

    input_df = pd.DataFrame([input_dict])

    # Ensure all expected columns exist
    expected_cols = model.feature_names_in_
    for col in expected_cols:
        if col not in input_df.columns:
            input_df[col] = 0

    input_df = input_df[expected_cols]

    # ==============================
    # Scale Numeric Columns
    # ==============================
    num_cols = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
    input_df[num_cols] = scaler.transform(input_df[num_cols])

    # ==============================
    # Prediction Section
    # ==============================
    st.divider()
    if st.button("🔍 Check Leakage Risk"):

        prediction = model.predict(input_df)[0]
        probabilities = model.predict_proba(input_df)[0]
        confidence = max(probabilities)

        st.subheader("🔎 Prediction Result")

        if prediction == "Under Billing Risk":
            st.error("⚠ UNDER BILLING RISK DETECTED")
            st.write("This customer may be paying less than expected. This indicates potential revenue loss.")
            st.write("**Business Action:** Investigate billing rules, discounts, or system issues.")

        elif prediction == "Over Billing Risk":
            st.warning("⚠ OVER BILLING RISK DETECTED")
            st.write("This customer may be overcharged. This can lead to complaints and churn.")
            st.write("**Business Action:** Review billing accuracy and adjust charges.")

        else:
            st.success("✅ NORMAL BILLING PATTERN")
            st.write("No significant revenue leakage risk detected for this customer.")

        st.write(f"**Confidence Level:** {confidence * 100:.2f}%")

        st.divider()
        st.subheader("📌 Business Interpretation")
        st.write(
            "The prediction is based on customer tenure, contract type, payment method, internet service usage, "
            "and billing behavior patterns. The model prioritizes detecting revenue leakage risks to support proactive "
            "financial control and customer satisfaction."
        )

    st.markdown("---")
    if st.button("⬅ Back to Home"):
        st.session_state.page = "home"
        st.rerun()
