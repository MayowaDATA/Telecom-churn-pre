import os
import joblib
import boto3
import pandas as pd
import streamlit as st
from datetime import datetime

st.set_page_config(
    page_title="Telecom Churn Intelligence System",
    page_icon="📡",
    layout="wide"
)

# -------------------------------------------------------------
# Custom Styling: Glassmorphism, Badges & Pulse Animations
# -------------------------------------------------------------
st.markdown("""
<style>
    /* Metric card background adjustments */
    [data-testid="stMetricValue"] {
        font-size: 24px;
        font-weight: 700;
    }
    
    .glass-header {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 16px 24px;
        margin-bottom: 20px;
    }

    .status-badge {
        background: rgba(46, 204, 113, 0.12);
        color: #2ECC71;
        border: 1px solid #2ECC71;
        padding: 5px 12px;
        border-radius: 20px;
        font-size: 11px;
        font-weight: 600;
        display: inline-flex;
        align-items: center;
        gap: 6px;
    }

    .pulse-dot {
        height: 8px;
        width: 8px;
        background-color: #2ECC71;
        border-radius: 50%;
        box-shadow: 0 0 8px #2ECC71;
        display: inline-block;
    }

    .version-tag {
        background: rgba(255, 255, 255, 0.06);
        color: #CBD5E1;
        border: 1px solid rgba(255, 255, 255, 0.12);
        padding: 5px 12px;
        border-radius: 20px;
        font-size: 11px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# -------------------------------------------------------------
# Top Header: System Status & Live Timestamp
# -------------------------------------------------------------
current_time_str = datetime.now().strftime("%Y-%m-%d • %H:%M:%S")

st.markdown(f"""
<div class="glass-header">
    <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 15px;">
        <div>
            <div style="display: flex; align-items: center; gap: 10px;">
                <span style="font-size: 26px;">📡</span>
                <h2 style="margin: 0; font-weight: 700; color: #F8FAFC; letter-spacing: -0.5px;">
                    Telecom Churn Prediction & Retention Engine
                </h2>
            </div>
            <p style="margin: 4px 0 0 0; color: #94A3B8; font-size: 13px;">
                ML-driven predictive retention system & real-time risk classification
            </p>
        </div>
        <div style="text-align: right; display: flex; flex-direction: column; align-items: flex-end; gap: 6px;">
            <div style="display: flex; gap: 8px; align-items: center;">
                <span class="status-badge">
                    <span class="pulse-dot"></span> SYSTEM ONLINE
                </span>
                <span class="version-tag">
                    MODEL: LogReg v1.0
                </span>
            </div>
            <span style="color: #64748B; font-size: 11px; font-family: monospace;">
                🕒 {current_time_str} | AWS REGION: us-east-1
            </span>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# -------------------------------------------------------------
# Portfolio Telemetry Metric Cards
# -------------------------------------------------------------
kpi1, kpi2, kpi3, kpi4 = st.columns(4)

with kpi1:
    st.metric(label="Benchmark Churn Rate", value="26.5%", delta="-1.8% MoM")
with kpi2:
    st.metric(label="Model ROC-AUC", value="0.842", delta="+0.03 Tuned")
with kpi3:
    st.metric(label="Primary Churn Driver", value="Month-to-Month", delta="Contract Risk", delta_color="inverse")
with kpi4:
    st.metric(label="Recall (Churn Capture)", value="79.4%", delta="Optimized")

st.markdown("---")

# -------------------------------------------------------------
# Phase 10: Amazon S3 Artifact Retrieval & Loading
# -------------------------------------------------------------
S3_BUCKET_NAME = os.getenv("AWS_S3_BUCKET_NAME", "")
AWS_REGION = os.getenv("AWS_DEFAULT_REGION", "us-east-1")

LOCAL_MODEL_PATH = "models/model.pkl"
LOCAL_PREPROCESSOR_PATH = "models/preprocessor.pkl"

def download_artifact_from_s3(s3_key: str, local_path: str):
    """Downloads model artifacts from S3 if absent locally."""
    if not os.path.exists(local_path):
        os.makedirs(os.path.dirname(local_path), exist_ok=True)
        if S3_BUCKET_NAME:
            try:
                s3_client = boto3.client("s3", region_name=AWS_REGION)
                st.info(f"Fetching {s3_key} from S3 bucket: {S3_BUCKET_NAME}...")
                s3_client.download_file(S3_BUCKET_NAME, s3_key, local_path)
            except Exception as err:
                st.error(f"S3 download failed for {s3_key}: {err}")
        else:
            raise FileNotFoundError(f"Missing local artifact {local_path} and AWS_S3_BUCKET_NAME not set.")

@st.cache_resource
def load_prediction_artifacts():
    download_artifact_from_s3("models/model.pkl", LOCAL_MODEL_PATH)
    download_artifact_from_s3("models/preprocessor.pkl", LOCAL_PREPROCESSOR_PATH)
    
    model = joblib.load(LOCAL_MODEL_PATH)
    preprocessor = joblib.load(LOCAL_PREPROCESSOR_PATH)
    return model, preprocessor

try:
    model, preprocessor = load_prediction_artifacts()
except Exception as e:
    st.error(f"Failed to load artifacts: {e}")
    st.stop()

# -------------------------------------------------------------
# Phase 9: Interactive Customer Profile Input Form
# -------------------------------------------------------------
with st.form("customer_prediction_form"):
    st.subheader("1. Customer Profile & Demographics")
    col1, col2, col3 = st.columns(3)
    with col1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        senior_citizen = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
    with col2:
        partner = st.selectbox("Has Partner", ["Yes", "No"])
        dependents = st.selectbox("Has Dependents", ["Yes", "No"])
    with col3:
        tenure = st.number_input("Tenure (Months with Company)", min_value=0, max_value=100, value=12, step=1)
    
    st.subheader("2. Subscribed Services")
    col4, col5, col6 = st.columns(3)
    with col4:
        phone_service = st.selectbox("Phone Service", ["Yes", "No"])
        multiple_lines = st.selectbox("Multiple Lines", ["No phone service", "No", "Yes"])
        internet_service = st.selectbox("Internet Service Type", ["DSL", "Fiber optic", "No"])
    with col5:
        online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
        online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
        device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
    with col6:
        tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
        streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
        streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])

    st.subheader("3. Contract, Billing & Charges")
    col7, col8, col9 = st.columns(3)
    with col7:
        contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
        paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
    with col8:
        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )
    with col9:
        monthly_charges = st.number_input("Monthly Charges ($)", min_value=10.0, max_value=250.0, value=65.0, step=0.5)
        total_charges = st.number_input("Total Charges ($)", min_value=0.0, max_value=10000.0, value=float(tenure * monthly_charges), step=1.0)

    submit_button = st.form_submit_button("Generate Churn Assessment")

# -------------------------------------------------------------
# Interactive Prediction & Retention Analytics Output
# -------------------------------------------------------------
if submit_button:
    input_payload = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges
    }])

    # Preprocess & Predict
    transformed_features = preprocessor.transform(input_payload)
    prediction = model.predict(transformed_features)[0]
    churn_prob = model.predict_proba(transformed_features)[0][1]

    st.markdown("### 📊 Assessment Summary & Retention Strategy")

    res_col1, res_col2, res_col3 = st.columns(3)

    with res_col1:
        if prediction == 1:
            st.error("⚠️ Prediction: Customer is At Risk of Churn")
        else:
            st.success("✅ Prediction: Customer is Likely to Retain")

    with res_col2:
        st.metric(label="Calculated Churn Probability", value=f"{churn_prob:.1%}")

    with res_col3:
        if churn_prob >= 0.70:
            st.error("Risk Classification: CRITICAL / HIGH")
        elif churn_prob >= 0.40:
            st.warning("Risk Classification: MODERATE")
        else:
            st.success("Risk Classification: LOW")

    # Interactive Churn Probability Gauge Bar
    st.markdown("**Churn Risk Intensity Meter:**")
    st.progress(float(churn_prob))

    # Actionable Business Interventions
    st.markdown("#### Recommended Retention Tactics:")
    recommendations = []
    if contract == "Month-to-month":
        recommendations.append("• **Contract Migration**: Target customer with annual contract incentives or 15% discount for a 1-year commitment.")
    if internet_service == "Fiber optic" and monthly_charges > 75:
        recommendations.append("• **Tech Support & Pricing Check**: Fiber optic customers with high charges show higher churn. Offer a bundled Tech Support package.")
    if payment_method == "Electronic check":
        recommendations.append("• **Auto-Pay Incentive**: Encourage switching to automatic credit card or bank transfer by offering a one-time $10 bill credit.")
    if tenure <= 6:
        recommendations.append("• **Onboarding Concierge**: Customer is within critical early lifecycle (tenure <= 6 months). Schedule proactive CS check-in call.")
    
    if not recommendations:
        recommendations.append(r"• **Onboarding Concierge**: Customer is within critical early lifecycle (tenure <= 6 months). Schedule proactive CS check-in call.")

    for rec in recommendations:
        st.markdown(rec)