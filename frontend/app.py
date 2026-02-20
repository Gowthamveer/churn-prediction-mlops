import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

# Page config
st.set_page_config(
    page_title="Churn Prediction Platform",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main { background-color: #f8f9fa; }
    .stButton>button {
        background-color: #2c3e50;
        color: white;
        border-radius: 8px;
        padding: 10px 20px;
        width: 100%;
    }
</style>
""", unsafe_allow_html=True)

# Load model and scaler
@st.cache_resource
def load_model():
    model    = joblib.load("models/LightGBM.pkl")
    scaler   = joblib.load("models/scaler.pkl")
    features = pd.read_csv("data/processed/feature_names.csv")["0"].tolist()
    return model, scaler, features

model, scaler, features = load_model()

# Sidebar
st.sidebar.title("📊 Churn Prediction Platform")
st.sidebar.markdown("---")
st.sidebar.markdown("**Model:** LightGBM")
st.sidebar.markdown("**ROC-AUC:** 0.8377")
st.sidebar.markdown("**F1 Score:** 0.5976")
st.sidebar.markdown("**Accuracy:** 78%")
st.sidebar.markdown("---")

page = st.sidebar.radio("Navigate", [
    "📊 Dashboard",
    "🔍 Single Prediction",
    "📁 Batch Prediction",
    "📈 Model Performance"
])

# ============================================================
# PAGE 1 — DASHBOARD
# ============================================================
if page == "📊 Dashboard":
    st.title("📊 Customer Churn Dashboard")
    st.markdown("Real-time insights powered by **LightGBM**")
    st.markdown("---")

    df = pd.read_csv("data/raw/telco_churn.csv")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"].fillna(df["TotalCharges"].median(), inplace=True)

    churn_rate      = (df["Churn"] == "Yes").mean() * 100
    total_customers = len(df)
    churned         = (df["Churn"] == "Yes").sum()
    avg_monthly     = df["MonthlyCharges"].mean()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Customers",     f"{total_customers:,}")
    col2.metric("Churned Customers",   f"{churned:,}")
    col3.metric("Churn Rate",          f"{churn_rate:.1f}%")
    col4.metric("Avg Monthly Charges", f"${avg_monthly:.2f}")

    st.markdown("---")

    col1, col2 = st.columns(2)
    with col1:
        fig = px.histogram(df, x="Contract", color="Churn",
                          barmode="group",
                          title="Churn by Contract Type",
                          color_discrete_map={"Yes": "#e74c3c", "No": "#27ae60"})
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.box(df, x="Churn", y="tenure",
                    title="Tenure Distribution by Churn",
                    color="Churn",
                    color_discrete_map={"Yes": "#e74c3c", "No": "#27ae60"})
        st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        fig = px.histogram(df, x="MonthlyCharges", color="Churn",
                          title="Monthly Charges by Churn",
                          color_discrete_map={"Yes": "#e74c3c", "No": "#27ae60"})
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.histogram(df, x="InternetService", color="Churn",
                          barmode="group",
                          title="Churn by Internet Service",
                          color_discrete_map={"Yes": "#e74c3c", "No": "#27ae60"})
        st.plotly_chart(fig, use_container_width=True)

# ============================================================
# PAGE 2 — SINGLE PREDICTION
# ============================================================
elif page == "🔍 Single Prediction":
    st.title("🔍 Single Customer Prediction")
    st.markdown("Enter customer details to predict churn probability")
    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Account Info")
        tenure           = st.slider("Tenure (months)", 0, 72, 12)
        monthly_charges  = st.number_input("Monthly Charges ($)", 0.0, 200.0, 65.0)
        total_charges    = st.number_input("Total Charges ($)", 0.0, 10000.0, monthly_charges * tenure)
        senior_citizen   = st.selectbox("Senior Citizen", [0, 1])
        partner          = st.selectbox("Has Partner", ["Yes", "No"])
        dependents       = st.selectbox("Has Dependents", ["Yes", "No"])

    with col2:
        st.subheader("Services")
        phone_service    = st.selectbox("Phone Service", ["Yes", "No"])
        multiple_lines   = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
        internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        online_security  = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
        online_backup    = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
        device_protection= st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
        tech_support     = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
        streaming_tv     = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
        streaming_movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])

    with col3:
        st.subheader("Billing")
        contract         = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless        = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment          = st.selectbox("Payment Method", [
            "Electronic check", "Mailed check",
            "Bank transfer (automatic)", "Credit card (automatic)"
        ])

    if st.button("🔍 Predict Churn"):
        def encode(val):
            return 1 if val == "Yes" else 0

        avg_monthly         = total_charges / (tenure + 1)
        charges_per_service = monthly_charges / (tenure + 1)
        is_senior_partner   = 1 if (senior_citizen == 1 and partner == "Yes") else 0
        has_multiple        = 1 if (phone_service == "Yes" and internet_service != "No") else 0
        is_long_term        = 1 if tenure > 24 else 0
        is_high_value       = 1 if monthly_charges > 64.76 else 0

        data = np.array([[
            tenure, monthly_charges, total_charges,
            senior_citizen,
            encode(partner), encode(dependents),
            encode(phone_service),
            1 if multiple_lines == "Yes" else 0,
            1 if online_security == "Yes" else 0,
            1 if online_backup == "Yes" else 0,
            1 if device_protection == "Yes" else 0,
            1 if tech_support == "Yes" else 0,
            1 if streaming_tv == "Yes" else 0,
            1 if streaming_movies == "Yes" else 0,
            encode(paperless),
            1,
            1 if internet_service == "DSL" else 0,
            1 if internet_service == "Fiber optic" else 0,
            1 if internet_service == "No" else 0,
            1 if contract == "Month-to-month" else 0,
            1 if contract == "One year" else 0,
            1 if contract == "Two year" else 0,
            1 if "Bank transfer" in payment else 0,
            1 if "Credit card" in payment else 0,
            1 if "Electronic check" in payment else 0,
            1 if "Mailed check" in payment else 0,
            avg_monthly, charges_per_service,
            is_senior_partner, has_multiple,
            is_long_term, is_high_value
        ]])

        scaled      = scaler.transform(data)
        prediction  = model.predict(scaled)[0]
        probability = model.predict_proba(scaled)[0][1] * 100

        st.markdown("---")
        col1, col2, col3 = st.columns(3)
        col1.metric("Churn Prediction",  "Will Churn ⚠️" if prediction == 1 else "Will Stay ✅")
        col2.metric("Churn Probability", f"{probability:.2f}%")

        if probability >= 70:
            col3.metric("Risk Level", "🔴 High Risk")
            st.error("⚠️ Customer is very likely to churn. Immediate action recommended!")
        elif probability >= 40:
            col3.metric("Risk Level", "🟡 Medium Risk")
            st.warning("⚠️ Customer has moderate churn risk. Consider retention offers.")
        else:
            col3.metric("Risk Level", "🟢 Low Risk")
            st.success("✅ Customer is unlikely to churn.")

        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=probability,
            title={"text": "Churn Probability %"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar":  {"color": "#e74c3c" if probability >= 70 else "#f39c12" if probability >= 40 else "#27ae60"},
                "steps": [
                    {"range": [0, 40],   "color": "#d5f5e3"},
                    {"range": [40, 70],  "color": "#fef9e7"},
                    {"range": [70, 100], "color": "#fadbd8"}
                ]
            }
        ))
        st.plotly_chart(fig, use_container_width=True)

# ============================================================
# PAGE 3 — BATCH PREDICTION
# ============================================================
elif page == "📁 Batch Prediction":
    st.title("📁 Batch Customer Prediction")
    st.markdown("Upload a CSV file to predict churn for multiple customers")
    st.markdown("---")

    st.info("Upload a CSV with preprocessed customer features")
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        st.write("Preview:", df.head())

        if st.button("🔍 Run Batch Prediction"):
            scaled        = scaler.transform(df)
            predictions   = model.predict(scaled)
            probabilities = model.predict_proba(scaled)[:, 1] * 100

            df["Churn_Prediction"]  = predictions
            df["Churn_Probability"] = probabilities.round(2)
            df["Risk_Level"]        = df["Churn_Probability"].apply(
                lambda x: "High Risk" if x >= 70 else "Medium Risk" if x >= 40 else "Low Risk"
            )

            st.success(f"✅ Predictions complete for {len(df)} customers!")

            col1, col2, col3 = st.columns(3)
            col1.metric("High Risk",   len(df[df["Risk_Level"] == "High Risk"]))
            col2.metric("Medium Risk", len(df[df["Risk_Level"] == "Medium Risk"]))
            col3.metric("Low Risk",    len(df[df["Risk_Level"] == "Low Risk"]))

            st.dataframe(df[["Churn_Prediction", "Churn_Probability", "Risk_Level"]])

            csv = df.to_csv(index=False)
            st.download_button("⬇️ Download Results", csv, "predictions.csv", "text/csv")

# ============================================================
# PAGE 4 — MODEL PERFORMANCE
# ============================================================
elif page == "📈 Model Performance":
    st.title("📈 Model Performance")
    st.markdown("---")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Best Model", "LightGBM")
    col2.metric("ROC-AUC",    "0.8377")
    col3.metric("F1 Score",   "0.5976")
    col4.metric("Accuracy",   "78%")

    st.markdown("---")

    import os
    if os.path.exists("models/feature_importance.csv"):
        fi  = pd.read_csv("models/feature_importance.csv").head(10)
        fig = px.bar(fi, x="importance", y="feature",
                    orientation="h",
                    title="Top 10 Feature Importances (SHAP)",
                    color="importance",
                    color_continuous_scale="Blues")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Model Comparison")
    comparison = pd.DataFrame({
        "Model":    ["RandomForest", "XGBoost",  "LightGBM"],
        "ROC-AUC":  [0.8373,         0.8371,     0.8377],
        "F1 Score": [0.6090,         0.5930,     0.5976],
        "Accuracy": [78.1,           77.9,       78.0]
    })

    fig = px.bar(comparison, x="Model", y=["ROC-AUC", "F1 Score"],
                barmode="group", title="Model Comparison")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(comparison)