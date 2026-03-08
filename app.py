# ============================================================
# MediBuddy Insurance Intelligence Platform
# Industry-Grade ML Dashboard (Streamlit + XGBoost)
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
import os

# ------------------------------------------------------------
# PAGE CONFIG
# ------------------------------------------------------------
st.set_page_config(
    page_title="MediBuddy | Insurance Intelligence",
    page_icon="🏥",
    layout="wide"
)

# ------------------------------------------------------------
# PATH CONFIGURATION (YOUR EXACT SETUP)
# ------------------------------------------------------------
BASE_PATH = "/Users/prakashchoudhary/Downloads/"

MODEL_PATH = BASE_PATH + "xgb_insurance_model.pkl"
PERSONAL_PATH = BASE_PATH + "medibuddy_personal.csv"
PRICE_PATH = BASE_PATH + "medibuddy_price.csv"
ML_READY_PATH = BASE_PATH + "medibuddy_ml_ready.csv"

# ------------------------------------------------------------
# FILE VALIDATION
# ------------------------------------------------------------
for path in [MODEL_PATH, PERSONAL_PATH, PRICE_PATH]:
    if not os.path.exists(path):
        st.error(f"❌ File not found: {path}")
        st.stop()

# ------------------------------------------------------------
# LOAD DATA & MODEL
# ------------------------------------------------------------
model = joblib.load(MODEL_PATH)

personal_df = pd.read_csv(PERSONAL_PATH)
price_df = pd.read_csv(PRICE_PATH)

# ------------------------------------------------------------
# CLEAN COLUMN NAMES
# ------------------------------------------------------------
def clean_cols(df):
    df.columns = (
        df.columns.str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
        .str.replace(".", "", regex=False)
    )
    return df

personal_df = clean_cols(personal_df)
price_df = clean_cols(price_df)

# ------------------------------------------------------------
# MERGE DATA
# ------------------------------------------------------------
df = pd.merge(personal_df, price_df, on="policy_no")

# ------------------------------------------------------------
# TITLE
# ------------------------------------------------------------
st.title("🏥 MediBuddy Insurance Intelligence Platform")
st.caption("Predictive Analytics • Risk Scoring • ML Deployment")

# ============================================================
# SIDEBAR — GLOBAL FILTERS
# ============================================================
st.sidebar.header("📌 Dashboard Controls")

regions = st.sidebar.multiselect(
    "Select Region(s)",
    df["region"].unique(),
    default=df["region"].unique()
)

smoker_filter = st.sidebar.multiselect(
    "Smoking Status",
    df["smoker"].unique(),
    default=df["smoker"].unique()
)

filtered_df = df[
    (df["region"].isin(regions)) &
    (df["smoker"].isin(smoker_filter))
]

# ============================================================
# KPI METRICS
# ============================================================
c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Policies", filtered_df.shape[0])
c2.metric("Avg Premium (₹)", f"{filtered_df['charges_in_inr'].mean():,.0f}")
c3.metric("Smokers (%)", f"{(filtered_df['smoker']=='yes').mean()*100:.1f}%")
c4.metric("Avg BMI", f"{filtered_df['bmi'].mean():.1f}")

st.divider()

# ============================================================
# PHASE 2 — INTERACTIVE BUSINESS ANALYSIS
# ============================================================
st.subheader("📊 Business & Risk Analytics")

col1, col2 = st.columns(2)

with col1:
    fig = px.box(
        filtered_df,
        x="smoker",
        y="charges_in_inr",
        color="smoker",
        color_discrete_map={"yes": "#e74c3c", "no": "#2ecc71"},
        title="Smoking Impact on Insurance Charges"
    )
    st.plotly_chart(fig, use_container_width=True)

with col2:
    fig = px.scatter(
        filtered_df,
        x="age",
        y="charges_in_inr",
        size="bmi",
        color="region",
        hover_data=["sex", "children"],
        title="Age vs Premium (Bubble = BMI)",
        color_discrete_sequence=px.colors.qualitative.Bold
    )
    st.plotly_chart(fig, use_container_width=True)

st.divider()

# ============================================================
# REGION PREMIUM ANALYSIS
# ============================================================
region_avg = (
    filtered_df
    .groupby("region")["charges_in_inr"]
    .mean()
    .reset_index()
)

fig = px.bar(
    region_avg,
    x="region",
    y="charges_in_inr",
    color="charges_in_inr",
    color_continuous_scale="Turbo",
    title="Average Insurance Charges by Region"
)
st.plotly_chart(fig, use_container_width=True)

st.divider()

# ============================================================
# PHASE 5 — ML PREDICTION ENGINE
# ============================================================
st.subheader("🤖 Insurance Cost Prediction Engine")

st.sidebar.subheader("🧾 Customer Profile")

age = st.sidebar.slider("Age", 18, 100, 30)
bmi = st.sidebar.slider("BMI", 10.0, 60.0, 25.0)
children = st.sidebar.number_input("Children", 0, 5, 0)
smoker = st.sidebar.selectbox("Smoker", ["yes", "no"])
region = st.sidebar.selectbox("Region", df["region"].unique())

# ------------------------------------------------------------
# FEATURE ENGINEERING (MATCH TRAINING)
# ------------------------------------------------------------
is_smoker = 1 if smoker == "yes" else 0
family_size_risk = 1 if children >= 2 else 0

region_risk_map = df.groupby("region")["charges_in_inr"].mean().to_dict()
region_risk_score = region_risk_map[region]

age_bmi_interaction = age * bmi
smoker_bmi_interaction = is_smoker * bmi

risk_score = (
    is_smoker * 3 +
    (bmi >= 30) * 2 +
    (age >= 45) * 2 +
    (children >= 2)
)

input_df = pd.DataFrame({
    "age": [age],
    "bmi": [bmi],
    "children": [children],
    "is_smoker": [is_smoker],
    "family_size_risk": [family_size_risk],
    "region_risk_score": [region_risk_score],
    "age_bmi_interaction": [age_bmi_interaction],
    "smoker_bmi_interaction": [smoker_bmi_interaction],
    "risk_score": [risk_score]
})

prediction = model.predict(input_df)[0]

# ------------------------------------------------------------
# RISK INTERPRETATION
# ------------------------------------------------------------
if risk_score <= 2:
    risk_label = "Low Risk"
    color = "#2ecc71"
    decision = "Eligible for premium discount"
elif risk_score <= 5:
    risk_label = "Medium Risk"
    color = "#f39c12"
    decision = "Standard pricing recommended"
else:
    risk_label = "High Risk"
    color = "#e74c3c"
    decision = "Premium loading / medical review required"

# ------------------------------------------------------------
# RESULT CARD
# ------------------------------------------------------------
st.markdown(
    f"""
    <div style="
        background-color:#111827;
        padding:25px;
        border-radius:16px;
        border-left:10px solid {color};
        color:white;
    ">
        <h2>💰 Predicted Premium: ₹{prediction:,.0f}</h2>
        <h3>⚠️ Risk Category: {risk_label}</h3>
        <p><b>Business Decision:</b> {decision}</p>
    </div>
    """,
    unsafe_allow_html=True
)

st.divider()

# ============================================================
# MODEL EXPLAINABILITY
# ============================================================
st.subheader("🧠 Model Feature Importance")

if hasattr(model, "feature_importances_"):
    importance = pd.Series(
        model.feature_importances_,
        index=input_df.columns
    ).sort_values()

    fig = px.bar(
        importance,
        orientation="h",
        title="Feature Importance (XGBoost)",
        color=importance.values,
        color_continuous_scale="Plasma"
    )
    st.plotly_chart(fig, use_container_width=True)
else:
    st.info("Feature importance not available.")

# ============================================================
# FOOTER
# ============================================================
st.markdown(
    """
    ---
    **Project Highlights**
    - End-to-end ML pipeline (EDA → Feature Engineering → XGBoost → Deployment)
    - Interactive dashboards with real-time filtering
    - Risk-aware pricing recommendations
    - Built for industry-level decision support
    """
)
