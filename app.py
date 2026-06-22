import streamlit as st
import numpy as np
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go
st.set_page_config(
    page_title="Diabetes AI Platform",
    page_icon="🧠",
    layout="wide"
)
# UI STYLE
st.markdown("""
<style>
    .main {
        background-color: #0e1117;
        color: white;
    }
    .block-container {
        padding-top: 2rem;
    }
    div[data-testid="metric-container"] {
        background-color: #1c1f26;
        border-radius: 12px;
        padding: 15px;
    }
</style>
""", unsafe_allow_html=True)

model = joblib.load("model.pkl")
features = model.get_booster().feature_names
st.title("🧠 Diabetes AI Prediction Platform")
st.write("Advanced Machine Learning Dashboard for Early Risk Detection")
st.sidebar.header("Patient Data Input")
def user_input():
    gender = st.sidebar.selectbox("Gender", ["Female", "Male"])
    age = st.sidebar.slider("Age", 1, 100, 30)
    hypertension = st.sidebar.selectbox("Hypertension", [0, 1])
    heart_disease = st.sidebar.selectbox("Heart Disease", [0, 1])
    smoking_history = st.sidebar.selectbox(
        "Smoking History",
        ["never", "current", "former", "ever", "not current"]
    )
    bmi = st.sidebar.slider("BMI", 10.0, 50.0, 25.0)
    hba1c = st.sidebar.slider("HbA1c Level", 3.0, 10.0, 5.5)
    glucose = st.sidebar.slider("Blood Glucose Level", 50, 300, 100)
    return pd.DataFrame([{
        "age": age,
        "hypertension": hypertension,
        "heart_disease": heart_disease,
        "bmi": bmi,
        "HbA1c_level": hba1c,
        "blood_glucose_level": glucose,
        "gender_Male": 1 if gender == "Male" else 0,
        "smoking_history_current": 1 if smoking_history == "current" else 0,
        "smoking_history_ever": 1 if smoking_history == "ever" else 0,
        "smoking_history_former": 1 if smoking_history == "former" else 0,
        "smoking_history_never": 1 if smoking_history == "never" else 0,
        "smoking_history_not current": 1 if smoking_history == "not current" else 0,
    }])
input_df = user_input()
for col in features:
    if col not in input_df.columns:
        input_df[col] = 0
input_df = input_df[features]
tab1, tab2 = st.tabs(["🧠 Prediction", "📌 Feature Importance"])
# PREDICTION TAB
with tab1:
    st.subheader("Patient Data")
    st.dataframe(input_df)
    if st.button("🚀 Run Prediction"):
        input_df = input_df.reindex(columns=features, fill_value=0)
        pred = model.predict(input_df)[0]
        proba = model.predict_proba(input_df)[0][1]
        proba_percent = np.clip(proba * 100, 0, 100)
        col1, col2 = st.columns(2)
        with col1:
            if pred == 1:
                st.error("⚠️ High Risk of Diabetes")
            else:
                st.success("✅ Low Risk of Diabetes")
        with col2:
            st.metric("Risk Probability", f"{proba_percent:.1f}%")
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=proba_percent,
            title={'text': "Diabetes Risk Level (%)"},
            gauge={
                'axis': {'range': [0, 100]},
                'bar': {'color': "red"},
                'steps': [
                    {'range': [0, 30], 'color': "green"},
                    {'range': [30, 70], 'color': "orange"},
                    {'range': [70, 100], 'color': "red"},
                ],
            }
        ))
        st.plotly_chart(fig, use_container_width=True)
with tab2:
    st.subheader("Feature Importance (XGBoost)")
    importances = model.feature_importances_
    fi = pd.DataFrame({
        "feature": features,
        "importance": importances
    }).sort_values(by="importance", ascending=False)
    fig = px.bar(
        fi,
        x="importance",
        y="feature",
        orientation="h",
        color="importance",
        color_continuous_scale="reds"
    )
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(fi)