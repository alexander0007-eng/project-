import streamlit as st
import pandas as pd
import joblib

# Load model
pipeline = joblib.load("models/pipeline.joblib")

st.set_page_config(page_title="Student Performance Prediction", layout="centered")

# ---- Background & Styling ----
page_bg_img = f"""
<style>
[data-testid="stAppViewContainer"] {{
    background-image: url("https://images.squarespace-cdn.com/content/v1/65a69e0c110a6977ead9741c/0a463b81-360a-4625-a782-f718c29386b1/dw1+-+2025-02-12T190505.055.png?format=2500w");
    background-size: cover;
    background-position: center;
    background-repeat: no-repeat;
}}
[data-testid="stHeader"] {{
    background: rgba(0,0,0,0.5);
}}
.block-container {{
    background: rgba(0,0,0,0.65);
    padding: 2rem;
    border-radius: 15px;
    color: white;
    box-shadow: 0px 4px 20px rgba(0,0,0,0.5);
}}
</style>
"""
st.markdown(page_bg_img, unsafe_allow_html=True)

# ---- Title ----
st.title("🎓 Student Performance Prediction")
st.subheader("Enter student details:")

# ---- Input sliders ----
attendance_percentage = st.slider("📊 Attendance Percentage", 0, 100, 75)
study_hours_per_week = st.slider("📖 Study Hours Per Week", 0, 100, 10)
previous_grade = st.slider("📝 Previous Grade (0-100)", 0, 100, 70)

# ---- Categorical fields ----
parent_education = st.selectbox("🎓 Parent Education", ["high_school", "bachelor", "master", "phd"])
internet_access = st.selectbox("🌐 Internet Access", ["yes", "no"])
extra_classes = st.selectbox("📚 Extra Classes", ["yes", "no"])

# ---- Prepare input dataframe ----
input_data = pd.DataFrame([{
    "attendance_percentage": attendance_percentage,
    "study_hours_per_week": study_hours_per_week,
    "previous_grade": previous_grade,
    "parent_education": parent_education,
    "internet_access": internet_access,
    "extra_classes": extra_classes
}])

# ---- Prediction ----
if st.button("🚀 Predict"):
    try:
        prediction = pipeline.predict(input_data)[0]
        prediction_proba = pipeline.predict_proba(input_data)[0][1]*100  # probability of passing
        st.success(f"✅ Predicted Result: {prediction}")
        st.info(f"📊 Predicted Passing Percentage: {prediction_proba:.2f}%")
    except ValueError as e:
        st.error(f"❌ Prediction error: {e}")
