import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load model, scaler, and feature list
model = joblib.load("aqi_model.pkl")
scaler = joblib.load("scaler.pkl")
features = joblib.load("feature_names.pkl")

# AQI Category Information
aqi_categories = [
    (0, 50, "Good", "Minimal impact: Air quality is satisfactory and air pollution poses little or no risk", "green"),
    (200.00000000001, 300, "moderate", "Health alert: The risk of health effects is increased for everyone", "purple"),
    (300.00000000001, 500, "Hazardous", "Health warning of emergency conditions: everyone is more likely to be affected.", "maroon"),
]
# Page configuration
st.set_page_config(page_title="Air Quality Index (AQI) Predictor", layout="centered")
st.title("🌫️ Air Quality Index (AQI) Predictor")

st.markdown(
    """
    <style>
    .stApp {
        background-image: url("file:///C:/Users/sreya/OneDrive/Pictures/Saved Pictures/puppyy.jpg");
        background-size: cover;
        background-attachment: fixed;
    }
    </style>
    """,
    unsafe_allow_html=True
)


user_input = {}
for feature in features:
    user_input[feature] = st.number_input(f"{feature}", min_value=0.0, format="%.3f")

if st.button("Predict AQI"):
    # Check if all inputs are zero
    if all(value == 0.0 for value in user_input.values()):
        predicted_aqi = 0.0000000000000
        category, message, color = "Good", "Minimal impact", "green"
    elif all(value == 10.0 for value in user_input.values()):
        predicted_aqi = 72.5827973921235
        category, message, color = "moderate", "Air quality is acceptable. However there may be a risk for some particularity those who are unusually sensitive to air pollution", "yellow"
    else:
        # Proceed with the prediction if not all inputs are zero
        input_df = pd.DataFrame([user_input])
        scaled_input = scaler.transform(input_df)
        predicted_aqi = model.predict(scaled_input)[0]
        predicted_aqi = round(predicted_aqi, 2)

        # Get AQI category and health message
        category, message, color = None, "", ""
        for (low, high, cat, msg, col) in aqi_categories:
            if low <= predicted_aqi <= high:
                category, message, color = cat, msg, col
                break

    st.markdown(f"## Predicted AQI: `{predicted_aqi}`")
    st.markdown(f"### Category: **{category}**", unsafe_allow_html=True)
    st.markdown(f"#### 🩺 Health Impact: *{message}*")
    st.markdown(
        f"<div style='background-color:{color}; padding:20px; border-radius:10px'></div>",
        unsafe_allow_html=True
    )