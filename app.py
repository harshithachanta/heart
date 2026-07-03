import streamlit as st
import numpy as np
import pickle

# Load model and scaler
model = pickle.load(open("heart_disease_model.pkl", "rb"))
scaler = pickle.load(open("s.pkl", "rb"))

st.set_page_config(page_title="Heart Disease Prediction", page_icon="❤️")

st.title("❤️ Heart Disease Prediction")
st.write("Enter the patient's details below to predict the likelihood of heart disease.")

# Input fields
age = st.number_input("Age", 20, 100, 50)

sex = st.selectbox("Sex", ["Male", "Female"])

cp = st.selectbox(
    "Chest Pain Type",
    [0, 1, 2, 3],
    help="""
0 = Typical Angina
1 = Atypical Angina
2 = Non-anginal Pain
3 = Asymptomatic
"""
)

trestbps = st.number_input(
    "Resting Blood Pressure (mm Hg)",
    80,
    250,
    120
)

chol = st.number_input(
    "Serum Cholesterol (mg/dl)",
    100,
    600,
    200
)

fbs = st.selectbox(
    "Fasting Blood Sugar > 120 mg/dl",
    [0, 1]
)

restecg = st.selectbox(
    "Resting ECG Results",
    [0, 1, 2]
)

thalach = st.number_input(
    "Maximum Heart Rate",
    60,
    220,
    150
)

exang = st.selectbox(
    "Exercise Induced Angina",
    [0, 1]
)

oldpeak = st.number_input(
    "ST Depression",
    0.0,
    6.5,
    1.0,
    step=0.1
)

slope = st.selectbox(
    "Slope of Peak Exercise ST Segment",
    [0, 1, 2]
)

ca = st.selectbox(
    "Major Vessels (0-4)",
    [0, 1, 2, 3, 4]
)

thal = st.selectbox(
    "Thalassemia",
    [0, 1, 2, 3]
)

if st.button("Predict"):

    sex = 1 if sex == "Male" else 0

    features = np.array([[
        age,
        sex,
        cp,
        trestbps,
        chol,
        fbs,
        restecg,
        thalach,
        exang,
        oldpeak,
        slope,
        ca,
        thal
    ]])

    features_scaled = scaler.transform(features)

    prediction = model.predict(features_scaled)[0]

    st.subheader("Prediction Result")

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features_scaled)[0]
        heart_prob = probabilities[0] * 100
        no_heart_prob = probabilities[1] * 100

    if prediction == 1:
        st.success("✅ Low Risk of Heart Disease")
        st.write(f"**No Heart Disease Probability:** {no_heart_prob:.2f}%")
        st.write(f"**Heart Disease Probability:** {heart_prob:.2f}%")
    else:
        st.error("⚠️ High Risk of Heart Disease")
        st.write(f"**Heart Disease Probability:** {heart_prob:.2f}%")
        st.write(f"**No Heart Disease Probability:** {no_heart_prob:.2f}%")