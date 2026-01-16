import streamlit as st
import joblib
import numpy as np

# Load model and encoder
model = joblib.load("disease_model.pkl")
encoder = joblib.load("disease_encoder.pkl")

st.title("🩺 Disease Prediction System")

st.write("Fill in the patient details and symptoms below to predict the disease:")

# Inputs (9 features total)
fever = st.selectbox("Fever", ["Yes", "No"])
cough = st.selectbox("Cough", ["Yes", "No"])
fatigue = st.selectbox("Fatigue", ["Yes", "No"])
breathing = st.selectbox("Difficulty Breathing", ["Yes", "No"])
age = st.number_input("Age", min_value=1, max_value=100, value=25)
gender = st.selectbox("Gender", ["Male", "Female"])
bp = st.selectbox("Blood Pressure", ["Low", "Normal", "High"])
chol = st.selectbox("Cholesterol Level", ["Low", "Normal", "High"])
outcome = st.selectbox("Outcome Variable", ["Positive", "Negative"])  # ✅ Added missing feature

# Convert inputs to numeric (must match training encoding)
def encode_input():
    mapping = {
        "Yes": 1, "No": 0,
        "Male": 1, "Female": 0,
        "Low": 0, "Normal": 1, "High": 2,
        "Positive": 1, "Negative": 0
    }
    return [
        mapping[fever],
        mapping[cough],
        mapping[fatigue],
        mapping[breathing],
        age,
        mapping[gender],
        mapping[bp],
        mapping[chol],
        mapping[outcome]
    ]

# Prediction button
if st.button("Predict Disease"):
    sample = np.array([encode_input()])
    prediction = model.predict(sample)
    disease = encoder.inverse_transform(prediction)
    st.success(f"🧾 Predicted Disease: {disease[0]}")