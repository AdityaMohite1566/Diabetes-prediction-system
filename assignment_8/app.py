
import streamlit as st
import pandas as pd
import joblib
import os

# Get the directory where app.py is located
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load trained model and scaler
model_path = os.path.join(BASE_DIR, "logistic_model.pkl")
scaler_path = os.path.join(BASE_DIR, "scaler.pkl")

model = joblib.load(model_path)
scaler = joblib.load(scaler_path)

st.title("Diabetes Prediction using Logistic Regression")

st.write("Enter the patient's details below:")

preg = st.number_input("Pregnancies", min_value=0, step=1)
glu = st.number_input("Glucose", min_value=0)
bp = st.number_input("Blood Pressure", min_value=0)
skin = st.number_input("Skin Thickness", min_value=0)
ins = st.number_input("Insulin", min_value=0)
bmi = st.number_input("BMI", min_value=0.0)
dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0)
age = st.number_input("Age", min_value=1)

if st.button("Predict"):

    input_data = pd.DataFrame({
        'Pregnancies': [preg],
        'Glucose': [glu],
        'BloodPressure': [bp],
        'SkinThickness': [skin],
        'Insulin': [ins],
        'BMI': [bmi],
        'DiabetesPedigreeFunction': [dpf],
        'Age': [age]
    })

    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)

    if prediction[0] == 1:
        st.error("The patient is likely to have Diabetes.")
    else:
        st.success("The patient is unlikely to have Diabetes.")
