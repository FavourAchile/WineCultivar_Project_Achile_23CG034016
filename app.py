import streamlit as st
import pandas as pd
import joblib
import numpy as np
import os

# Get the directory where app.py is located
base_dir = os.path.dirname(os.path.abspath(__file__))

# Construct the absolute paths to the model files
model_path = os.path.join(base_dir, 'model', 'wine_cultivar_model.pkl')
scaler_path = os.path.join(base_dir, 'model', 'scaler.pkl')

# Load model and scaler
model = joblib.load(model_path)
scaler = joblib.load(scaler_path)

st.set_page_config(page_title="Wine Cultivar Predictor")

st.title("🍷 Wine Cultivar Origin Prediction")
st.write("Enter the chemical properties below to predict the wine cultivar.")

# Input fields for the 6 selected features
col1, col2 = st.columns(2)

with col1:
    alcohol = st.number_input("Alcohol", value=13.0)
    malic_acid = st.number_input("Malic Acid", value=2.3)
    ash = st.number_input("Ash", value=2.3)

with col2:
    alcalinity = st.number_input("Alcalinity of Ash", value=19.0)
    magnesium = st.number_input("Magnesium", value=100.0)
    flavanoids = st.number_input("Flavanoids", value=2.0)

# Prediction Logic
if st.button("Predict Cultivar"):
    # Arrange inputs into the same format as training
    input_data = np.array([[alcohol, malic_acid, ash, alcalinity, magnesium, flavanoids]])
    
    # Scale the input data using the saved scaler
    input_scaled = scaler.transform(input_data)
    
    # Predict
    prediction = model.predict(input_scaled)
    result = f"Cultivar {prediction[0] + 1}" # +1 because classes are 0, 1, 2
    
    st.success(f"The predicted origin is: **{result}**")