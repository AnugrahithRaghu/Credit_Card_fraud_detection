
import streamlit as st
import pandas as pd
import joblib

# Load model and scaler
model = joblib.load("fraud_detection.pkl")

st.title("Credit Card Fraud Detection")
st.write("Enter transaction details below")

# User inputs
amount = st.number_input("Transaction Amount", min_value=0.0)
hour = st.slider("Transaction Hour", 0, 23, 12)

merchant = st.selectbox("Merchant Category",["Clothing", "Electronics", "Food", "Grocery", "Travel"])

foreign = st.selectbox("Foreign Transaction", ["No", "Yes"])
location = st.selectbox("Location Mismatch", ["No", "Yes"])

device = st.slider("Device Trust Score", 0, 100, 70)
velocity = st.number_input("Transactions in Last 24 Hours", min_value=0)
age = st.number_input("Cardholder Age", 18, 100, 25)

# Prediction
if st.button("Predict"):

    # Time period
    if hour < 6:
        time = "Night"
    elif hour < 12:
        time = "Morning"
    elif hour < 18:
        time = "Afternoon"
    else:
        time = "Evening"

    # Prepare input
    data = pd.DataFrame([{
        "amount": amount,
        "foreign_transaction": 1 if foreign == "Yes" else 0,
        "location_mismatch": 1 if location == "Yes" else 0,
        "device_trust_score": device,
        "velocity_last_24h": velocity,
        "cardholder_age": age,
        "Time_period_Evening": int(time == "Evening"),
        "Time_period_Morning": int(time == "Morning"),
        "Time_period_Night": int(time == "Night"),
        "merchant_category_Electronics": int(merchant == "Electronics"),
        "merchant_category_Food": int(merchant == "Food"),
        "merchant_category_Grocery": int(merchant == "Grocery"),
        "merchant_category_Travel": int(merchant == "Travel")
    }])

    # Scale and predict
    scaled_data = model["scaler"].transform(data)
    prediction = model["model"].predict(scaled_data)

    # Display result
    if prediction[0] == 1:
        st.error("Fraudulent Transaction Detected!")
    else:
        st.success("Legitimate Transaction")
