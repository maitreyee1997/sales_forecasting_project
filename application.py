import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load model
model = joblib.load("model/sales_forecasting_model.pkl")

st.set_page_config(page_title="Sales Forecasting App", layout="centered")

st.title("📊 Rossmann Sales Forecasting")
st.write("Predict Daily Store Sales")

# User Inputs
store = st.number_input("Store ID", min_value=1, max_value=1115, value=1)
dayofweek = st.selectbox("Day of Week", [1,2,3,4,5,6,7])
promo = st.selectbox("Promo Running?", [0,1])
schoolholiday = st.selectbox("School Holiday?", [0,1])
competitiondistance = st.number_input("Competition Distance", value=500.0)
year = st.number_input("Year", value=2015)
month = st.number_input("Month", min_value=1, max_value=12, value=7)
day = st.number_input("Day", min_value=1, max_value=31, value=15)

# Create input dataframe
input_data = pd.DataFrame({
    "Store": [store],
    "DayOfWeek": [dayofweek],
    "Promo": [promo],
    "SchoolHoliday": [schoolholiday],
    "CompetitionDistance": [competitiondistance],
    "Year": [year],
    "Month": [month],
    "Day": [day],
})

# Fill missing columns with 0 (important!)
model_features = model.feature_names_in_

for col in model_features:
    if col not in input_data.columns:
        input_data[col] = 0

input_data = input_data[model_features]

# Prediction
if st.button("Predict Sales"):
    prediction_log = model.predict(input_data)
    prediction = np.expm1(prediction_log)
    st.success(f"Predicted Sales: ₹ {round(prediction[0],2)}")
