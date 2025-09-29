import streamlit as st
import pandas as pd
import joblib

# Load saved model
model = joblib.load("fraud_model.pkl")

st.title("💳 Credit Card Fraud Detection App")

st.write("Upload a CSV file containing transaction data (with V1–V28, Amount, etc.) to check for fraud.")

# File uploader
uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

if uploaded_file is not None:
    # Read CSV
    data = pd.read_csv(uploaded_file)
    st.write("### Uploaded Data Preview")
    st.dataframe(data.head())

    # Make predictions
    preds = model.predict(data)

    # Add prediction column
    data["Fraud_Prediction"] = preds

    # Show results
    st.write("### Prediction Results")
    st.dataframe(data[["Fraud_Prediction"]].head(20))

    # Download option
    csv_out = data.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Predictions as CSV",
        data=csv_out,
        file_name="fraud_predictions.csv",
        mime="text/csv",
    )
