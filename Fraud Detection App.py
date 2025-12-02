# app.py
import streamlit as st
import pandas as pd
import joblib
import numpy as np

# 1. Load model, scaler, and feature columns
model_path = "models/lgb_fraud_model.pkl"
scaler_path = "models/scaler.pkl"
features_path = "models/feature_columns.pkl"

model = joblib.load(model_path)
scaler = joblib.load(scaler_path)
feature_cols = joblib.load(features_path)

# 2. Streamlit app layout
st.title("Financial Fraud Detection")
st.write("Enter transaction details below to predict fraud probability:")

# 3. User input for key features
amount = st.number_input("Transaction Amount", min_value=0.0, value=1000.0)
oldbalanceOrg = st.number_input("Origin Account Old Balance", min_value=0.0, value=5000.0)
newbalanceOrig = st.number_input("Origin Account New Balance", min_value=0.0, value=4000.0)
oldbalanceDest = st.number_input("Destination Account Old Balance", min_value=0.0, value=0.0)
newbalanceDest = st.number_input("Destination Account New Balance", min_value=0.0, value=0.0)

# Optional: select transaction type
transaction_type = st.selectbox("Transaction Type", ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"])

# 4. Prepare input dataframe
input_data = pd.DataFrame({
    "amount": [amount],
    "oldbalanceOrg": [oldbalanceOrg],
    "newbalanceOrig": [newbalanceOrig],
    "oldbalanceDest": [oldbalanceDest],
    "newbalanceDest": [newbalanceDest],
    "amount_ratio_orig": [(amount/(oldbalanceOrg+1))],
    "amount_ratio_dest": [(amount/(oldbalanceDest+1))],
    "is_orig_zero": [1 if oldbalanceOrg==0 else 0],
    "is_dest_zero": [1 if oldbalanceDest==0 else 0],
    # One-hot encoding for transaction type
    "type_TRANSFER": [1 if transaction_type=="TRANSFER" else 0],
    "type_CASH_OUT": [1 if transaction_type=="CASH_OUT" else 0],
    "type_DEBIT": [1 if transaction_type=="DEBIT" else 0],
    "type_CASH_IN": [1 if transaction_type=="CASH_IN" else 0],
    # Include zeros for other engineered features if needed
    "step_bin": [0],
    "orig_trans_count": [1],
    "orig_total_amount": [oldbalanceOrg],
    "orig_avg_amount": [oldbalanceOrg],
    "orig_max_amount": [oldbalanceOrg],
    "orig_fraud_count": [0],
    "dest_trans_count": [1],
    "dest_total_amount": [oldbalanceDest],
    "dest_avg_amount": [oldbalanceDest],
    "dest_max_amount": [oldbalanceDest],
    "dest_fraud_count": [0]
})

# 5. Align columns
for col in feature_cols:
    if col not in input_data.columns:
        input_data[col] = 0
input_data = input_data[feature_cols]

# 6. Scale numerical features
num_cols = ["amount","amount_ratio_orig","amount_ratio_dest","oldbalanceOrg","newbalanceOrig",
            "oldbalanceDest","newbalanceDest","orig_trans_count","orig_total_amount","orig_avg_amount",
            "orig_max_amount","orig_fraud_count","dest_trans_count","dest_total_amount","dest_avg_amount",
            "dest_max_amount","dest_fraud_count"]
input_data[num_cols] = scaler.transform(input_data[num_cols])

# 7. Predict fraud probability
fraud_prob = model.predict_proba(input_data)[:,1][0]

st.subheader("Prediction Result")
st.write(f"Fraud Probability: {fraud_prob:.4f}")
st.write("⚠️ High risk of fraud!" if fraud_prob>0.5 else "✅ Transaction likely safe.")
