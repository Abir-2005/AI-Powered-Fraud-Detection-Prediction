"""
===========================================================================
Financial Fraud Detection System
Script 07 : Prediction System
===========================================================================

This script loads the trained model and predicts fraud on new transactions.
"""

import os
import joblib
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

print("="*80)
print("FINANCIAL FRAUD DETECTION PREDICTION SYSTEM")
print("="*80)

# ============================================================
# Load Saved Files
# ============================================================

MODEL_PATH = "models/best_model.pkl"
SCALER_PATH = "models/scaler.pkl"
FEATURE_PATH = "models/feature_columns.pkl"

for file in [MODEL_PATH, SCALER_PATH, FEATURE_PATH]:

    if not os.path.exists(file):

        raise FileNotFoundError(file)

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
feature_columns = joblib.load(FEATURE_PATH)

print("\nModel Loaded Successfully")
print("Scaler Loaded Successfully")
print("Feature Columns Loaded")

print(f"Total Features : {len(feature_columns)}")

# ============================================================
# Risk Level Function
# ============================================================

def risk_level(prob):

    if prob < 0.30:
        return "LOW"

    elif prob < 0.60:
        return "MEDIUM"

    else:
        return "HIGH"

# ============================================================
# Prediction Function
# ============================================================

def predict_transaction(input_dict):

    df = pd.DataFrame([input_dict])

    # Add missing columns

    for col in feature_columns:

        if col not in df.columns:

            df[col] = 0

    df = df[feature_columns]

    model_name = type(model).__name__

    if model_name == "LogisticRegression":

        df = scaler.transform(df)

    prediction = model.predict(df)[0]

    probability = model.predict_proba(df)[0][1]

    return prediction, probability, risk_level(probability)

print("\nPrediction Engine Ready")

print("="*80)
print("PART 1 COMPLETED SUCCESSFULLY")
print("="*80)

# ============================================================
# Demo : High Risk Transaction
# ============================================================

print("\n" + "="*80)
print("SINGLE TRANSACTION PREDICTION")
print("="*80)

high_risk = {

    "Amount":150000,
    "Merchant_Risk_Score":95,
    "Customer_Risk_Score":90,
    "Login_Attempts":5,
    "Failed_OTP_Attempts":4,
    "Previous_Transactions_24h":1,
    "Avg_Transaction_7d":2000,
    "Time_Since_Last_Transaction_Min":2,
    "Transaction_Distance_km":1800,
    "VPN_Used":1,
    "New_Device":1,
    "Balance_Before":200000,
    "Balance_After":50000

}

pred, prob, risk = predict_transaction(high_risk)

print("\nHigh Risk Transaction")
print("-------------------------")
print("Prediction :", "FRAUD" if pred==1 else "LEGIT")
print(f"Probability : {prob:.4f}")
print("Risk Level :", risk)

# ============================================================
# Demo : Low Risk Transaction
# ============================================================

low_risk = {

    "Amount":500,
    "Merchant_Risk_Score":10,
    "Customer_Risk_Score":15,
    "Login_Attempts":1,
    "Failed_OTP_Attempts":0,
    "Previous_Transactions_24h":5,
    "Avg_Transaction_7d":450,
    "Time_Since_Last_Transaction_Min":120,
    "Transaction_Distance_km":5,
    "VPN_Used":0,
    "New_Device":0,
    "Balance_Before":60000,
    "Balance_After":59500

}

pred, prob, risk = predict_transaction(low_risk)

print("\nLow Risk Transaction")
print("-------------------------")
print("Prediction :", "FRAUD" if pred==1 else "LEGIT")
print(f"Probability : {prob:.4f}")
print("Risk Level :", risk)

# ============================================================
# Batch Prediction
# ============================================================

print("\n" + "="*80)
print("BATCH PREDICTION")
print("="*80)

batch = pd.DataFrame([high_risk, low_risk])

for col in feature_columns:

    if col not in batch.columns:

        batch[col] = 0

batch = batch[feature_columns]

if type(model).__name__ == "LogisticRegression":

    batch_scaled = scaler.transform(batch)

else:

    batch_scaled = batch

batch["Prediction"] = model.predict(batch_scaled)

batch["Probability"] = model.predict_proba(batch_scaled)[:,1]

batch["Risk_Level"] = batch["Probability"].apply(risk_level)

batch.to_csv(
    "data/prediction_results.csv",
    index=False
)

print(batch[["Prediction","Probability","Risk_Level"]])

print("\nPrediction Results Saved Successfully")
print("File : data/prediction_results.csv")

# ============================================================
# Finished
# ============================================================

print("\n" + "="*80)
print("PREDICTION SYSTEM COMPLETED SUCCESSFULLY")
print("="*80)

print("\nGenerated File")

print("----------------------------")
print("data/prediction_results.csv")

print("="*80)