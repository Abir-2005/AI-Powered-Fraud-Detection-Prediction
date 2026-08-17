"""
Script 02: Data Preprocessing
Financial Fraud Detection Project
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import RobustScaler, LabelEncoder
import joblib
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# 1. LOAD DATA
# ============================================================================

print("="*80)
print("SCRIPT 02: DATA PREPROCESSING")
print("="*80)

import os

file_path = ("D:/AI project (Fraud_Detection_Project)/data/Synthetic_financial_fraud_dataset.csv")

if not os.path.exists(file_path):
    print("❌ Dataset not found!")
    exit()

df = pd.read_csv(file_path)
print(f"\n✅ Loaded data: {df.shape}")

# ============================================================================
# 2. HANDLE MISSING VALUES
# ============================================================================

print("\n" + "-"*80)
print("STEP 1: HANDLE MISSING VALUES")
print("-"*80)

missing_before = df.isnull().sum().sum()
print(f"Missing values before: {missing_before}")

missing_cols = df.isnull().sum()[df.isnull().sum() > 0]

if len(missing_cols) > 0:
    print(f"Columns with missing values:\n{missing_cols}")
    
    # Fill numerical columns with median
    for col in df.select_dtypes(include=['float64', 'int64']).columns:
        if df[col].isnull().sum() > 0:
            df[col].fillna(df[col].median(), inplace=True)
            print(f"  ✅ Filled {col} with median")
    
    # Fill categorical columns with mode
    for col in df.select_dtypes(include=['object']).columns:
        if df[col].isnull().sum() > 0:
            df[col].fillna(df[col].mode()[0], inplace=True)
            print(f"  ✅ Filled {col} with mode")
else:
    print("✅ No missing values to handle")

print(f"Missing values after: {df.isnull().sum().sum()}")

# ============================================================================
# 3. REMOVE DUPLICATES
# ============================================================================

print("\n" + "-"*80)
print("STEP 2: REMOVE DUPLICATES")
print("-"*80)

duplicates = df.duplicated().sum()
print(f"Duplicates found: {duplicates}")

if duplicates > 0:
    df.drop_duplicates(inplace=True)
    print(f"✅ Removed {duplicates} duplicates")

print(f"Shape after: {df.shape}")

# ============================================================================
# 4. CONVERT DATE AND TIME
# ============================================================================

print("\n" + "-"*80)
print("STEP 3: CONVERT DATE/TIME")
print("-"*80)

# Convert date
df['Transaction_Date'] = pd.to_datetime(df['Transaction_Date'])

# Extract time features
df['Transaction_Hour'] = pd.to_datetime(df['Transaction_Time'], format='%H:%M:%S').dt.hour
df['Transaction_Day'] = df['Transaction_Date'].dt.day
df['Transaction_Month'] = df['Transaction_Date'].dt.month
df['Transaction_DayOfWeek'] = df['Transaction_Date'].dt.dayofweek

print("✅ Time features extracted:")
print(df[['Transaction_Date', 'Transaction_Time', 'Transaction_Hour', 
          'Transaction_DayOfWeek']].head())

# ============================================================================
# 5. ENCODE BINARY COLUMNS
# ============================================================================

print("\n" + "-"*80)
print("STEP 4: ENCODE BINARY COLUMNS")
print("-"*80)

binary_cols = ['Is_Weekend', 'Is_Night', 'VPN_Used', 'New_Device']

for col in binary_cols:
    if col in df.columns:
        df[col] = (df[col] == 'Yes').astype(int)
        print(f"  ✅ {col} encoded")

print("✅ Binary columns encoded")

# ============================================================================
# 6. HANDLE OUTLIERS
# ============================================================================

print("\n" + "-"*80)
print("STEP 5: HANDLE OUTLIERS")
print("-"*80)

numerical_cols = ['Amount', 'Merchant_Risk_Score', 'Customer_Risk_Score', 
                  'Login_Attempts', 'Failed_OTP_Attempts',
                  'Previous_Transactions_24h', 'Avg_Transaction_7d',
                  'Time_Since_Last_Transaction_Min', 'Transaction_Distance_km']

for col in numerical_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    
    before = df[(df[col] < lower) | (df[col] > upper)].shape[0]
    df[col] = df[col].clip(lower=lower, upper=upper)
    
    if before > 0:
        print(f"  ✅ {col}: {before} outliers capped")

print("✅ Outliers handled")

# ============================================================================
# 7. SCALE NUMERICAL FEATURES
# ============================================================================

print("\n" + "-"*80)
print("STEP 6: SCALE NUMERICAL FEATURES")
print("-"*80)

scaler = RobustScaler()

scale_cols = ['Amount', 'Merchant_Risk_Score', 'Customer_Risk_Score',
              'Login_Attempts', 'Failed_OTP_Attempts',
              'Previous_Transactions_24h', 'Avg_Transaction_7d',
              'Time_Since_Last_Transaction_Min', 'Transaction_Distance_km']

df[scale_cols] = scaler.fit_transform(df[scale_cols])

print("✅ Features scaled using RobustScaler")

# ============================================================================
# 8. ENCODE CATEGORICAL VARIABLES
# ============================================================================

print("\n" + "-"*80)
print("STEP 7: ENCODE CATEGORICAL VARIABLES")
print("-"*80)

categorical_cols = ['Merchant_Category', 'Payment_Method', 'Device_Type',
                    'Bank_Name', 'Country', 'State', 'City']

label_encoders = {}

for col in categorical_cols:
    if col in df.columns:
        le = LabelEncoder()
        df[f'{col}_Encoded'] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le
        print(f"  ✅ Encoded {col}")

# Drop original categorical columns
df = df.drop(columns=categorical_cols, errors='ignore')

print(f"✅ Final shape: {df.shape}")

# ============================================================================
# 9. SAVE PREPROCESSED DATA
# ============================================================================

print("\n" + "-"*80)
print("SAVING PREPROCESSED DATA")
print("-"*80)

# Save data
df.to_csv('data/processed_data.csv', index=False)
print("✅ Saved processed_data.csv")

# Save scaler
joblib.dump(scaler, 'models/scaler.pkl')
print("✅ Saved scaler.pkl")

# Save label encoders
joblib.dump(label_encoders, 'models/label_encoders.pkl')
print("✅ Saved label_encoders.pkl")

# ============================================================================
# 10. SUMMARY
# ============================================================================

print("\n" + "="*80)
print("PREPROCESSING COMPLETE")
print("="*80)
print(f"\n✅ Final shape: {df.shape}")
print(f"✅ Features: {len(df.columns)}")
print(f"✅ Missing values: {df.isnull().sum().sum()}")
print(f"✅ Duplicates: {df.duplicated().sum()}")

print("\n" + "="*80)
print("END OF SCRIPT 02")
print("="*80)