"""
=========================================================
Script 02 : Data Preprocessing
Financial Fraud Detection Project
=========================================================
"""

# =======================================================
# Import Libraries
# =======================================================

import os
import warnings
import pandas as pd

warnings.filterwarnings("ignore")

# =======================================================
# Create Required Folders
# =======================================================

os.makedirs("data", exist_ok=True)

# =======================================================
# Load Dataset
# =======================================================

print("=" * 70)
print("SCRIPT 02 : DATA PREPROCESSING")
print("=" * 70)

file_path = "D:/AI project (Fraud_Detection_Project)/data/Synthetic_financial_fraud_dataset.csv"

if not os.path.exists(file_path):
    print("❌ Dataset not found!")
    exit()

df = pd.read_csv(file_path)

print(f"\nDataset Loaded Successfully")
print(f"Shape : {df.shape}")

# =======================================================
# Handle Missing Values
# =======================================================

print("\n" + "=" * 70)
print("Handling Missing Values")
print("=" * 70)

# Check missing values before cleaning
missing = df.isnull().sum()

print("\nMissing Values Before Cleaning:")

missing_columns = missing[missing > 0]

if len(missing_columns) == 0:
    print("✅ No missing values found.")
else:
    print(missing_columns)

# -------------------------------------------------------
# Special Handling for Fraud_Type
# -------------------------------------------------------

if "Fraud_Type" in df.columns:

    df["Fraud_Type"] = df["Fraud_Type"].fillna("No Fraud")

    print("\n✅ Filled missing values in Fraud_Type with 'No Fraud'")

# -------------------------------------------------------
# Fill Numerical Columns
# -------------------------------------------------------

num_cols = df.select_dtypes(include=["int64", "float64"]).columns

for col in num_cols:

    if df[col].isnull().sum() > 0:

        median = df[col].median()

        df[col] = df[col].fillna(median)

        print(f"✅ Filled '{col}' using Median")

# -------------------------------------------------------
# Fill Remaining Categorical Columns
# -------------------------------------------------------

cat_cols = df.select_dtypes(include=["object"]).columns

for col in cat_cols:

    if df[col].isnull().sum() > 0:

        mode = df[col].mode()[0]

        df[col] = df[col].fillna(mode)

        print(f"✅ Filled '{col}' using Mode")

# -------------------------------------------------------
# Final Missing Value Check
# -------------------------------------------------------

remaining_missing = df.isnull().sum().sum()

print("\nMissing Values After Cleaning:")

if remaining_missing == 0:
    print("✅ No missing values remaining.")
else:
    print(f"⚠️ Remaining Missing Values: {remaining_missing}")

# =======================================================
# Remove Duplicate Records
# =======================================================

print("\n" + "=" * 70)
print("Removing Duplicate Records")
print("=" * 70)

duplicates = df.duplicated().sum()

print(f"Duplicate Rows : {duplicates}")

if duplicates > 0:

    df.drop_duplicates(inplace=True)

    print(f"Removed {duplicates} duplicate rows.")

else:

    print("No duplicate rows found.")

print(f"New Shape : {df.shape}")

# =======================================================
# Convert Date Column
# =======================================================

print("\n" + "=" * 70)
print("Date Conversion")
print("=" * 70)

df["Transaction_Date"] = pd.to_datetime(df["Transaction_Date"])

print("Transaction_Date converted successfully.")

# =======================================================
# Convert Time Column
# =======================================================

df["Transaction_Time"] = pd.to_datetime(
    df["Transaction_Time"],
    format="%H:%M:%S"
)

# =======================================================
# Create Basic Time Features
# =======================================================

print("\nExtracting Time Features...")

df["Transaction_Hour"] = df["Transaction_Time"].dt.hour

df["Transaction_Day"] = df["Transaction_Date"].dt.day

df["Transaction_Month"] = df["Transaction_Date"].dt.month

df["Transaction_DayOfWeek"] = df["Transaction_Date"].dt.day_name()

print("Time Features Created Successfully.")

# =======================================================
# Encode Yes / No Columns
# =======================================================

print("\n" + "=" * 70)
print("Binary Encoding")
print("=" * 70)

binary_columns = [

    "VPN_Used",

    "New_Device",

    "Is_Weekend",

    "Is_Night",

    "Previous_Fraud"

]

for col in binary_columns:

    if col in df.columns:

        df[col] = df[col].map({

            "Yes":1,

            "No":0

        })

print("Binary Encoding Completed.")

# =======================================================
# Final Dataset Information
# =======================================================

print("\n" + "=" * 70)
print("Processed Dataset Information")
print("=" * 70)

print(f"Rows    : {df.shape[0]}")

print(f"Columns : {df.shape[1]}")

print(f"Missing : {df.isnull().sum().sum()}")

print(f"Duplicate : {df.duplicated().sum()}")

# =======================================================
# Save Dataset
# =======================================================

output_path = "data/processed_data.csv"

df.to_csv(output_path, index=False)

print(f"\nProcessed Dataset Saved Successfully")

print(output_path)

# =======================================================
# End
# =======================================================

print("\n" + "=" * 70)
print("DATA PREPROCESSING COMPLETED")
print("=" * 70)