"""
Script 04: Feature Engineering
Financial Fraud Detection Project
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# 1. LOAD DATA
# ============================================================================

print("="*80)
print("SCRIPT 04: FEATURE ENGINEERING")
print("="*80)

print("⏳ Loading data from 'data/processed_data.csv'...")
df = pd.read_csv('data/processed_data.csv')
print(f"✅ Loaded data successfully. Shape: {df.shape}")

# Safety Fallback: Ensure time flags exist if timestamp is present
if 'Transaction_Hour' not in df.columns and 'Timestamp' in df.columns:
    df['Transaction_Hour'] = pd.to_datetime(df['Timestamp']).dt.hour
if 'Is_Weekend' not in df.columns and 'Timestamp' in df.columns:
    df['Is_Weekend'] = pd.to_datetime(df['Timestamp']).dt.dayofweek.isin([5, 6]).astype(int)

# ============================================================================
# 2. CREATE NEW FEATURES (BEHAVIORAL & RISK-BASED)
# ============================================================================

print("\n" + "-"*80)
print("CREATING NEW FEATURES")
print("-"*80)

# Feature 1: Amount Deviation (Safely handling zeros using a localized variable)
avg_tx_cleaned = df['Avg_Transaction_7d'].replace(0, df['Amount'].mean())
df['Amount_Deviation'] = (df['Amount'] - avg_tx_cleaned) / (avg_tx_cleaned + 1)
print("✅ Created: Amount_Deviation")

# Feature 2: Balance Utilization
df['Balance_Utilization'] = (df['Balance_Before'] - df['Balance_After']) / (df['Balance_Before'] + 1)
print("✅ Created: Balance_Utilization")

# Feature 3: Transaction Frequency
df['Transaction_Frequency'] = df['Previous_Transactions_24h'] / 24
print("✅ Created: Transaction_Frequency")

# Feature 4: Combined Risk Score (Safe mathematical combo of base risk features)
df['Combined_Risk'] = (df['Merchant_Risk_Score'] + df['Customer_Risk_Score']) / 2
print("✅ Created: Combined_Risk")

# Feature 5: High Amount Flag
amount_threshold = df['Amount'].quantile(0.90)
df['Is_High_Amount'] = (df['Amount'] > amount_threshold).astype(int)
print(f"✅ Created: Is_High_Amount (90th pct threshold: {amount_threshold:.2f})")

# Feature 6: Suspicious Device
df['Suspicious_Device'] = ((df['VPN_Used'] == 1) & (df['New_Device'] == 1)).astype(int)
print("✅ Created: Suspicious_Device")

# Feature 7: Login Failure Rate
df['Login_Failure_Rate'] = df['Failed_OTP_Attempts'] / (df['Login_Attempts'] + 1)
print("✅ Created: Login_Failure_Rate")

# Feature 8: Balance Change
df['Balance_Change'] = df['Balance_Before'] - df['Balance_After']
print("✅ Created: Balance_Change")

# Feature 9: Distance Risk
df['Distance_Risk'] = np.where(df['Transaction_Distance_km'] > 1000, 1, 0)
print("✅ Created: Distance_Risk")

# Feature 10: High Risk Interaction
df['High_Risk_Transaction'] = ((df['Merchant_Risk_Score'] > 80) & (df['Customer_Risk_Score'] > 80)).astype(int)
print("✅ Created: High_Risk_Transaction")

# Feature 11: Frequent High Value
freq_threshold = df['Transaction_Frequency'].quantile(0.75)
df['Frequent_High_Value'] = ((df['Is_High_Amount'] == 1) & (df['Transaction_Frequency'] > freq_threshold)).astype(int)
print("✅ Created: Frequent_High_Value")

# Feature 12: Night Transaction (Between 10 PM and 5 AM)
if 'Transaction_Hour' in df.columns:
    df['Night_Transaction'] = ((df['Transaction_Hour'] >= 22) | (df['Transaction_Hour'] <= 5)).astype(int)
    print("✅ Created: Night_Transaction")
else:
    df['Night_Transaction'] = 0

# Feature 13: Weekend Night Interaction
if 'Is_Weekend' in df.columns and 'Transaction_Hour' in df.columns:
    df['Weekend_Night'] = ((df['Is_Weekend'] == 1) & (df['Night_Transaction'] == 1)).astype(int)
    print("✅ Created: Weekend_Night")
else:
    df['Weekend_Night'] = 0

# 🚨 TARGET LEAKAGE GUARD: Drop 'Fraud_Probability' if present in the data matrix
if 'Fraud_Probability' in df.columns:
    df = df.drop(columns=['Fraud_Probability'])
    print("🚨 Removed 'Fraud_Probability' to prevent data leakage.")

print(f"\n✅ Total columns after feature generation: {len(df.columns)}")

# ============================================================================
# 3. SAFE ENCODING PIPELINE
# ============================================================================

print("\n" + "-"*80)
print("SAFE ENCODING PIPELINE")
print("-"*80)

raw_categorical = df.select_dtypes(include=['object', 'category']).columns.tolist()

print("\nUnique Values")

for col in raw_categorical:

    print(f"{col} : {df[col].nunique()}")

# -------------------------------------------------------------
# Remove High Cardinality & Data Leakage Columns
# -------------------------------------------------------------

drop_features = [

    "Transaction_ID",

    "Customer_ID",

    "Merchant_Name",

    "Transaction_Date",

    "Transaction_Time",

    "Currency",

    "Country",

    "Fraud_Type"

]

drop_existing = [

    col for col in drop_features

    if col in df.columns

]

if drop_existing:

    print("\nDropping Columns")

    print(drop_existing)

    df.drop(columns=drop_existing, inplace=True)

# -------------------------------------------------------------
# Encode Remaining Categorical Columns
# -------------------------------------------------------------

categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()

print("\nColumns to Encode")

print(categorical_cols)

if len(categorical_cols) > 0:

    df = pd.get_dummies(

        df,

        columns=categorical_cols,

        drop_first=True

    )

    print("\nOne Hot Encoding Completed.")

else:

    print("\nNo Columns Need Encoding.")

# ============================================================================
# 4. OPTIMIZED FEATURE SCALING
# ============================================================================

print("\n" + "-"*80)
print("SCALING NUMERICAL FEATURES")
print("-"*80)

target_col = 'Fraud_Label'
all_numeric = df.select_dtypes(include=[np.number]).columns.tolist()

if target_col in all_numeric:
    all_numeric.remove(target_col)

# Identify and isolate binary flags so we do not scale 0/1 columns
binary_features = [col for col in all_numeric if df[col].dropna().value_counts().index.isin([0, 1]).all()]
scale_features = [col for col in all_numeric if col not in binary_features]

print(f"⚡ Applying StandardScaler to {len(scale_features)} continuous columns...")
if scale_features:
    scaler = StandardScaler()
    df[scale_features] = scaler.fit_transform(df[scale_features])
    print("✅ Numerical scaling complete.")

# ============================================================================
# 5. EFFICIENT CORRELATION & ANALYSIS
# ============================================================================

print("\n" + "-"*80)
print("FEATURE CORRELATION ANALYSIS")
print("-"*80)

if target_col in df.columns:
    print("⏳ Calculating optimized target correlations...")
    # Calculating correlation ONLY with the target column to save processing memory/time
    target_corr = df.corr()[target_col].sort_values(ascending=False)
    print(f"\nTop 8 Positive Correlations with {target_col}:")
    print(target_corr.head(8))
    print(f"\nTop 4 Negative Correlations with {target_col}:")
    print(target_corr.tail(4))

# ============================================================================
# 6. NON-BLOCKING GRAPH GENERATION (VISUALIZATIONS)
# ============================================================================

print("\n" + "-"*80)
print("GENERATING VISUALIZATIONS (NON-BLOCKING)")
print("-"*80)

# 🎬 1. Continuous Features (Histograms & Boxplots)
print("⏳ Plotting continuous feature distributions & outliers...")
continuous_to_plot = ['Amount_Deviation', 'Balance_Utilization', 'Combined_Risk']
valid_cont = [c for c in continuous_to_plot if c in df.columns]

if valid_cont:
    fig, axes = plt.subplots(2, len(valid_cont), figsize=(14, 8))
    # Ensure axes is 2D even if tracking few features
    if len(valid_cont) == 1:
        axes = np.expand_dims(axes, axis=1)
        
    for idx, col in enumerate(valid_cont):
        sns.histplot(df[col], bins=30, kde=True, ax=axes[0, idx])
        axes[0, idx].set_title(f'{col} Hist')
        
        sns.boxplot(y=df[col], x=df[target_col] if target_col in df.columns else None, ax=axes[1, idx])
        axes[1, idx].set_title(f'{col} Boxplot')

    plt.suptitle('Continuous Engineered Features Analysis', fontsize=14)
    plt.tight_layout()
    plt.savefig('reports/figures/continuous_features_analysis.png', dpi=150) # Optimized DPI for speed
    plt.close('all') # Essential: Prevent terminal freeze
    print("✅ Saved continuous analysis plots.")

# 🎬 2. Binary Flags (Countplots)
print("⏳ Plotting binary interaction charts...")
binary_to_plot = ['High_Risk_Transaction', 'Frequent_High_Value', 'Suspicious_Device']
valid_bin = [b for b in binary_to_plot if b in df.columns]

if valid_bin:
    fig, axes = plt.subplots(1, len(valid_bin), figsize=(14, 4.5))
    if len(valid_bin) == 1:
        axes = [axes]
        
    for idx, col in enumerate(valid_bin):
        sns.countplot(data=df, x=col, hue=target_col if target_col in df.columns else None, ax=axes[idx])
        axes[idx].set_title(f'{col} Fraud Split')

    plt.suptitle('Categorical & Flag Engineered Features Analysis', fontsize=14)
    plt.tight_layout()
    plt.savefig('reports/figures/binary_features_analysis.png', dpi=150)
    plt.close('all') # Essential: Prevent terminal freeze
    print("✅ Saved binary analysis plots.")

# ============================================================================
# 7. EXPORT DATASET TO COMPONENT DESTINATION
# ============================================================================

print("\n" + "-"*80)
print("SAVING ENGINERED FILE")
print("-"*80)

output_path = 'data/feature_engineered_data.csv'
print(f"⏳ Writing processed matrix to '{output_path}'...")
df.to_csv(output_path, index=False)
print(f"✅ Saved clean, engineered dataset!")

# ============================================================================
# 8. PIPELINE SUMMARY
# ============================================================================

print("\n" + "="*80)
print("FEATURE ENGINEERING PROCESS SUCCESSFUL")
print("="*80)
print(f"✅ Final Dataset Matrix Shape: {df.shape}")
print(f"✅ Total Output Columns      : {len(df.columns)}")
print(f"🚀 Ready for Next Pipeline Phase: 05_Model_Training.py")
print("="*80)