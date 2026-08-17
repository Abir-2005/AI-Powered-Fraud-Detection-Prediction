"""
=========================================================
Script 03 : Exploratory Data Analysis (EDA)
Financial Fraud Detection Project
=========================================================
"""

# =========================================================
# Import Libraries
# =========================================================

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

# Plot Style
plt.style.use("ggplot")
sns.set_style("whitegrid")
sns.set_palette("Set2")

# =========================================================
# Create Reports Folder
# =========================================================

os.makedirs("reports", exist_ok=True)
os.makedirs("reports/figures", exist_ok=True)

# =========================================================
# Load Dataset
# =========================================================

print("="*80)
print("SCRIPT 03 : EXPLORATORY DATA ANALYSIS")
print("="*80)

file_path = r"D:/AI project (Fraud_Detection_Project)/data/processed_data.csv"

if not os.path.exists(file_path):
    print("Dataset Not Found!")
    exit()

df = pd.read_csv(file_path)

print("\nDataset Loaded Successfully")
print(f"Rows    : {df.shape[0]}")
print(f"Columns : {df.shape[1]}")

# =========================================================
# 1. BASIC INFORMATION
# =========================================================

print("\n"+"="*80)
print("1. BASIC INFORMATION")
print("="*80)

print("\nDataset Info:")
print(df.info())

print("\nMissing Values:")
missing = df.isnull().sum()
missing = missing[missing>0]
if len(missing)==0:
    print("✅ No Missing Values Found.")
else:
    print(missing)

print(f"\nDuplicate Rows : {df.duplicated().sum()}")

# =========================================================
# 2. TARGET DISTRIBUTION
# =========================================================

print("\n"+"="*80)
print("2. TARGET DISTRIBUTION")
print("="*80)

target = df["Fraud_Label"].value_counts()
percentage = round(df["Fraud_Label"].value_counts(normalize=True)*100,2)

print(f"Legit : {target[0]:,} ({percentage[0]:.2f}%)")
print(f"Fraud : {target[1]:,} ({percentage[1]:.2f}%)")

# Bar Chart
plt.figure(figsize=(8,5))
sns.countplot(x="Fraud_Label", data=df)
plt.title("Fraud Label Distribution", fontsize=14)
plt.xlabel("Fraud Label (0=Legit, 1=Fraud)")
plt.ylabel("Count")

for i, v in enumerate(target.values):
    plt.text(i, v + 10, str(v), ha='center', fontweight='bold')

plt.savefig("reports/figures/01_Fraud_Distribution.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

# Pie Chart
plt.figure(figsize=(7,7))
plt.pie(
    target,
    labels=["Legitimate", "Fraud"],
    autopct="%1.1f%%",
    startangle=90,
    explode=(0, 0.1),
    colors=['#2ecc71', '#e74c3c'],
    textprops={'fontsize': 12}
)
plt.title("Fraud Percentage", fontsize=14)
plt.savefig("reports/figures/02_Fraud_Percentage.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

# =========================================================
# 3. NUMERICAL FEATURES ANALYSIS
# =========================================================

print("\n"+"="*80)
print("3. NUMERICAL FEATURES ANALYSIS")
print("="*80)

numerical = df.select_dtypes(include=np.number).columns.tolist()
print(f"Numerical Features: {numerical}")

# Statistical Summary
print("\nStatistical Summary:")
print(df.describe().T)

# =========================================================
# 4. FRAUD VS AMOUNT
# =========================================================

print("\n"+"="*80)
print("4. FRAUD VS AMOUNT")
print("="*80)

plt.figure(figsize=(12,5))

# Boxplot
plt.subplot(1,2,1)
sns.boxplot(x="Fraud_Label", y="Amount", data=df)
plt.title("Transaction Amount: Fraud vs Legit", fontsize=12)
plt.xlabel("Fraud Label")
plt.ylabel("Amount")

# Violin Plot
plt.subplot(1,2,2)
sns.violinplot(x="Fraud_Label", y="Amount", data=df)
plt.title("Amount Distribution: Fraud vs Legit", fontsize=12)
plt.xlabel("Fraud Label")
plt.ylabel("Amount")

plt.tight_layout()
plt.savefig("reports/figures/03_Amount_Vs_Fraud.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

avg_fraud = df[df['Fraud_Label']==1]['Amount'].mean()
avg_legit = df[df['Fraud_Label']==0]['Amount'].mean()
print(f"Avg Fraud Amount: ₹{avg_fraud:,.2f}")
print(f"Avg Legit Amount: ₹{avg_legit:,.2f}")

# =========================================================
# 5. KEY FEATURES VS FRAUD
# =========================================================

print("\n"+"="*80)
print("5. KEY FEATURES VS FRAUD")
print("="*80)

key_features = [
    "Merchant_Risk_Score",
    "Customer_Risk_Score",
    "Login_Attempts",
    "Failed_OTP_Attempts"
]

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.flatten()

for idx, col in enumerate(key_features):
    if col in df.columns:
        sns.boxplot(x="Fraud_Label", y=col, data=df, ax=axes[idx])
        axes[idx].set_title(f"{col} vs Fraud", fontsize=12)
        axes[idx].set_xlabel("Fraud Label")
        axes[idx].set_ylabel(col)

plt.tight_layout()
plt.savefig("reports/figures/04_Key_Features_Vs_Fraud.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

# =========================================================
# 6. CATEGORICAL FEATURES - TOP 3
# =========================================================

print("\n"+"="*80)
print("6. TOP CATEGORICAL FEATURES VS FRAUD")
print("="*80)

# Only top 3 most important categorical features
cat_features = [
    ("Payment_Method", "Payment Method"),
    ("Merchant_Category", "Merchant Category"),
    ("Device_Type", "Device Type")
]

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

for idx, (col, title) in enumerate(cat_features):
    if col in df.columns:
        # Get top categories
        top_cats = df[df['Fraud_Label']==1][col].value_counts().head(5).index
        temp_df = df[df[col].isin(top_cats)]
        
        sns.countplot(
            data=temp_df,
            x=col,
            hue="Fraud_Label",
            ax=axes[idx]
        )
        axes[idx].set_title(f"Fraud by {title}", fontsize=12)
        axes[idx].set_xlabel(title)
        axes[idx].set_ylabel("Count")
        axes[idx].tick_params(axis='x', rotation=25)
        axes[idx].legend(title="Fraud", labels=["Legit", "Fraud"])

plt.tight_layout()
plt.savefig("reports/figures/05_Top_Categorical_Vs_Fraud.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

# =========================================================
# 7. TIME ANALYSIS - HOUR AND DAY
# =========================================================

print("\n"+"="*80)
print("7. TIME ANALYSIS")
print("="*80)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Hour
if "Transaction_Hour" in df.columns:
    sns.countplot(
        data=df,
        x="Transaction_Hour",
        hue="Fraud_Label",
        ax=axes[0]
    )
    axes[0].set_title("Fraud by Hour of Day", fontsize=12)
    axes[0].set_xlabel("Hour")
    axes[0].set_ylabel("Count")
    axes[0].legend(title="Fraud", labels=["Legit", "Fraud"])

# Day of Week
if "Transaction_DayOfWeek" in df.columns:
    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    sns.countplot(
        data=df,
        x="Transaction_DayOfWeek",
        hue="Fraud_Label",
        ax=axes[1]
    )
    axes[1].set_title("Fraud by Day of Week", fontsize=12)
    axes[1].set_xlabel("Day")
    axes[1].set_ylabel("Count")
    axes[1].set_xticklabels(days)
    axes[1].legend(title="Fraud", labels=["Legit", "Fraud"])

plt.tight_layout()
plt.savefig("reports/figures/06_Time_Analysis.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

if "Transaction_Hour" in df.columns:
    peak_hour = df[df["Fraud_Label"]==1]["Transaction_Hour"].mode()[0]
    print(f"Peak Fraud Hour: {peak_hour}:00")

# =========================================================
# 8. FRAUD TYPES
# =========================================================

if "Fraud_Type" in df.columns:
    print("\n"+"="*80)
    print("8. FRAUD TYPES")
    print("="*80)
    
    fraud_types = df[df["Fraud_Label"]==1]["Fraud_Type"].value_counts()
    print(fraud_types)
    
    plt.figure(figsize=(10,6))
    sns.barplot(x=fraud_types.index, y=fraud_types.values)
    plt.title("Fraud Type Distribution", fontsize=14)
    plt.xlabel("Fraud Type")
    plt.ylabel("Count")
    plt.xticks(rotation=30)
    
    for i, v in enumerate(fraud_types.values):
        plt.text(i, v + 0.5, str(v), ha='center', fontweight='bold')
    
    plt.savefig("reports/figures/07_Fraud_Types.png", dpi=300, bbox_inches="tight")
    plt.show()
    plt.close()

# =========================================================
# 9. CORRELATION HEATMAP (Compact)
# =========================================================

print("\n"+"="*80)
print("9. CORRELATION ANALYSIS")
print("="*80)

# Select only important numerical features
important_cols = [
    'Amount', 'Merchant_Risk_Score', 'Customer_Risk_Score',
    'Login_Attempts', 'Failed_OTP_Attempts',
    'Previous_Transactions_24h', 'Avg_Transaction_7d',
    'Fraud_Probability', 'Fraud_Label'
]

available_cols = [col for col in important_cols if col in df.columns]
corr = df[available_cols].corr()

plt.figure(figsize=(10, 8))
sns.heatmap(
    corr,
    cmap="coolwarm",
    annot=True,
    fmt='.2f',
    linewidths=0.5,
    square=True
)
plt.title("Correlation Heatmap (Key Features)", fontsize=14)
plt.tight_layout()
plt.savefig("reports/figures/08_Correlation_Heatmap.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

# Correlation with Fraud Label
print("\nCorrelation with Fraud_Label:")
if "Fraud_Label" in corr.columns:
    print(corr["Fraud_Label"].sort_values(ascending=False))

# =========================================================
# 10. BUSINESS INSIGHTS SUMMARY
# =========================================================

print("\n"+"="*80)
print("10. BUSINESS INSIGHTS")
print("="*80)

fraud_rate = df["Fraud_Label"].mean()*100

print(f"\n📊 Total Transactions : {len(df):,}")
print(f"🎯 Fraud Transactions : {df['Fraud_Label'].sum():,}")
print(f"📈 Fraud Rate : {fraud_rate:.2f}%")
print(f"💰 Avg Transaction Amount : ₹{df['Amount'].mean():,.2f}")
print(f"💰 Avg Fraud Amount : ₹{df[df['Fraud_Label']==1]['Amount'].mean():,.2f}")
print(f"💰 Avg Legit Amount : ₹{df[df['Fraud_Label']==0]['Amount'].mean():,.2f}")

# Highest Risk Categories
if "Payment_Method" in df.columns:
    top_payment = df[df["Fraud_Label"]==1]["Payment_Method"].value_counts().idxmax()
    print(f"\n⚠️ Highest Risk Payment Method : {top_payment}")

if "Merchant_Category" in df.columns:
    top_merchant = df[df["Fraud_Label"]==1]["Merchant_Category"].value_counts().idxmax()
    print(f"⚠️ Highest Risk Merchant Category : {top_merchant}")

if "Device_Type" in df.columns:
    top_device = df[df["Fraud_Label"]==1]["Device_Type"].value_counts().idxmax()
    print(f"⚠️ Highest Risk Device : {top_device}")

if "Transaction_Hour" in df.columns:
    peak_hour = df[df["Fraud_Label"]==1]["Transaction_Hour"].mode()[0]
    print(f"⚠️ Peak Fraud Hour : {peak_hour}:00")

if "Fraud_Type" in df.columns:
    top_fraud = df[df["Fraud_Label"]==1]["Fraud_Type"].value_counts().idxmax()
    print(f"⚠️ Most Common Fraud Type : {top_fraud}")

# =========================================================
# 11. SAVE SUMMARY REPORTS
# =========================================================

summary = pd.DataFrame({
    "Legitimate": df[df["Fraud_Label"]==0].count(),
    "Fraud": df[df["Fraud_Label"]==1].count()
})
summary.to_csv("reports/Fraud_Summary.csv")

dataset_summary = pd.DataFrame({
    "Rows": [df.shape[0]],
    "Columns": [df.shape[1]],
    "Missing Values": [df.isnull().sum().sum()],
    "Duplicate Rows": [df.duplicated().sum()],
    "Fraud Rate (%)": [round(fraud_rate, 2)]
})
dataset_summary.to_csv("reports/Dataset_Summary.csv", index=False)

# =========================================================
# FINAL REPORT
# =========================================================

print("\n" + "=" * 80)
print("✅ EDA COMPLETED SUCCESSFULLY")
print("=" * 80)

print("\n📁 Generated Files:")
print("-" * 40)
print("1. 01_Fraud_Distribution.png")
print("2. 02_Fraud_Percentage.png")
print("3. 03_Amount_Vs_Fraud.png")
print("4. 04_Key_Features_Vs_Fraud.png")
print("5. 05_Top_Categorical_Vs_Fraud.png")
print("6. 06_Time_Analysis.png")
print("7. 07_Fraud_Types.png")
print("8. 08_Correlation_Heatmap.png")
print("9. Fraud_Summary.csv")
print("10. Dataset_Summary.csv")

print("\n📂 All files saved in:")
print("   reports/")
print("   reports/figures/")

print("\n" + "=" * 80)
print("SCRIPT 03 COMPLETED SUCCESSFULLY")
print("=" * 80)