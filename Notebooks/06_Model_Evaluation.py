"""
===========================================================================
Financial Fraud Detection System
Script 06 : Model Evaluation
===========================================================================

Description:
------------
This script loads the trained model and evaluates its performance using
the saved scaler and feature columns.

Outputs:
---------
✔ Accuracy
✔ Precision
✔ Recall
✔ F1 Score
✔ ROC AUC
✔ Confusion Matrix
✔ ROC Curve
✔ Precision-Recall Curve
✔ Classification Report
✔ Evaluation Summary CSV
=========================================================================== 
"""

# ==========================================================================
# Import Libraries
# ==========================================================================

import os
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve,
    average_precision_score
)

warnings.filterwarnings("ignore")

# ==========================================================================
# Create Required Folders
# ==========================================================================

os.makedirs("reports", exist_ok=True)
os.makedirs("plots", exist_ok=True)

print("=" * 80)
print("FINANCIAL FRAUD DETECTION MODEL EVALUATION")
print("=" * 80)

# ==========================================================================
# Load Dataset
# ==========================================================================

DATA_PATH = "data/processed_data.csv"

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"Dataset not found at {DATA_PATH}"
    )

df = pd.read_csv(DATA_PATH)

print("\nDataset Loaded Successfully")
print(f"Dataset Shape : {df.shape}")

# ==========================================================================
# Load Saved Files
# ==========================================================================

MODEL_PATH = "models/best_model.pkl"
SCALER_PATH = "models/scaler.pkl"
FEATURE_PATH = "models/feature_columns.pkl"

for file in [MODEL_PATH, SCALER_PATH, FEATURE_PATH]:
    if not os.path.exists(file):
        raise FileNotFoundError(f"Missing File : {file}")

best_model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
selected_features = joblib.load(FEATURE_PATH)

print("\nSaved Model Loaded")
print("Scaler Loaded")
print("Feature Columns Loaded")

# ==========================================================================
# Target Column
# ==========================================================================

TARGET = "Fraud_Label"

if TARGET not in df.columns:
    raise ValueError(f"{TARGET} column not found.")

# ==========================================================================
# Prepare Features
# ==========================================================================

X = df[selected_features].copy()
y = df[TARGET].copy()

print(f"\nTotal Features : {X.shape[1]}")
print(f"Total Samples  : {len(X)}")

# ==========================================================================
# Train-Test Split
# ==========================================================================

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.20,

    random_state=42,

    stratify=y

)

print("\nTrain-Test Split Completed")

# ==========================================================================
# Scale Test Data
# ==========================================================================

X_test_scaled = scaler.transform(X_test)

# ==========================================================================
# Detect Model Type
# ==========================================================================

model_name = type(best_model).__name__

print(f"\nLoaded Model : {model_name}")

# Logistic Regression uses scaled data
if model_name == "LogisticRegression":
    X_eval = X_test_scaled
else:
    X_eval = X_test

print("=" * 80)
print("PART 1 COMPLETED SUCCESSFULLY")
print("=" * 80)

# ==========================================================================
# PART 2 : Model Evaluation
# ==========================================================================

print("\n" + "=" * 80)
print("MODEL EVALUATION STARTED")
print("=" * 80)

# ==========================================================================
# Prediction
# ==========================================================================

y_pred = best_model.predict(X_eval)

if hasattr(best_model, "predict_proba"):
    y_prob = best_model.predict_proba(X_eval)[:, 1]
else:
    y_prob = None

# ==========================================================================
# Calculate Metrics
# ==========================================================================

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

if y_prob is not None:
    roc_auc = roc_auc_score(y_test, y_prob)
else:
    roc_auc = np.nan

print(f"\nAccuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")
print(f"ROC AUC   : {roc_auc:.4f}")

# ==========================================================================
# Classification Report
# ==========================================================================

report = classification_report(
    y_test,
    y_pred,
    zero_division=0
)

print("\nClassification Report\n")
print(report)

with open("reports/classification_report.txt", "w") as f:
    f.write(report)

# ==========================================================================
# Save Evaluation Summary
# ==========================================================================

summary = pd.DataFrame({
    "Metric": [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC AUC"
    ],
    "Value": [
        accuracy,
        precision,
        recall,
        f1,
        roc_auc
    ]
})

summary.to_csv(
    "reports/Evaluation_Summary.csv",
    index=False
)

print("\nEvaluation Summary Saved")

# ==========================================================================
# Confusion Matrix
# ==========================================================================

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6,5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.tight_layout()

plt.savefig(
    "plots/confusion_matrix.png",
    dpi=300
)

plt.close()

print("Confusion Matrix Saved")

# ==========================================================================
# ROC Curve
# ==========================================================================

if y_prob is not None:

    fpr, tpr, _ = roc_curve(y_test, y_prob)

    plt.figure(figsize=(6,5))

    plt.plot(
        fpr,
        tpr,
        label=f"AUC = {roc_auc:.4f}"
    )

    plt.plot(
        [0,1],
        [0,1],
        linestyle="--"
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        "plots/roc_curve.png",
        dpi=300
    )

    plt.close()

    print("ROC Curve Saved")

# ==========================================================================
# Precision Recall Curve
# ==========================================================================

if y_prob is not None:

    p, r, _ = precision_recall_curve(
        y_test,
        y_prob
    )

    ap = average_precision_score(
        y_test,
        y_prob
    )

    plt.figure(figsize=(6,5))

    plt.plot(
        r,
        p,
        label=f"AP = {ap:.4f}"
    )

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision Recall Curve")

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        "plots/precision_recall_curve.png",
        dpi=300
    )

    plt.close()

    print("Precision Recall Curve Saved")

# ==========================================================================
# Finished
# ==========================================================================

print("\n" + "=" * 80)
print("MODEL EVALUATION COMPLETED SUCCESSFULLY")
print("=" * 80)

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")

print("\nGenerated Files")

print("-----------------------------")
print("reports/classification_report.txt")
print("reports/Evaluation_Summary.csv")
print("plots/confusion_matrix.png")
print("plots/roc_curve.png")
print("plots/precision_recall_curve.png")

print("=" * 80)