"""
===========================================================================
Financial Fraud Detection System
Script 05 : Model Training
===========================================================================

Description:
This script trains multiple Machine Learning models for financial fraud
detection using the processed dataset.

Models:
1. Logistic Regression
2. Decision Tree
3. Random Forest (Hyperparameter Tuned)
4. Gradient Boosting
5. Extra Trees

Outputs:
---------
✔ Best Trained Model
✔ Feature Columns
✔ Standard Scaler
✔ Performance Report
✔ ROC Curve
✔ Precision Recall Curve
✔ Feature Importance
✔ Confusion Matrix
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

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    StratifiedKFold,
    cross_val_score
)

from sklearn.preprocessing import StandardScaler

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

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    ExtraTreesClassifier
)

warnings.filterwarnings("ignore")

# ==========================================================================
# Create Required Folders
# ==========================================================================

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)
os.makedirs("plots", exist_ok=True)

print("=" * 80)
print("FINANCIAL FRAUD DETECTION MODEL TRAINING")
print("=" * 80)

# ==========================================================================
# Load Dataset
# ==========================================================================

DATA_PATH = "data/processed_data.csv"

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"\nDataset not found.\nExpected Location : {DATA_PATH}"
    )

df = pd.read_csv(DATA_PATH)

print("\nDataset Loaded Successfully")
print(f"Dataset Shape : {df.shape}")

# ==========================================================================
# Required Features (Dashboard Compatible)
# ==========================================================================

selected_features = [

    "Amount",
    "Merchant_Risk_Score",
    "Customer_Risk_Score",
    "Login_Attempts",
    "Failed_OTP_Attempts",
    "Previous_Transactions_24h",
    "Avg_Transaction_7d",
    "Time_Since_Last_Transaction_Min",
    "Transaction_Distance_km",
    "VPN_Used",
    "New_Device",
    "Is_Weekend",
    "Is_Night"

]

TARGET = "Fraud_Label"

# ==========================================================================
# Check Missing Columns
# ==========================================================================

missing_columns = [
    col for col in selected_features
    if col not in df.columns
]

if len(missing_columns) > 0:
    raise ValueError(
        f"\nMissing Columns Found:\n{missing_columns}"
    )

if TARGET not in df.columns:
    raise ValueError(
        f"\nTarget Column '{TARGET}' Not Found."
    )

print("\nAll Required Columns Found.")

# ==========================================================================
# Feature Matrix & Target
# ==========================================================================

X = df[selected_features].copy()
y = df[TARGET].copy()

print(f"\nTotal Features : {X.shape[1]}")
print(f"Total Samples  : {len(X)}")

# ==========================================================================
# Train Test Split
# ==========================================================================

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.20,
    random_state=42,
    stratify=y

)

print("\nTrain-Test Split Completed")

print(f"Training Samples : {len(X_train)}")
print(f"Testing Samples  : {len(X_test)}")

# ==========================================================================
# Feature Scaling
# ==========================================================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nFeature Scaling Completed")

# Save Scaler
joblib.dump(
    scaler,
    "models/scaler.pkl"
)

print("Scaler Saved Successfully")

# ==========================================================================
# Save Feature Names
# ==========================================================================

joblib.dump(

    selected_features,

    "models/feature_columns.pkl"

)

print("Feature List Saved Successfully")

# ==========================================================================
# Initialize Models
# ==========================================================================

models = {

    "Logistic Regression": LogisticRegression(
        random_state=42,
        max_iter=1000
    ),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "Gradient Boosting": GradientBoostingClassifier(
        random_state=42
    ),

    "Extra Trees": ExtraTreesClassifier(
        random_state=42,
        n_estimators=200
    )

}

print("\nModels Initialized Successfully")

print("=" * 80)
print("PART 1 COMPLETED SUCCESSFULLY")
print("=" * 80)

# ==========================================================================
# PART 2 : Model Training & Evaluation
# ==========================================================================

print("\n" + "=" * 80)
print("MODEL TRAINING STARTED")
print("=" * 80)

performance = []

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

best_model = None
best_model_name = ""
best_accuracy = 0

# ==========================================================================
# Train Basic Models
# ==========================================================================

for model_name, model in models.items():

    print(f"\nTraining {model_name}...")

    # Logistic Regression needs scaled data
    if model_name == "Logistic Regression":
        X_train_used = X_train_scaled
        X_test_used = X_test_scaled
    else:
        X_train_used = X_train
        X_test_used = X_test

    model.fit(X_train_used, y_train)

    y_pred = model.predict(X_test_used)

    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test_used)[:, 1]
    else:
        y_prob = None

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    if y_prob is not None:
        auc = roc_auc_score(y_test, y_prob)
    else:
        auc = np.nan

    # Cross Validation

    if model_name == "Logistic Regression":
        cv_score = cross_val_score(
            model,
            X_train_scaled,
            y_train,
            cv=cv,
            scoring="accuracy"
        ).mean()
    else:
        cv_score = cross_val_score(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring="accuracy"
        ).mean()

    performance.append({

        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC AUC": auc,
        "Cross Validation": cv_score

    })

    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")
    print(f"ROC AUC  : {auc:.4f}")
    print(f"CV Score : {cv_score:.4f}")

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = model
        best_model_name = model_name

# ==========================================================================
# Hyperparameter Tuning (Random Forest)
# ==========================================================================

print("\n" + "=" * 80)
print("HYPERPARAMETER TUNING : RANDOM FOREST")
print("=" * 80)

rf = RandomForestClassifier(random_state=42)

param_grid = {

    "n_estimators": [100, 200],

    "max_depth": [5, 10, None],

    "min_samples_split": [2, 5],

    "min_samples_leaf": [1, 2]

}

grid = GridSearchCV(

    estimator=rf,

    param_grid=param_grid,

    cv=5,

    scoring="accuracy",

    n_jobs=-1

)

grid.fit(X_train, y_train)

best_rf = grid.best_estimator_

print("\nBest Parameters")
print(grid.best_params_)

rf_pred = best_rf.predict(X_test)

rf_prob = best_rf.predict_proba(X_test)[:, 1]

rf_accuracy = accuracy_score(y_test, rf_pred)

rf_precision = precision_score(y_test, rf_pred)

rf_recall = recall_score(y_test, rf_pred)

rf_f1 = f1_score(y_test, rf_pred)

rf_auc = roc_auc_score(y_test, rf_prob)

rf_cv = cross_val_score(

    best_rf,

    X_train,

    y_train,

    cv=cv,

    scoring="accuracy"

).mean()

performance.append({

    "Model": "Random Forest (Tuned)",

    "Accuracy": rf_accuracy,

    "Precision": rf_precision,

    "Recall": rf_recall,

    "F1 Score": rf_f1,

    "ROC AUC": rf_auc,

    "Cross Validation": rf_cv

})

print(f"\nAccuracy : {rf_accuracy:.4f}")
print(f"Precision: {rf_precision:.4f}")
print(f"Recall   : {rf_recall:.4f}")
print(f"F1 Score : {rf_f1:.4f}")
print(f"ROC AUC  : {rf_auc:.4f}")
print(f"CV Score : {rf_cv:.4f}")

if rf_accuracy > best_accuracy:

    best_accuracy = rf_accuracy

    best_model = best_rf

    best_model_name = "Random Forest (Tuned)"

# ==========================================================================
# Performance Report
# ==========================================================================

performance_df = pd.DataFrame(performance)

performance_df = performance_df.sort_values(

    by="Accuracy",

    ascending=False

)

performance_df.to_csv(

    "reports/Model_Performance.csv",

    index=False

)

print("\n" + "=" * 80)
print("MODEL PERFORMANCE")
print("=" * 80)

print(performance_df)

print("\nBest Model :", best_model_name)

print(f"Accuracy   : {best_accuracy:.4f}")

print("=" * 80)
print("PART 2 COMPLETED SUCCESSFULLY")
print("=" * 80)

# ==========================================================================
# PART 3 : Save Best Model & Generate Evaluation Reports
# ==========================================================================

print("\n" + "=" * 80)
print("GENERATING REPORTS")
print("=" * 80)

# --------------------------------------------------------------------------
# Select Correct Test Data
# --------------------------------------------------------------------------

if best_model_name == "Logistic Regression":
    X_test_final = X_test_scaled
else:
    X_test_final = X_test

# Predictions
y_pred = best_model.predict(X_test_final)

if hasattr(best_model, "predict_proba"):
    y_prob = best_model.predict_proba(X_test_final)[:, 1]
else:
    y_prob = None

# ==========================================================================
# Classification Report
# ==========================================================================

report = classification_report(
    y_test,
    y_pred
)

print("\nClassification Report\n")
print(report)

with open("reports/classification_report.txt", "w") as f:
    f.write(report)

# ==========================================================================
# Confusion Matrix
# ==========================================================================

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))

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

    fpr, tpr, _ = roc_curve(
        y_test,
        y_prob
    )

    auc = roc_auc_score(
        y_test,
        y_prob
    )

    plt.figure(figsize=(6,5))

    plt.plot(
        fpr,
        tpr,
        label=f"AUC = {auc:.4f}"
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

    precision, recall, _ = precision_recall_curve(
        y_test,
        y_prob
    )

    ap = average_precision_score(
        y_test,
        y_prob
    )

    plt.figure(figsize=(6,5))

    plt.plot(
        recall,
        precision,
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
# Feature Importance
# ==========================================================================

if hasattr(best_model, "feature_importances_"):

    importance = pd.DataFrame({

        "Feature": selected_features,

        "Importance": best_model.feature_importances_

    })

    importance = importance.sort_values(

        by="Importance",

        ascending=False

    )

    plt.figure(figsize=(10,6))

    sns.barplot(

        data=importance,

        x="Importance",

        y="Feature"

    )

    plt.title("Feature Importance")

    plt.tight_layout()

    plt.savefig(

        "plots/feature_importance.png",

        dpi=300

    )

    plt.close()

    importance.to_csv(

        "reports/Feature_Importance.csv",

        index=False

    )

    print("Feature Importance Saved")

# ==========================================================================
# Save Best Model
# ==========================================================================

joblib.dump(

    best_model,

    "models/best_model.pkl"

)

print("Best Model Saved")

# ==========================================================================
# Final Summary
# ==========================================================================

print("\n" + "=" * 80)
print("MODEL TRAINING COMPLETED SUCCESSFULLY")
print("=" * 80)

print(f"Best Model : {best_model_name}")
print(f"Accuracy   : {best_accuracy:.4f}")

print("\nGenerated Files")

print("---------------------------")

print("models/best_model.pkl")
print("models/scaler.pkl")
print("models/feature_columns.pkl")

print("reports/Model_Performance.csv")
print("reports/classification_report.txt")

if hasattr(best_model, "feature_importances_"):
    print("reports/Feature_Importance.csv")

print("plots/confusion_matrix.png")

if y_prob is not None:
    print("plots/roc_curve.png")
    print("plots/precision_recall_curve.png")

print("=" * 80)