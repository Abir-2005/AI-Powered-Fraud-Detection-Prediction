# 🛡️ AI-Powered Financial Fraud Detection System

An end-to-end Machine Learning project for detecting fraudulent financial transactions using data analysis, feature engineering, predictive modeling, and an interactive Streamlit dashboard.

---

# 📌 Project Overview

Financial fraud has become one of the biggest challenges for banks and online payment platforms. This project builds a complete Machine Learning pipeline capable of identifying suspicious financial transactions using multiple predictive models and an interactive dashboard.

The project covers the entire workflow:

- Data Understanding
- Data Preprocessing
- Exploratory Data Analysis (EDA)
- Feature Engineering
- Model Training
- Model Evaluation
- Fraud Prediction
- Interactive Streamlit Dashboard

---

# 🎯 Objectives

- Detect fraudulent financial transactions
- Perform complete data preprocessing
- Generate useful fraud-related insights
- Train multiple Machine Learning models
- Compare model performance
- Predict fraud probability in real time
- Build a user-friendly dashboard

---

# 📂 Dataset Information

**Dataset Name**

Synthetic Financial Fraud Dataset

### Dataset Size

- Total Records : **5,000**
- Original Features : **37**
- Engineered Features : **13**
- Target Variable : **Fraud_Label**

The dataset contains transaction-related information such as:

- Transaction Amount
- Merchant Risk Score
- Customer Risk Score
- Login Attempts
- Failed OTP Attempts
- Previous Transactions
- Average Transaction Amount
- Transaction Distance
- VPN Usage
- New Device Detection
- Weekend Transactions
- Fraud Label

---

# 🧠 Machine Learning Pipeline

The complete workflow consists of seven independent modules.

## 01. Data Understanding

- Dataset inspection
- Missing value analysis
- Duplicate detection
- Data type analysis
- Statistical summary

---

## 02. Data Preprocessing

- Missing value handling
- Duplicate removal
- Data cleaning
- Feature selection
- Dataset preparation

---

## 03. Exploratory Data Analysis

Visualizations include:

- Fraud Distribution
- Fraud Percentage
- Amount vs Fraud
- Key Features vs Fraud
- Top Fraud Categories
- Fraud by Time
- Correlation Heatmap
- Continuous Feature Analysis
- Binary Feature Analysis

---

## 04. Feature Engineering

Created additional fraud-related features including:

- Amount Deviation
- Balance Utilization
- Transaction Frequency
- Combined Risk Score
- High Amount Flag
- Suspicious Device
- Login Failure Rate
- Balance Change
- Distance Risk
- High Risk Transaction
- Frequent High Value
- Night Transaction
- Weekend Transaction

---

## 05. Model Training

The following Machine Learning algorithms were trained:

- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting
- Extra Trees

Model comparison includes:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC
- Cross Validation

The best-performing model is automatically saved.

---

## 06. Model Evaluation

Generated evaluation reports:

- Classification Report
- Confusion Matrix
- ROC Curve
- Precision-Recall Curve
- Feature Importance
- Performance Metrics

---

## 07. Prediction System

Supports:

- Single Transaction Prediction
- Batch Prediction
- Fraud Probability
- Risk Level Classification

Prediction results are automatically exported as CSV.

---

# 📊 Dashboard Features

The project includes an interactive Streamlit dashboard.

### Dashboard

- Dataset Overview
- Fraud Statistics
- Interactive Charts
- Fraud Distribution
- Payment Method Analysis

### Prediction

- Real-time Fraud Prediction
- Fraud Probability
- Risk Level
- Transaction Summary

### Model Performance

- Model Comparison
- Classification Report
- ROC Curve
- Confusion Matrix
- Feature Importance

### Data Explorer

- Dataset Preview
- Fraud Filtering
- Download Filtered Data

---

# 📁 Project Structure

```text
Fraud_Detection_Project/
│
├── data/
│   ├── processed_data.csv
│   ├── feature_engineered_data.csv
│   ├── prediction_results.csv
│   └── Synthetic_financial_fraud_dataset.csv
│
├── models/
│   ├── best_model.pkl
│   ├── scaler.pkl
│   └── feature_columns.pkl
│
├── Notebooks/
│   ├── 01_Data_Understanding.py
│   ├── 02_Data_Preprocessing.py
│   ├── 03_EDA.py
│   ├── 04_Feature_Engineering.py
│   ├── 05_Model_Training.py
│   ├── 06_Model_Evaluation.py
│   └── 07_Prediction.py
│
├── Reports/
│   ├── figures/
│   └── metrics/
│
├── dashboard.py
├── README.md
└── requirements.txt
```

---

# 🛠️ Technology Stack

| Category | Technology |
|-----------|------------|
| Language | Python |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn, Plotly |
| Machine Learning | Scikit-learn |
| Dashboard | Streamlit |
| Model Storage | Joblib |

---

# 📦 Required Libraries

Install all dependencies:

```bash
pip install -r requirements.txt
```

or install Streamlit separately if needed:

```bash
pip install streamlit
```

---

# ▶️ How to Run the Project

### Step 1

Clone or download this repository.

---

### Step 2

Open a terminal inside the project folder.

---

### Step 3

Install dependencies.

```bash
pip install -r requirements.txt
```

If Streamlit is not installed:

```bash
pip install streamlit
```

---

### Step 4

Run the dashboard.

```bash
streamlit run dashboard.py
```

---

### Step 5

Open the URL displayed in the terminal.

Usually:

```
http://localhost:8501
```

---

# 📈 Generated Outputs

After execution, the project automatically generates:

### Models

- best_model.pkl
- scaler.pkl
- feature_columns.pkl

### Reports

- Classification Report
- Model Performance Report
- Evaluation Summary
- Fraud Summary

### Figures

- Fraud Distribution
- Correlation Heatmap
- Confusion Matrix
- ROC Curve
- Precision-Recall Curve
- Feature Importance

### Prediction

- prediction_results.csv

---

# 🚀 Future Improvements

- Deep Learning Models
- XGBoost & LightGBM
- Real-time API Deployment
- Cloud Deployment
- Email Alert System
- Live Transaction Monitoring
- Explainable AI (SHAP/LIME)

---

# 👨‍💻 Author

**Abir Pramanick**

B.Tech in Computer Science & Engineering

---

# ⭐ If you found this project useful

Please consider giving this repository a ⭐ on GitHub.