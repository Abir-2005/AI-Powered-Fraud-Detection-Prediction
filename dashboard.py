"""
==========================================================
AI Powered Financial Fraud Detection Dashboard
==========================================================
Author : Abir Pramanick
==========================================================
"""

import os
import joblib
import numpy as np
import pandas as pd

import streamlit as st

import plotly.express as px
import plotly.graph_objects as go

from PIL import Image

# ==========================================================
# PAGE CONFIG
# ==========================================================

st.set_page_config(

    page_title="AI Financial Fraud Detection",

    page_icon="🛡️",

    layout="wide",

    initial_sidebar_state="expanded"

)

# ==========================================================
# CUSTOM CSS
# ==========================================================

st.markdown("""

<style>

.block-container{

    padding-top:1rem;

}

.metric-card{

    background:#f8f9fa;

    padding:20px;

    border-radius:12px;

    border:1px solid #dddddd;

}

.big-font{

    font-size:32px;

    font-weight:bold;

}

</style>

""",unsafe_allow_html=True)

# ==========================================================
# LOAD FILES
# ==========================================================

@st.cache_resource

def load_model():

    model=joblib.load("models/best_model.pkl")

    scaler=joblib.load("models/scaler.pkl")

    feature_columns=joblib.load("models/feature_columns.pkl")

    return model,scaler,feature_columns


@st.cache_data

def load_dataset():

    return pd.read_csv("data/processed_data.csv")


model,scaler,feature_columns=load_model()

df=load_dataset()

# ==========================================================
# SIDEBAR
# ==========================================================

st.sidebar.image("https://img.icons8.com/color/96/shield.png",width=80)

st.sidebar.title("Financial Fraud Detection")

st.sidebar.markdown("---")

page=st.sidebar.radio(

"Navigation",

[

"🏠 Dashboard",

"🔍 Fraud Prediction",

"📊 Model Performance",

"📁 Data Explorer"

]

)

st.sidebar.markdown("---")

st.sidebar.subheader("Project Information")

st.sidebar.write("Dataset :",len(df),"Transactions")

st.sidebar.write("Features :",len(feature_columns))

st.sidebar.write("Model :",type(model).__name__)

st.sidebar.write("Version : 1.0")

st.sidebar.success("System Ready")

# ==========================================================
# HEADER
# ==========================================================

st.title("🛡️ AI Powered Financial Fraud Detection")

st.caption("Machine Learning Based Financial Transaction Fraud Detection System")

st.markdown("---")

# ==========================================================
# PAGE 1 : DASHBOARD
# ==========================================================

if page == "🏠 Dashboard":

    st.header("📊 Dashboard Overview")

    total_transactions = len(df)

    total_fraud = int(df["Fraud_Label"].sum())

    total_legit = total_transactions - total_fraud

    fraud_rate = (total_fraud / total_transactions) * 100

    average_amount = df["Amount"].mean()

    # =====================================================
    # KPI CARDS
    # =====================================================

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "💳 Total Transactions",
        f"{total_transactions:,}"
    )

    c2.metric(
        "🚨 Fraud Cases",
        f"{total_fraud:,}"
    )

    c3.metric(
        "✅ Legitimate",
        f"{total_legit:,}"
    )

    c4.metric(
        "📈 Fraud Rate",
        f"{fraud_rate:.2f}%"
    )

    st.markdown("---")

    c5, c6 = st.columns(2)

    c5.metric(
        "💰 Average Amount",
        f"₹ {average_amount:,.2f}"
    )

    c6.metric(
        "🤖 Current Model",
        type(model).__name__
    )

    st.markdown("---")

    # =====================================================
    # ROW 1
    # =====================================================

    col1, col2 = st.columns(2)

    with col1:

        fig = px.pie(

            df,

            names="Fraud_Label",

            title="Fraud vs Legit Transactions",

            color="Fraud_Label",

            color_discrete_map={
                0: "green",
                1: "red"
            }

        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with col2:

        if "Transaction_Hour" in df.columns:

            hourly = (

                df.groupby("Transaction_Hour")["Fraud_Label"]

                .sum()

                .reset_index()

            )

            fig = px.bar(

                hourly,

                x="Transaction_Hour",

                y="Fraud_Label",

                title="Fraud Transactions by Hour",

                labels={

                    "Fraud_Label":"Fraud Count",

                    "Transaction_Hour":"Hour"

                }

            )

            st.plotly_chart(

                fig,

                use_container_width=True

            )

    # =====================================================
    # ROW 2
    # =====================================================

    col3, col4 = st.columns(2)

    with col3:

        if "Payment_Method" in df.columns:

            payment = (

                df.groupby("Payment_Method")["Fraud_Label"]

                .sum()

                .reset_index()

            )

            fig = px.bar(

                payment,

                x="Payment_Method",

                y="Fraud_Label",

                color="Fraud_Label",

                title="Fraud by Payment Method"

            )

            st.plotly_chart(

                fig,

                use_container_width=True

            )

    with col4:

        if "Merchant_Category" in df.columns:

            merchant = (

                df.groupby("Merchant_Category")["Fraud_Label"]

                .sum()

                .reset_index()

            )

            fig = px.bar(

                merchant,

                x="Merchant_Category",

                y="Fraud_Label",

                color="Fraud_Label",

                title="Fraud by Merchant Category"

            )

            st.plotly_chart(

                fig,

                use_container_width=True

            )

    # =====================================================
    # ROW 3
    # =====================================================

    if "State" in df.columns:

        st.markdown("---")

        state = (

            df.groupby("State")["Fraud_Label"]

            .sum()

            .reset_index()

        )

        fig = px.bar(

            state,

            x="State",

            y="Fraud_Label",

            color="Fraud_Label",

            title="State-wise Fraud Distribution"

        )

        st.plotly_chart(

            fig,

            use_container_width=True

        )
# ==========================================================
# PAGE 2 : FRAUD PREDICTION
# ==========================================================

elif page == "🔍 Fraud Prediction":

    st.header("🔍 Real-Time Fraud Prediction")
    st.write("Enter transaction details to predict whether a transaction is fraudulent.")

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:

        amount = st.number_input(
            "💰 Transaction Amount",
            min_value=1.0,
            value=5000.0,
            step=100.0
        )

        merchant_risk = st.slider(
            "Merchant Risk Score",
            0,
            100,
            50
        )

        customer_risk = st.slider(
            "Customer Risk Score",
            0,
            100,
            50
        )

        login_attempts = st.number_input(
            "Login Attempts",
            min_value=1,
            max_value=20,
            value=1
        )

        failed_otp = st.number_input(
            "Failed OTP Attempts",
            min_value=0,
            max_value=20,
            value=0
        )

        previous_transactions = st.number_input(
            "Previous Transactions (24 Hours)",
            min_value=0,
            value=5
        )

    with col2:

        avg_transaction = st.number_input(
            "Average Transaction (7 Days)",
            min_value=1.0,
            value=2000.0
        )

        minutes_last = st.number_input(
            "Minutes Since Last Transaction",
            min_value=1,
            value=60
        )

        distance = st.number_input(
            "Transaction Distance (KM)",
            min_value=0.0,
            value=5.0
        )

        vpn_used = st.selectbox(
            "VPN Used",
            ["No", "Yes"]
        )

        new_device = st.selectbox(
            "New Device",
            ["No", "Yes"]
        )

        weekend = st.selectbox(
            "Weekend Transaction",
            ["No", "Yes"]
        )

    vpn_used = 1 if vpn_used == "Yes" else 0
    new_device = 1 if new_device == "Yes" else 0
    weekend = 1 if weekend == "Yes" else 0

    st.markdown("---")

    predict_button = st.button(
        "🚀 Predict Transaction",
        use_container_width=True
    )

    if predict_button:

        sample = pd.DataFrame(
            np.zeros((1, len(feature_columns))),
            columns=feature_columns
        )

        def fill(name, value):
            if name in sample.columns:
                sample.loc[0, name] = value

        # Original Features

        fill("Amount", amount)
        fill("Merchant_Risk_Score", merchant_risk)
        fill("Customer_Risk_Score", customer_risk)
        fill("Login_Attempts", login_attempts)
        fill("Failed_OTP_Attempts", failed_otp)
        fill("Previous_Transactions_24h", previous_transactions)
        fill("Avg_Transaction_7d", avg_transaction)
        fill("Time_Since_Last_Transaction_Min", minutes_last)
        fill("Transaction_Distance_km", distance)
        fill("VPN_Used", vpn_used)
        fill("New_Device", new_device)
        fill("Is_Weekend", weekend)

        # Feature Engineering

        fill(
            "Amount_Deviation",
            (amount - avg_transaction) / (avg_transaction + 1)
        )

        fill(
            "Combined_Risk",
            (merchant_risk + customer_risk) / 2
        )

        fill(
            "Transaction_Frequency",
            previous_transactions / 24
        )

        fill(
            "Suspicious_Device",
            int(vpn_used == 1 and new_device == 1)
        )

        fill(
            "Login_Failure_Rate",
            failed_otp / (login_attempts + 1)
        )

        fill(
            "Distance_Risk",
            int(distance > 1000)
        )

        fill(
            "High_Risk_Transaction",
            int(
                merchant_risk > 80 and
                customer_risk > 80
            )
        )

        fill(
            "Is_High_Amount",
            int(amount > 50000)
        )

        fill(
            "Frequent_High_Value",
            int(
                amount > 50000 and
                previous_transactions > 10
            )
        )

        fill(
            "Night_Transaction",
            0
        )

        fill(
            "Weekend_Night",
            0
        )

        fill(
            "Balance_Utilization",
            0
        )

        fill(
            "Balance_Change",
            0
        )
        # =====================================================
        # SCALE INPUT
        # =====================================================

        try:
            sample[feature_columns] = scaler.transform(sample[feature_columns])
        except Exception:
            pass

        # =====================================================
        # PREDICTION
        # =====================================================

        prediction = model.predict(sample)[0]
        probability = model.predict_proba(sample)[0][1]

        if prediction == 1:
            prediction_text = "🚨 FRAUD DETECTED"
            prediction_color = "red"
        else:
            prediction_text = "✅ LEGITIMATE TRANSACTION"
            prediction_color = "green"

        if probability < 0.30:
            risk = "🟢 LOW RISK"
        elif probability < 0.60:
            risk = "🟡 MEDIUM RISK"
        else:
            risk = "🔴 HIGH RISK"

        st.markdown("---")

        c1, c2, c3 = st.columns(3)

        with c1:

            if prediction == 1:
                st.error(prediction_text)
            else:
                st.success(prediction_text)

        with c2:

            st.metric(
                "Fraud Probability",
                f"{probability*100:.2f}%"
            )

        with c3:

            st.metric(
                "Risk Level",
                risk
            )

        st.markdown("### Probability")

        st.progress(float(probability))

        # =====================================================
        # GAUGE CHART
        # =====================================================

        gauge = go.Figure(

            go.Indicator(

                mode="gauge+number",

                value=probability*100,

                title={'text':"Fraud Probability"},

                gauge={

                    'axis':{'range':[0,100]},

                    'bar':{'color':"darkred"},

                    'steps':[

                        {'range':[0,30],'color':'lightgreen'},

                        {'range':[30,60],'color':'gold'},

                        {'range':[60,100],'color':'salmon'}

                    ]

                }

            )

        )

        st.plotly_chart(
            gauge,
            use_container_width=True
        )

        # =====================================================
        # TRANSACTION SUMMARY
        # =====================================================

        st.subheader("Transaction Summary")

        summary = pd.DataFrame({

            "Field":[

                "Amount",

                "Merchant Risk",

                "Customer Risk",

                "Login Attempts",

                "Failed OTP",

                "Distance",

                "VPN",

                "New Device"

            ],

            "Value":[

                amount,

                merchant_risk,

                customer_risk,

                login_attempts,

                failed_otp,

                distance,

                vpn_used,

                new_device

            ]

        })

        st.dataframe(
            summary,
            use_container_width=True,
            hide_index=True
        )

        # =====================================================
        # RECOMMENDATION
        # =====================================================

        st.subheader("Recommendation")

        if prediction == 1:

            st.error("""

• Block transaction immediately

• Ask customer verification

• Send OTP confirmation

• Notify Fraud Monitoring Team

• Manual Investigation Recommended

""")

        else:

            st.success("""

• Transaction appears genuine

• Continue payment

• Normal monitoring only

""")

        # =====================================================
        # SAVE RESULT
        # =====================================================

        result = pd.DataFrame({

            "Prediction":[prediction],

            "Fraud Probability":[round(probability,4)],

            "Risk":[risk]

        })

        result.to_csv(
            "data/prediction_results.csv",
            index=False
        )

        csv = result.to_csv(index=False)

        st.download_button(

            "⬇ Download Prediction Result",

            csv,

            file_name="prediction_result.csv",

            mime="text/csv"

        )

        st.success("Prediction saved to data/prediction_results.csv")
# ==========================================================
# PAGE 3 : MODEL PERFORMANCE
# ==========================================================

elif page == "📊 Model Performance":

    st.header("📊 Model Performance Analysis")

    st.write(
        "Performance evaluation of the trained Machine Learning models."
    )

    st.markdown("---")

    # =====================================================
    # LOAD PERFORMANCE TABLE
    # =====================================================

    performance_file = "Reports/metrics/Model_Performance.csv"

    if os.path.exists(performance_file):

        performance = pd.read_csv(performance_file)

        st.subheader("🏆 Model Comparison")

        st.dataframe(
            performance,
            use_container_width=True,
            hide_index=True
        )

        if "Accuracy" in performance.columns:

            best_index = performance["Accuracy"].idxmax()

            best_model = performance.loc[best_index, "Model"]

            best_accuracy = performance.loc[best_index, "Accuracy"]

            c1, c2 = st.columns(2)

            c1.success(f"Best Model : {best_model}")

            c2.metric(
                "Best Accuracy",
                f"{best_accuracy:.4f}"
            )

            fig = px.bar(

                performance,

                x="Model",

                y="Accuracy",

                color="Accuracy",

                text="Accuracy",

                title="Accuracy Comparison"

            )

            fig.update_traces(texttemplate="%{text:.3f}")

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    else:

        st.warning("Reports/metrics/Model_Performance.csv not found.")

    st.markdown("---")

    # =====================================================
    # CLASSIFICATION REPORT
    # =====================================================

    st.subheader("Classification Report")

    report_path = "Reports/metrics/classification_report.txt"

    if os.path.exists(report_path):

        with open(report_path, "r") as file:

            report = file.read()

        st.code(report)

    else:

        st.info("classification_report.txt not found.")

    st.markdown("---")

    # =====================================================
    # CONFUSION MATRIX
    # =====================================================

    st.subheader("Confusion Matrix")

    confusion_path = "plots/confusion_matrix.png"

    if os.path.exists(confusion_path):

        st.image(
            confusion_path,
            use_container_width=True
        )

    else:

        st.warning("plots/confusion_matrix.png not found.")
    # =====================================================
    # ROC CURVE
    # =====================================================

    st.markdown("---")
    st.subheader("ROC Curve")

    roc_path = "plots/roc_curve.png"

    if os.path.exists(roc_path):

        st.image(
            roc_path,
            use_container_width=True
        )

    else:

        st.warning("plots/roc_curve.png not found.")

    # =====================================================
    # PRECISION RECALL CURVE
    # =====================================================

    st.markdown("---")
    st.subheader("Precision - Recall Curve")

    pr_path = "plots/precision_recall_curve.png"

    if os.path.exists(pr_path):

        st.image(
            pr_path,
            use_container_width=True
        )

    else:

        st.warning("plots/precision_recall_curve.png not found.")

    # =====================================================
    # MODEL METRICS
    # =====================================================

    st.markdown("---")
    st.subheader("Evaluation Metrics")

    if os.path.exists(performance_file):

        performance = pd.read_csv(performance_file)

        if len(performance) > 0:

            best = performance.sort_values(
                by="Accuracy",
                ascending=False
            ).iloc[0]

            col1, col2, col3, col4 = st.columns(4)

            with col1:

                st.metric(
                    "Accuracy",
                    f"{best['Accuracy']:.4f}"
                )

            with col2:

                if "Precision" in performance.columns:

                    st.metric(
                        "Precision",
                        f"{best['Precision']:.4f}"
                    )

            with col3:

                if "Recall" in performance.columns:

                    st.metric(
                        "Recall",
                        f"{best['Recall']:.4f}"
                    )

            with col4:

                if "F1 Score" in performance.columns:

                    st.metric(
                        "F1 Score",
                        f"{best['F1 Score']:.4f}"
                    )

    # =====================================================
    # FINAL SUMMARY
    # =====================================================

    st.markdown("---")

    st.subheader("Project Summary")

    st.success(
        """
### ✅ Financial Fraud Detection Pipeline Completed

The complete Machine Learning pipeline has been executed successfully.

**Completed Modules**

✔ Data Preprocessing

✔ Exploratory Data Analysis

✔ Feature Engineering

✔ Model Training

✔ Model Evaluation

✔ Fraud Prediction System

✔ Streamlit Dashboard

The trained model can now be used to predict fraudulent financial transactions in real time.
"""
    )

    st.info(
        """
**Project Workflow**

Raw Data

⬇

Data Cleaning

⬇

Feature Engineering

⬇

Model Training

⬇

Model Evaluation

⬇

Fraud Prediction

⬇

Interactive Dashboard
"""
    )

    st.balloons()              
# ==========================================================
# PAGE 4 : DATA EXPLORER
# ==========================================================

else:

    st.header("📋 Data Explorer")

    st.write("Explore and filter the financial transaction dataset.")

    st.markdown("---")

    # =====================================================
    # DATASET SUMMARY
    # =====================================================

    total_records = len(df)

    total_fraud = int(df["Fraud_Label"].sum())

    total_legit = total_records - total_fraud

    fraud_rate = (total_fraud / total_records) * 100

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Records",
        f"{total_records:,}"
    )

    c2.metric(
        "Fraud Records",
        total_fraud
    )

    c3.metric(
        "Legitimate",
        total_legit
    )

    c4.metric(
        "Fraud Rate",
        f"{fraud_rate:.2f}%"
    )

    st.markdown("---")

    # =====================================================
    # FILTERS
    # =====================================================

    st.subheader("Filters")

    col1, col2, col3 = st.columns(3)

    with col1:

        fraud_filter = st.selectbox(

            "Fraud Status",

            [

                "All",

                "Fraud Only",

                "Legitimate Only"

            ]

        )

    with col2:

        payment_filter = "All"

        if "Payment_Method" in df.columns:

            payment_filter = st.selectbox(

                "Payment Method",

                ["All"] +

                sorted(df["Payment_Method"].unique())

            )

    with col3:

        merchant_filter = "All"

        if "Merchant_Category" in df.columns:

            merchant_filter = st.selectbox(

                "Merchant Category",

                ["All"] +

                sorted(df["Merchant_Category"].unique())

            )

    # =====================================================
    # APPLY FILTERS
    # =====================================================

    filtered = df.copy()

    if fraud_filter == "Fraud Only":

        filtered = filtered[
            filtered["Fraud_Label"] == 1
        ]

    elif fraud_filter == "Legitimate Only":

        filtered = filtered[
            filtered["Fraud_Label"] == 0
        ]

    if payment_filter != "All":

        filtered = filtered[
            filtered["Payment_Method"] == payment_filter
        ]

    if merchant_filter != "All":

        filtered = filtered[
            filtered["Merchant_Category"] == merchant_filter
        ]

    st.markdown("---")

    st.subheader("Filtered Dataset")

    st.write(f"Showing **{len(filtered)}** records")

    st.dataframe(

        filtered,

        use_container_width=True,

        height=450

    )

    # =====================================================
    # DOWNLOAD
    # =====================================================

    csv = filtered.to_csv(index=False)

    st.download_button(

        "📥 Download Filtered Dataset",

        csv,

        file_name="filtered_dataset.csv",

        mime="text/csv"

    )

    st.markdown("---")

    # =====================================================
    # QUICK VISUALIZATION
    # =====================================================

    st.subheader("Quick Visualization")

    if "Payment_Method" in filtered.columns:

        chart = filtered.groupby(

            "Payment_Method"

        )["Fraud_Label"].sum().reset_index()

        fig = px.bar(

            chart,

            x="Payment_Method",

            y="Fraud_Label",

            title="Fraud Cases by Payment Method"

        )

        st.plotly_chart(

            fig,

            use_container_width=True

        )

    st.markdown("---")

    st.success(

        "Dataset exploration completed successfully."

    )