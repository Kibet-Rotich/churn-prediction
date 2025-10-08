import streamlit as st
import pandas as pd
from utils import predict_single, predict_batch
from shap_utils import explain_customer

st.set_page_config(
    page_title="Customer Churn Prediction Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Customer Churn Prediction Dashboard")
st.markdown("Predict customer churn risk, view recommendations, or upload a file for batch predictions.")

tabs = st.tabs(["Single Prediction", "Batch Prediction", "Explain Prediction"])

# --- SINGLE CUSTOMER TAB ---
with tabs[0]:
    st.subheader("🔍 Predict for One Customer")

    with st.form("single_form"):
        gender = st.selectbox("Gender", ["Male", "Female"])
        SeniorCitizen = st.selectbox("Senior Citizen", [0, 1])
        Partner = st.selectbox("Partner", ["Yes", "No"])
        Dependents = st.selectbox("Dependents", ["Yes", "No"])
        tenure = st.number_input("Tenure (months)", 0, 100, 12)
        PhoneService = st.selectbox("Phone Service", ["Yes", "No"])
        MultipleLines = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
        InternetService = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        OnlineSecurity = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
        OnlineBackup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
        DeviceProtection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
        TechSupport = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
        StreamingTV = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
        StreamingMovies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
        Contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        PaperlessBilling = st.selectbox("Paperless Billing", ["Yes", "No"])
        PaymentMethod = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
        MonthlyCharges = st.number_input("Monthly Charges", 0.0, 200.0, 70.0)
        TotalCharges = st.number_input("Total Charges", 0.0, 10000.0, 500.0)

        submitted = st.form_submit_button("Predict")

        if submitted:
            input_data = {
                "gender": gender,
                "SeniorCitizen": SeniorCitizen,
                "Partner": Partner,
                "Dependents": Dependents,
                "tenure": tenure,
                "PhoneService": PhoneService,
                "MultipleLines": MultipleLines,
                "InternetService": InternetService,
                "OnlineSecurity": OnlineSecurity,
                "OnlineBackup": OnlineBackup,
                "DeviceProtection": DeviceProtection,
                "TechSupport": TechSupport,
                "StreamingTV": StreamingTV,
                "StreamingMovies": StreamingMovies,
                "Contract": Contract,
                "PaperlessBilling": PaperlessBilling,
                "PaymentMethod": PaymentMethod,
                "MonthlyCharges": MonthlyCharges,
                "TotalCharges": TotalCharges
            }

            result = predict_single(input_data)

            st.success(f"Prediction complete!")
            st.metric("Churn Probability", f"{result['churn_probability']*100:.1f}%")
            st.metric("Churn Risk", result['churn_risk'])
            st.info(result['recommendation']['suggested_action'])

# --- BATCH TAB ---
with tabs[1]:
    st.subheader("📁 Upload a File for Batch Predictions")

    uploaded_file = st.file_uploader("Upload a CSV or Excel file", type=["csv", "xlsx"])

    if uploaded_file is not None:
        if uploaded_file.name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)

        st.write("### Preview")
        st.dataframe(df.head())

        if st.button("Run Batch Prediction"):
            with st.spinner("Predicting..."):
                output_df = predict_batch(df)
            st.success("Prediction complete!")
            st.dataframe(output_df.head())

            # Download results
            csv = output_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="⬇️ Download Predictions",
                data=csv,
                file_name="churn_predictions.csv",
                mime="text/csv"
            )
# --- EXPLAINABILITY TAB ---
with tabs[2]:
    st.subheader("🧠 Explain a Customer Prediction")

    st.markdown("Select a customer record to understand why the model predicted their churn risk.")

    uploaded_file = st.file_uploader("Upload the same CSV you predicted earlier:", type=["csv"])

    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        selected_index = st.number_input("Select Customer Index", min_value=0, max_value=len(df)-1, step=1)
        customer_df = df.iloc[[selected_index]]

        st.write("### Selected Customer")
        st.dataframe(customer_df)

        if st.button("Explain Prediction"):
            with st.spinner("Generating SHAP explanation..."):
                explain_customer(customer_df)