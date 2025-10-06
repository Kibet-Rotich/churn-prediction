import streamlit as st
import pandas as pd
import joblib
import requests

st.set_page_config(page_title="Retention Intelligence — Churn Insights", layout="wide")

st.sidebar.header("Demo Controls")
demo_mode = st.sidebar.selectbox("Mode", ["Overview", "Customer Lookup", "Retention Recs"])

st.title("🚀 Retention Intelligence — Who to Save & How")

@st.cache_data
def load_data():
    return pd.read_csv("../data/processed/clean_telco.csv")  # prepare in preprocessing

df = load_data()

if demo_mode == "Overview":
    st.subheader("Churn Overview")
    st.metric("Overall churn rate", f"{df['Churn'].map({'Yes':1,'No':0}).mean()*100:.2f}%")
    st.plotly_chart(...)  # add charts: churn by contract, tenure, monthly charges

if demo_mode == "Customer Lookup":
    cust_id = st.text_input("Customer ID")
    if st.button("Lookup"):
        customer = df[df['customerID']==cust_id]
        if customer.empty:
            st.warning("Customer not found.")
        else:
            st.write(customer.T)
            # call API
            payload = customer.iloc[0].to_dict()
            resp = requests.post("https://<your-deploy-url>/predict", json=payload).json()
            st.metric("Predicted churn probability", f"{resp['churn_probability']:.2f}")
            st.write("Risk:", resp['risk_level'])

if demo_mode == "Retention Recs":
    st.subheader("Actionable Retention Recommendations")
    st.write("Easily filter high-risk customers and export lists for campaign workflows.")
    # show rules & examples
    st.dataframe(df.sample(10))
