import requests
import pandas as pd

API_URL = "http://127.0.0.1:8000/predict"  #FastAPI endpoint

def predict_single(customer_data: dict):
    response = requests.post(API_URL, json=customer_data)
    if response.status_code == 200:
        return response.json()
    else:
        return {"error": f"API error: {response.status_code}", "details": response.text}

def predict_batch(df: pd.DataFrame):
    results = []
    for _, row in df.iterrows():
        result = predict_single(row.to_dict())
        results.append(result)
    output_df = df.copy()
    output_df["Churn_Probability"] = [r.get("churn_probability") for r in results]
    output_df["Churn_Risk"] = [r.get("churn_risk") for r in results]
    output_df["Recommendation"] = [r.get("recommendation", {}).get("suggested_action") for r in results]
    return output_df
