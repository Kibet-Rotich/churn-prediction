from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI(title="Churn Prediction API")

class Customer(BaseModel):
    # include the features you use; example subset
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MonthlyCharges: float
    TotalCharges: float
    InternetService: str
    Contract: str

model_bundle = joblib.load('models/model.pkl')
model = model_bundle['model']
le_dict = model_bundle['le_dict']

def preprocess_payload(payload: dict):
    df = pd.DataFrame([payload])
    # apply same basic cleaning & encoders in same order as training
    for col, le in le_dict.items():
        if col in df.columns:
            df[col] = le.transform(df[col].astype(str))
    df = df.reindex(columns=[c for c in model.get_booster().feature_names if c in df.columns]).fillna(0)
    return df

@app.post('/predict')
def predict(customer: Customer):
    payload = customer.dict()
    X = preprocess_payload(payload)
    prob = model.predict_proba(X)[:,1][0]
    risk = "High" if prob>0.6 else ("Medium" if prob>0.35 else "Low")
    return {"churn_probability": float(prob), "risk_level": risk}
