from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd
from pathlib import Path

from .recommender import recommend_action


# Load model
# Get project root dynamically
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "churn_pipeline.pkl"

pipeline = joblib.load(MODEL_PATH)


# Initialize app
app = FastAPI(
    title="Churn Prediction API",
    description="Predicts customer churn risk and suggests retention actions.",
    version="1.0"
)

# Define input schema
class CustomerData(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float

# Prediction endpoint
@app.post("/predict")
def predict_churn(data: CustomerData):
    # Convert input to DataFrame
    df = pd.DataFrame([data.dict()])

    # Predict churn probability
    prob = pipeline.predict_proba(df)[:, 1][0]
    threshold = 0.2
    prediction = int(prob >= threshold)

    # Optional: recommend retention action
    recommendation = recommend_action(df.iloc[0], prob)

    return {
        "churn_probability": round(float(prob), 4),
        "churn_risk": "High" if prob >= threshold else "Low",
        "prediction": prediction,
        "recommendation": recommendation
    }

@app.get("/")
def root():
    return {"message": "Welcome to the Churn Prediction API"}
