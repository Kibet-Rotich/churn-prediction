# 📈 Customer Churn Prediction & Retention System

End-to-end machine learning system for predicting customer churn in a telco dataset.  
The project combines **data analysis**, **modeling**, **deployment**, and **explainability** — providing both actionable predictions and business insights for retention strategies.

## 🚀 Project Overview

Churn prediction helps companies identify customers likely to leave and take proactive actions to retain them.

This system includes:
- 🧠 **XGBoost model** trained on real-world telco data
- 🧩 **Full scikit-learn pipeline** (encoding + model) for robust inference
- ⚡ **FastAPI backend** for real-time predictions
- 🧾 **Streamlit dashboard** for single and batch analysis
- 🧠 **SHAP explainability** module to interpret individual predictions
- 💡 **Retention recommender** suggesting personalized actions

## 🏗️ Architecture

```
churn-prediction-system/
├── api/                    # FastAPI backend for predictions
│   ├── main.py             # API endpoints
│   └── recommender.py      # Retention recommendation logic
│
├── streamlit_app/          # Streamlit frontend for dashboard & visualization
│   ├── app.py              # Main dashboard
│   ├── utils.py            # Helper functions for API calls
│   └── shap_utils.py       # SHAP explainability module
│
├── models/                 # Saved models & encoders
│   └── churn_pipeline.pkl
│
├── data/                   # Processed dataset
│   └── clean_telco.csv
│
├── notebooks/              # Jupyter notebooks (EDA, model training, threshold tuning)
│
├── reports/                # SHAP plots, charts, and analysis
│
├── requirements.txt
└── README.md
```

## 🧠 Model Details

**Algorithm:** XGBoost Classifier  
**Objective:** Binary classification (Churn vs. Not Churn)  
**Key Metrics:**

| Metric | Value |
|--------|-------|
| Accuracy | ~0.80 |
| Recall (Churners) | **0.88** |
| Precision (Churners) | 0.45 |
| F1-score | 0.59 |

### 🎯 Threshold Tuning

To align with business goals, the model threshold was reduced to **0.2** — improving recall (catching more churners) while keeping precision acceptable.

## 🧩 System Components

### 1️⃣ FastAPI Backend

- Endpoint: `/predict`
- Input: JSON object (customer features)
- Output: Churn probability, churn risk, and recommendation

**Example Request:**

```json
{
  "gender": "Male",
  "SeniorCitizen": 0,
  "Partner": "Yes",
  "Dependents": "No",
  "tenure": 4,
  "PhoneService": "Yes",
  "InternetService": "Fiber optic",
  "Contract": "Month-to-month",
  "MonthlyCharges": 75.35,
  "TotalCharges": 300.25
}
```

**Response:**

```json
{
  "churn_probability": 0.78,
  "churn_risk": "High",
  "recommendation": {
    "suggested_action": "Offer 50% discount for 3 months and personalized onboarding."
  }
}
```

### 2️⃣ Streamlit Dashboard

Interactive app with two main tabs:

- **Single Prediction:** Enter customer details → get risk & recommendation
- **Batch Prediction:** Upload CSV/Excel → get predictions & downloadable results

**Additional Explainability Tab:**
- Generates SHAP visualizations for individual customers
- Lists top features influencing churn risk

### 3️⃣ SHAP Explainability

Used for:
- **Global insights:** Which factors drive churn overall
- **Local insights:** Why one specific customer is likely to churn

Example outputs:
- 📊 SHAP bar chart (global feature importance)
- 🌈 SHAP force plot (per-customer explanation)

### 💡 Retention Recommendations

A rule-based recommender gives actionable insights such as:
- Offer discounts to short-tenure customers with high churn risk
- Promote longer contracts for "month-to-month" subscribers
- Improve technical support for high-paying, unsatisfied customers

## 🧰 Tech Stack

| Category | Tools |
|----------|-------|
| Modeling | XGBoost, scikit-learn, pandas, numpy |
| API | FastAPI, Uvicorn |
| Frontend | Streamlit |
| Explainability | SHAP, matplotlib |
| Data | Telco Churn Dataset (Kaggle) |

## 🧪 Installation

```bash
# Clone repo
git clone https://github.com/Kibet-Rotich/churn-prediction-system.git
cd churn-prediction-system

# Create virtual environment
python -m venv venv
source venv/bin/activate      # or venv\Scripts\activate on Windows

# Install dependencies
pip install -r requirements.txt
```

## ▶️ Usage

### Run the API

```bash
uvicorn api.main:app --reload
```

### Run the Dashboard

```bash
streamlit run streamlit_app/app.py
```

Then open:
- 👉 http://localhost:8501 for Streamlit
- 👉 http://127.0.0.1:8000/docs for API docs

## 📊 Results

- High recall on churners (~0.88) → minimizes missed churn cases
- Explainable AI using SHAP → interpretable, trustable predictions
- Full-stack integration → ready for demo or deployment


## 🌍 Connect With Me

- 💼 [LinkedIn](https://www.linkedin.com/in/rotichkibet/)  
- 📧 **rotichkibetasbel@gmail.com**  
- 💻 [Portfolio](https://kibet-rotich.github.io/)  
- 🧠 [GitHub](https://github.com/Kibet-Rotich)  

