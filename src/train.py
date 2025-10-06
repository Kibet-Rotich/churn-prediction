import joblib
import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, classification_report
from src.preprocessing import load_data, basic_clean, encode_features

def train_model(csv_path, target='Churn'):
    df = load_data(csv_path)
    df = basic_clean(df)
    df, le_dict = encode_features(df)
    X = df.drop(columns=[target, 'customerID'])
    y = df[target].map({'Yes':1, 'No':0}) if df[target].dtype == object else df[target]
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    model = XGBClassifier(use_label_encoder=False, eval_metric='logloss', n_estimators=200, random_state=42)
    model.fit(X_train, y_train)
    preds = model.predict_proba(X_val)[:,1]
    print("ROC AUC:", roc_auc_score(y_val, preds))
    joblib.dump({'model': model, 'le_dict': le_dict}, '../models/model.pkl')
    return model

if __name__ == '__main__':
    train_model('../data/raw/Telco-Customer-Churn.csv')
