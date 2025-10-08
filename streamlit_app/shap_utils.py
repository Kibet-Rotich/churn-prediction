import shap
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from pathlib import Path

# Load pipeline (same one used in FastAPI)
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "churn_pipeline.pkl"
pipeline = joblib.load(MODEL_PATH)

@st.cache_resource
def load_explainer():
    model = pipeline.named_steps['classifier']
    preprocessor = pipeline.named_steps['preprocessor']
    # Get processed feature names
    ohe = preprocessor.named_transformers_['cat']
    cat_features = preprocessor.transformers_[0][2]
    num_features = preprocessor.transformers_[1][2]
    feature_names = ohe.get_feature_names_out(cat_features)
    all_features = list(feature_names) + num_features
    return shap.TreeExplainer(model), preprocessor, all_features

def explain_customer(customer_df):
    explainer, preprocessor, feature_names = load_explainer()
    processed = preprocessor.transform(customer_df)
    shap_values = explainer.shap_values(processed)
    shap.initjs()

    # --- 🔍 Plain English Explanation ---
    top_features = pd.Series(shap_values[0], index=feature_names).sort_values(ascending=False)
    st.subheader("🔍 Top Factors Increasing Churn Risk")
    for feature, value in top_features.head(5).items():
        st.markdown(f"- **{feature}** contributes **{value:.3f}** towards churn")

    # --- SHAP Force Plot ---
    st.subheader("SHAP Force Plot")
    st.pyplot(shap.force_plot(
        explainer.expected_value,
        shap_values[0],
        feature_names=feature_names,
        matplotlib=True,
        show=False
    ))

    # --- Feature Importance Bar Chart ---
    st.subheader("Top Feature Impacts")
    fig, ax = plt.subplots(figsize=(8, 5))
    shap.summary_plot(
        shap_values,
        processed,
        feature_names=feature_names,
        plot_type="bar",
        show=False
    )
    st.pyplot(fig)

