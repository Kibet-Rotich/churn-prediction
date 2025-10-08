def recommend_action(customer, churn_prob):
    """
    Simple rule-based recommender based on customer features and churn probability.
    """
    tenure = customer["tenure"]
    monthly = customer["MonthlyCharges"]
    contract = customer["Contract"]
    actions = []

    if churn_prob >= 0.7 and tenure <= 3:
        actions.append("Offer 50% discount for 3 months and personalized onboarding.")
    elif churn_prob >= 0.7 and monthly < 50:
        actions.append("Offer premium trial or loyalty benefits.")
    elif churn_prob >= 0.5 and contract == "Month-to-month":
        actions.append("Encourage quarterly or annual billing with discount.")
    elif churn_prob >= 0.4:
        actions.append("Send personalized engagement emails or product tutorials.")
    else:
        actions.append("No immediate action needed, monitor customer health.")

    return {"suggested_action": actions[0]}
