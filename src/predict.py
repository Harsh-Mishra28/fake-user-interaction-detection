import joblib
import pandas as pd
import os
import numpy as np

from preprocessing import preprocess_data

# ---------------------------------
# Features used during model training
# ---------------------------------

FEATURES = [
    "followers",
    "following",
    "posts_count",
    "account_age_days",
    "views",
    "likes",
    "comments",
    "shares",
    "saves",
    "story_views",
    "engagement_rate",
    "follower_engagement_ratio",
    "follow_ratio",
    "comment_rate",
    "share_rate",
    "save_rate",
    "story_view_ratio",
    "post_frequency",
    "engagement_per_post",
    "audience_reach_ratio",
    "engagement_consistency",
    "virality_score"
]


# ---------------------------------
# Decision Explanation Generator
# ---------------------------------

def generate_explanation(row, prob_suspicious, prob_viral):
    """
    Generates a human-readable explanation based on actual probability 
    thresholds and data anomalies, rather than strict hardcoded class rules.
    """
    reasons = []

    if prob_suspicious > 0.5:
        if row["follow_ratio"] < 0.1:
            reasons.append(f"Suspiciously low follow ratio (Followers:Following = {row['follow_ratio']:.4f})")
        if row["engagement_rate"] < 0.01:
            reasons.append(f"Abnormally low overall engagement rate ({row['engagement_rate']:.4f} vs organic > 0.02)")
        if row["engagement_rate"] > 1.0:
            reasons.append(f"Impossible engagement detected (Total interactions mathematically exceed total views - heavily indicates bought engagement)")
        if row["post_frequency"] > 10.0:
            reasons.append(f"Spam posting frequency detected (Averaging {row['post_frequency']:.1f} posts per day)")
        if row["account_age_days"] < 100 and row["following"] > 1000:
            reasons.append(f"Young account (Age: {row['account_age_days']} days) following excessive users ({row['following']})")
        if row["likes"] > 0 and row["comments"] == 0:
            reasons.append(f"Ghost engagement pattern ({row['likes']} likes but 0 comments)")
        if row["audience_reach_ratio"] < 0.1:
            reasons.append(f"Extremely low audience reach compared to followers (Reach Ratio: {row['audience_reach_ratio']:.4f})")
            
        if not reasons:
            reasons.append(f"Mathematical behavior aligns with bot networks (Bot Probability: {prob_suspicious:.1%})")

    elif prob_viral > 0.5:
        reasons.append(f"High velocity interaction detected (Viral Probability: {prob_viral:.1%})")
        if row["audience_reach_ratio"] > 1.0:
            reasons.append(f"Reach exceeds total follower base (Reach Ratio: {row['audience_reach_ratio']:.2f})")
        if row["virality_score"] > 0.05:
            reasons.append(f"High virality and sharing metrics (Virality Score: {row['virality_score']:.4f})")
            
    else:
        reasons.append("Organic profile metrics")
        if row["engagement_consistency"] > 0.01:
            reasons.append(f"Stable engagement consistency ({row['engagement_consistency']:.4f})")
            
    return " | ".join(reasons)


# ---------------------------------
# Risk Classification
# ---------------------------------

def assign_risk(score):
    if score < 30:
        return "High Risk"
    if score < 70:
        return "Medium Risk"
    return "Low Risk"


# ---------------------------------
# Main Prediction Pipeline
# ---------------------------------

def run_prediction(df: pd.DataFrame):
    
    # Store original df to keep original columns alongside new ones if needed
    result_df = df.copy()

    # Apply preprocessing
    processed_df = preprocess_data(result_df)
    processed_df = processed_df.fillna(0)

    # Load trained model
    model_path = "model/trained_model.pkl"

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            "Trained model not found. Please run train_model.py first."
        )

    model = joblib.load(model_path)

    # Ensure all required features exist
    for feature in FEATURES:
        if feature not in processed_df.columns:
            processed_df[feature] = 0

    X = processed_df[FEATURES]

    # Predict profile type
    result_df["predicted_profile_type"] = model.predict(X)

    # Advanced ML usage: Use predict_proba instead of hardcoded point deductions
    probabilities = model.predict_proba(X)
    classes = model.classes_.tolist()
    
    # Safely get index of 'suspicious' and 'viral'
    idx_suspicious = classes.index('suspicious') if 'suspicious' in classes else -1
    idx_viral = classes.index('viral') if 'viral' in classes else -1
    
    probs_suspicious = probabilities[:, idx_suspicious] if idx_suspicious != -1 else np.zeros(len(df))
    probs_viral = probabilities[:, idx_viral] if idx_viral != -1 else np.zeros(len(df))

    idx_genuine = classes.index('genuine') if 'genuine' in classes else -1
    probs_genuine = probabilities[:, idx_genuine] if idx_genuine != -1 else np.zeros(len(df))
    
    # Calculate a weighted trust score
    # Organic/genuine accounts heavily boost trust
    # Viral accounts boost trust slightly less (due to high anomaly)
    # Suspicious accounts heavily penalize trust
    # This prevents the score from always being exactly 0 for bots, offering dynamic variance.
    trust_scores = (probs_genuine * 100) + (probs_viral * 85) + (probs_suspicious * 5)
    trust_scores = np.clip(trust_scores, 0, 100)
    
    result_df["trust_score"] = trust_scores

    # Assign risk level based dynamically on the prob-based trust score
    result_df["risk_level"] = result_df["trust_score"].apply(assign_risk)

    # Generate data-driven explanations
    explanations = []
    for i in range(len(processed_df)):
        row = processed_df.iloc[i]
        prob_susp = probs_suspicious[i]
        prob_vir = probs_viral[i]
        explanations.append(generate_explanation(row, prob_susp, prob_vir))
        
    result_df["decision_explanation"] = explanations

    return result_df