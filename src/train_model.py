import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression

from preprocessing import preprocess_data


# ---------------------------------
# Load raw dataset and preprocess
# ---------------------------------

print("Loading raw dataset...")
df = pd.read_csv("data/raw_data.csv")

# The profile_type is now our ground truth label from the dataset generator
if "profile_type" not in df.columns:
    raise ValueError("The raw dataset is missing the 'profile_type' label column.")

y = df["profile_type"]

# We drop profile_type before preprocessing just to be safe, though preprocessing 
# doesn't strictly require it, we don't want it accidentally used as a feature.
df_features = df.drop(columns=["profile_type"])

print("Preprocessing features...")
df_processed = preprocess_data(df_features)

# ---------------------------------
# Check label distribution
# ---------------------------------

print("\nProfile Type Distribution (Ground Truth)\n")
print(y.value_counts())

# ---------------------------------
# Features used for training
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

# Validate features
for feature in FEATURES:
    if feature not in df_processed.columns:
        raise ValueError(f"Missing feature: {feature}")

X = df_processed[FEATURES]

# ---------------------------------
# Train test split
# ---------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ---------------------------------
# Model comparison
# ---------------------------------

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(max_depth=8, random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=15,
        random_state=42
    )
}

results = {}

print("\nModel Accuracy Comparison\n")

for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    results[name] = accuracy
    print(f"{name}: {accuracy:.4f}")

# ---------------------------------
# Select best model and show details
# ---------------------------------

best_model_name = max(results, key=results.get)
best_model = models[best_model_name]

print(f"\nBest Model Selected: {best_model_name}")

print("\nClassification Report on Test Data (Best Model):\n")
print(classification_report(y_test, best_model.predict(X_test)))

# ---------------------------------
# Save trained model
# ---------------------------------

joblib.dump(best_model, "model/trained_model.pkl")

print("\nModel saved successfully to model/trained_model.pkl")