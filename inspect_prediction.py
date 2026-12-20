import joblib
import pandas as pd
from feature_extraction import extract_features

# Load latest trained model
saved_data = joblib.load("models/phishing_model.pkl")

model = saved_data["model"]
feature_columns = saved_data["feature_columns"]

url = "https://www.google.com"

# Extract features
features = extract_features(url)

# Prepare model input
input_data = pd.DataFrame([features], columns=feature_columns)

print("\nLATEST MODEL FEATURE ANALYSIS")
print("=" * 50)

for feature, value in features.items():
    print(f"{feature}: {value}")

print("\nModel feature columns:")
print(feature_columns)

print("\nPrediction:")
prediction = model.predict(input_data)[0]

print("PHISHING" if prediction == 1 else "LEGITIMATE")

probabilities = model.predict_proba(input_data)[0]

print("\nProbabilities:")
print("Legitimate:", round(probabilities[0] * 100, 2), "%")
print("Phishing:", round(probabilities[1] * 100, 2), "%")

print("\nIndividual tree votes:")

tree_predictions = [
    tree.predict(input_data.to_numpy())[0] for tree in model.estimators_
]

print("Legitimate votes:", tree_predictions.count(0))
print("Phishing votes:", tree_predictions.count(1))

print("\nFeature count:", len(feature_columns))
print("Extracted feature count:", len(features))
