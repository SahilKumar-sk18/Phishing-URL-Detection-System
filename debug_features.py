import joblib
import pandas as pd
from feature_extraction import extract_features

# Load trained model
saved_data = joblib.load("models/phishing_model.pkl")

model = saved_data["model"]
feature_columns = saved_data["feature_columns"]

test_urls = [
    "https://www.google.com",
    "https://www.wikipedia.org",
    "https://www.microsoft.com",
]

for url in test_urls:

    print("\nURL:", url)
    print("=" * 60)

    # Extract features
    features = extract_features(url)

    # Display extracted features
    for name, value in features.items():
        print(f"{name}: {value}")

    # Prepare input for model
    input_data = pd.DataFrame([features], columns=feature_columns)

    # Predict
    prediction = model.predict(input_data)[0]
    probabilities = model.predict_proba(input_data)[0]

    print("\nPrediction:", "PHISHING" if prediction == 1 else "LEGITIMATE")

    print("Probabilities:", probabilities)

    print("=" * 60)
