import pandas as pd
import joblib

from feature_extraction import extract_features, normalize_url_text

# Load trained model
saved_data = joblib.load("models/phishing_model.pkl")

model = saved_data["model"]
feature_columns = saved_data["feature_columns"]


def predict_url(url):

    normalized_url = normalize_url_text(url)

    # Extract numerical features
    features = extract_features(url)

    # Prepare input in the same format as training
    input_data = {"url": normalized_url}

    input_data.update(features)

    input_df = pd.DataFrame([input_data])

    # Keep the exact expected column order
    input_df = input_df[["url"] + feature_columns]

    prediction = model.predict(input_df)[0]

    probabilities = model.predict_proba(input_df)[0]

    class_probabilities = dict(zip(model.classes_, probabilities))

    legitimate_probability = class_probabilities[0] * 100
    phishing_probability = class_probabilities[1] * 100

    result = "PHISHING" if prediction == 1 else "LEGITIMATE"

    print("\n========== URL ANALYSIS ==========")
    print("Entered URL:", url)
    print("Prediction:", result)

    print("\nPrediction Probabilities:")
    print("Legitimate:", round(legitimate_probability, 2), "%")
    print("Phishing:", round(phishing_probability, 2), "%")


if __name__ == "__main__":

    url = input("Enter website URL: ").strip()

    if url:
        predict_url(url)
    else:
        print("Please enter a valid URL.")
