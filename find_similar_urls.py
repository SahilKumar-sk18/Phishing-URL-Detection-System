import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from feature_extraction import extract_features

# Load training dataset
df = pd.read_csv("dataset/features_urls.csv")

# Separate features and labels
feature_columns = [col for col in df.columns if col not in ["url", "label"]]

X = df[feature_columns]

# URL to investigate
test_url = "https://www.google.com"

# Extract its features
test_features = extract_features(test_url)

# Match the training feature order
test_data = pd.DataFrame(
    [[test_features[col] for col in feature_columns]], columns=feature_columns
)

print("\nGOOGLE FEATURE VALUES")
print("=" * 60)
print(test_data.to_string(index=False))

# Scale training and test features together
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
test_scaled = scaler.transform(test_data)

# Calculate distances
distances = np.sqrt(np.sum((X_scaled - test_scaled) ** 2, axis=1))

df["distance"] = distances

# Show closest legitimate examples
for label in ["good", "bad"]:

    print(f"\nCLOSEST {label.upper()} URLS")
    print("=" * 70)

    result = df[df["label"] == label].nsmallest(10, "distance")

    print(result[["url", "label", "distance"]].to_string(index=False))

print("\nDIAGNOSTIC COMPLETED")
