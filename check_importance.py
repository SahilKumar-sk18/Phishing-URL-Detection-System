import joblib
import pandas as pd

# Load trained model
saved_data = joblib.load("models/phishing_model.pkl")
model = saved_data["model"]
feature_columns = saved_data["feature_columns"]

# Display feature importance
importance = pd.DataFrame(
    {"Feature": feature_columns, "Importance": model.feature_importances_}
)

importance = importance.sort_values(by="Importance", ascending=False)

print("\nMODEL FEATURE IMPORTANCE")
print("=" * 45)
print(importance.to_string(index=False))
