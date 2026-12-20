import pandas as pd
import joblib
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
import tldextract
from urllib.parse import urlparse

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import SGDClassifier

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from feature_extraction import normalize_url_text

print("Loading feature dataset...")

df = pd.read_csv("dataset/features_urls.csv")

# Numerical feature columns
feature_columns = [col for col in df.columns if col not in ["url", "label"]]

# Prepare input data
X = df[["url"] + feature_columns].copy()

# Normalize URL text
X["url"] = X["url"].apply(normalize_url_text)

# Convert labels
y = df["label"].map({"good": 0, "bad": 1})

if y.isna().any():
    raise ValueError("Dataset contains unknown labels!")

print("\nDataset loaded successfully!")
print("Total records:", len(df))
print("Numerical features:", len(feature_columns))

# Split dataset
print("\nSplitting dataset...")

# Extract registrable domain for each URL
extractor = tldextract.TLDExtract(suffix_list_urls=None)


def get_domain_group(url):

    url = str(url).strip()

    try:
        if "://" not in url:
            parsed = urlparse("//" + url)
        else:
            parsed = urlparse(url)

        hostname = parsed.hostname or ""

    except ValueError:
        hostname = ""

    hostname = hostname.lower()

    if not hostname:
        return "invalid_" + url

    extracted = extractor(hostname)

    if extracted.domain and extracted.suffix:
        return extracted.domain + "." + extracted.suffix

    return hostname


groups = X["url"].apply(get_domain_group)

# Create a stratified domain-grouped split
splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

train_indices, test_indices = next(splitter.split(X, y, groups))

X_train = X.iloc[train_indices]
X_test = X.iloc[test_indices]

y_train = y.iloc[train_indices]
y_test = y.iloc[test_indices]

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("Unique training domains:", groups.iloc[train_indices].nunique())

print("Unique testing domains:", groups.iloc[test_indices].nunique())

print(
    "Overlapping domains:",
    len(set(groups.iloc[train_indices]) & set(groups.iloc[test_indices])),
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# Character-level TF-IDF + numerical features
preprocessor = ColumnTransformer(
    transformers=[
        (
            "url_characters",
            TfidfVectorizer(
                analyzer="char",
                ngram_range=(2, 5),
                min_df=2,
                max_features=30000,
                sublinear_tf=True,
                lowercase=True,
            ),
            "url",
        ),
        ("numerical_features", StandardScaler(), feature_columns),
    ]
)

# Complete machine learning pipeline
model = Pipeline(
    [
        ("preprocessor", preprocessor),
        (
            "classifier",
            SGDClassifier(
                loss="log_loss",
                alpha=0.00001,
                max_iter=30,
                tol=0.001,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            ),
        ),
    ]
)

# Train
print("\nTraining character-level ML model...")
print("This may take some time.")

model.fit(X_train, y_train)

print("\nTraining completed!")

# Evaluate
print("\nTesting model...")

y_pred = model.predict(X_test)
# Calculate confusion matrix values
tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()

# Calculate error rates
false_positive_rate = fp / (fp + tn)
false_negative_rate = fn / (fn + tp)

# Calculate ROC-AUC
y_probability = model.predict_proba(X_test)[:, 1]
roc_auc = roc_auc_score(y_test, y_probability)

print("\nAdditional Evaluation Metrics:")

print("False Positive Rate:", round(false_positive_rate * 100, 2), "%")

print("False Negative Rate:", round(false_negative_rate * 100, 2), "%")

print("ROC-AUC Score:", round(roc_auc, 4))

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")

print(
    classification_report(
        y_test, y_pred, labels=[0, 1], target_names=["Legitimate", "Phishing"]
    )
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Save complete pipeline
joblib.dump(
    {"model": model, "feature_columns": feature_columns}, "models/phishing_model.pkl"
)

print("\nModel saved successfully!")
print("Location: models/phishing_model.pkl")
