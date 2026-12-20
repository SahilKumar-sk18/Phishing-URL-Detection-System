import pandas as pd
from feature_extraction import extract_features

# Load training feature dataset
df = pd.read_csv("dataset/features_urls.csv")

test_urls = [
    "https://www.google.com",
    "https://www.wikipedia.org",
    "https://www.microsoft.com",
]

feature_columns = [col for col in df.columns if col not in ["url", "label"]]

for url in test_urls:

    print("\n" + "=" * 60)
    print("TEST URL:", url)

    # Extract features
    features = extract_features(url)

    print("\nExtracted features:")
    print(features)

    # Compare feature averages by class
    print("\nTraining dataset averages:")
    print(df.groupby("label")[feature_columns].mean().round(2))

    # Check whether the domain appears in the dataset
    domain = url.split("//")[-1].split("/")[0]

    matching_rows = df[
        df["url"]
        .astype(str)
        .str.contains(domain.replace(".", r"\."), case=False, regex=True)
    ]

    print("\nMatching training records:", len(matching_rows))

    if len(matching_rows) > 0:
        print(matching_rows[["url", "label"]].head(10))

    print("=" * 60)
