import pandas as pd

# Step 1: Load original dataset
df = pd.read_csv("dataset/phishing_site_urls.csv")

print("Original dataset shape:", df.shape)

# Step 2: Clean column names
df.columns = df.columns.str.strip().str.lower()

# Step 3: Clean URL and label text
df["url"] = df["url"].astype("string").str.strip()
df["label"] = df["label"].astype("string").str.strip().str.lower()

# Step 4: Remove missing values
df = df.dropna(subset=["url", "label"])

# Remove empty URLs
df = df[df["url"] != ""]

# Step 5: Keep only valid labels
df = df[df["label"].isin(["good", "bad"])]

# Step 6: Remove exact duplicate records
before = len(df)
df = df.drop_duplicates()
print("Exact duplicates removed:", before - len(df))

# Step 7: Find URLs having conflicting labels
label_counts = df.groupby("url")["label"].nunique()
conflicting_urls = label_counts[label_counts > 1].index

print("URLs with conflicting labels:", len(conflicting_urls))

# Remove URLs with conflicting labels
df = df[~df["url"].isin(conflicting_urls)]

# Step 8: Remove duplicate URLs with the same label
before = len(df)
df = df.drop_duplicates(subset=["url"])
print("Duplicate URLs removed:", before - len(df))

# Step 9: Display cleaned dataset information
print("\nCleaned Dataset Shape:", df.shape)

print("\nFinal Label Distribution:")
print(df["label"].value_counts())

# Step 10: Save cleaned dataset
df.to_csv("dataset/cleaned_urls.csv", index=False)

print("\nCleaned dataset saved successfully!")
