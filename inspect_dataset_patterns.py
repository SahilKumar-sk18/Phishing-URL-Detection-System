import pandas as pd

df = pd.read_csv("dataset/features_urls.csv")

print("\nDATASET LABEL COUNTS")
print(df["label"].value_counts())

# Check short legitimate URLs
good = df[df["label"] == "good"].copy()

print("\nSHORT LEGITIMATE URLS")
print("=" * 60)

short_good = good.nsmallest(20, "url_length")

print(
    short_good[
        ["url", "url_length", "domain_length", "dots", "digits", "path_length"]
    ].to_string(index=False)
)

# Check URLs with short length and no digits
print("\nSHORT URL DISTRIBUTION")
print("=" * 60)

for label in ["good", "bad"]:

    subset = df[df["label"] == label]

    count = len(subset[(subset["url_length"] <= 25) & (subset["digits"] == 0)])

    print(label, ":", count)

# Check label distribution by URL length
print("\nAVERAGE URL LENGTH")
print(df.groupby("label")["url_length"].mean())
