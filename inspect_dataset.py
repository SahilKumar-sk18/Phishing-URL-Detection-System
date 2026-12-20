import pandas as pd

# Load dataset
df = pd.read_csv("dataset/phishing_site_urls.csv")

# Display first five rows
print("\nFirst 5 rows:")
print(df.head())

# Display dataset information
print("\nDataset Information:")
print(df.info())

# Display column names
print("\nColumn Names:")
print(df.columns)

# Display number of rows and columns
print("\nDataset Shape:")
print(df.shape)

# Display label distribution
print("\nLabel Distribution:")
print(df.iloc[:, -1].value_counts())
