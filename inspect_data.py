
import pandas as pd
import numpy as np

# Step 1: Load dataset
file_path = "data/raw/Telco-Customer-Churn.csv"

df = pd.read_csv(file_path)

# Step 2: Display first five rows
print("\n--- FIRST FIVE ROWS ---")
print(df.head())

# Step 3: Dataset dimensions
print("\n--- DATASET SHAPE ---")
print(df.shape)

# Step 4: Dataset information
print("\n--- DATASET INFORMATION ---")
df.info()

# Step 5: Statistical summary
print("\n--- STATISTICAL SUMMARY ---")
print(df.describe(include="all"))

# Step 6: Missing values
print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

# Step 7: Duplicate records
print("\n--- DUPLICATES ---")
print(df.duplicated().sum())

# Step 8: Churn distribution
print("\n--- CHURN DISTRIBUTION ---")
print(df["Churn"].value_counts())

print("\nDataset inspection completed!")
# Check blank values in TotalCharges

blank_values = df["TotalCharges"].astype(str).str.strip().eq("").sum()

print("\n--- BLANK TOTAL CHARGES ---")
print(blank_values)

# Display records with blank TotalCharges
print("\n--- RECORDS WITH BLANK TOTAL CHARGES ---")

print(
    df[df["TotalCharges"].astype(str).str.strip() == ""]
)