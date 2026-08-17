from pathlib import Path
import pandas as pd

DATA_PATH = Path("data/application_train.csv")
OUTPUT_PATH = Path("data/credit_risk_clean.csv")

# Load raw data
df = pd.read_csv(DATA_PATH)

# Variables selected for credit-risk analysis
features = [
    "SK_ID_CURR",
    "TARGET",
    "NAME_CONTRACT_TYPE",
    "CODE_GENDER",
    "FLAG_OWN_CAR",
    "FLAG_OWN_REALTY",
    "CNT_CHILDREN",
    "AMT_INCOME_TOTAL",
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "AMT_GOODS_PRICE",
    "NAME_INCOME_TYPE",
    "NAME_EDUCATION_TYPE",
    "NAME_FAMILY_STATUS",
    "NAME_HOUSING_TYPE",
    "REGION_POPULATION_RELATIVE",
    "DAYS_BIRTH",
    "DAYS_EMPLOYED",
    "DAYS_REGISTRATION",
    "DAYS_ID_PUBLISH",
    "OWN_CAR_AGE",
    "CNT_FAM_MEMBERS",
    "EXT_SOURCE_1",
    "EXT_SOURCE_2",
    "EXT_SOURCE_3"
]

df = df[features].copy()

# Convert day variables into years
df["AGE_YEARS"] = -df["DAYS_BIRTH"] / 365.25
df["EMPLOYMENT_YEARS"] = -df["DAYS_EMPLOYED"] / 365.25

# Home Credit uses an anomalous DAYS_EMPLOYED value for some observations
df.loc[df["EMPLOYMENT_YEARS"] > 100, "EMPLOYMENT_YEARS"] = pd.NA

# Useful lending ratios
df["CREDIT_INCOME_RATIO"] = (
    df["AMT_CREDIT"] / df["AMT_INCOME_TOTAL"]
)

df["ANNUITY_INCOME_RATIO"] = (
    df["AMT_ANNUITY"] / df["AMT_INCOME_TOTAL"]
)

df["CREDIT_TERM"] = (
    df["AMT_ANNUITY"] / df["AMT_CREDIT"]
)

# Remove original day columns after transformation
df = df.drop(columns=["DAYS_BIRTH", "DAYS_EMPLOYED"])

# Save processed dataset
df.to_csv(OUTPUT_PATH, index=False)

print("=" * 60)
print("CLEAN DATASET CREATED")
print("=" * 60)

print(f"Shape: {df.shape}")
print(f"Default rate: {df['TARGET'].mean():.2%}")
print(f"Duplicate customer IDs: {df['SK_ID_CURR'].duplicated().sum()}")

print("\nMissing values:")
print(
    (df.isnull().mean() * 100)
    .sort_values(ascending=False)
    .head(10)
    .round(2)
)