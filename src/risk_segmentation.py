from pathlib import Path

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


DATA_PATH = Path("data/credit_risk_clean.csv")
OUTPUT_PATH = Path("data/credit_risk_scored.csv")


# --------------------------------------------------
# Load data
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

X = df.drop(columns=["TARGET", "SK_ID_CURR"])
y = df["TARGET"]


categorical_features = X.select_dtypes(
    include=["object", "category", "str"]
).columns.tolist()

numeric_features = X.select_dtypes(
    include=["number"]
).columns.tolist()


# --------------------------------------------------
# Train / test split
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# --------------------------------------------------
# Preprocessing
# --------------------------------------------------

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    (
        "onehot",
        OneHotEncoder(handle_unknown="ignore")
    )
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])


# --------------------------------------------------
# Random Forest
# --------------------------------------------------

model = Pipeline([
    ("preprocessor", preprocessor),
    (
        "classifier",
        RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=20,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )
    )
])


print("Training credit risk model...")

model.fit(X_train, y_train)

print("Training complete.")


# --------------------------------------------------
# Generate Probability of Default
# --------------------------------------------------

default_probability = model.predict_proba(X)[:, 1]

scored = df.copy()

scored["DEFAULT_PROBABILITY"] = default_probability


# --------------------------------------------------
# Risk segmentation
# --------------------------------------------------

def assign_risk_segment(probability):

    if probability < 0.30:
        return "Low Risk"

    elif probability < 0.60:
        return "Medium Risk"

    else:
        return "High Risk"


scored["RISK_SEGMENT"] = scored[
    "DEFAULT_PROBABILITY"
].apply(assign_risk_segment)


# --------------------------------------------------
# Results
# --------------------------------------------------

print("\n" + "=" * 60)
print("CREDIT RISK SEGMENTATION")
print("=" * 60)

segment_summary = (
    scored
    .groupby("RISK_SEGMENT")
    .agg(
        Customers=("SK_ID_CURR", "count"),
        Average_PD=("DEFAULT_PROBABILITY", "mean"),
        Actual_Default_Rate=("TARGET", "mean")
    )
)

segment_summary["Average_PD"] *= 100
segment_summary["Actual_Default_Rate"] *= 100

print(segment_summary.round(2))


# --------------------------------------------------
# Save scored dataset
# --------------------------------------------------

scored.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\nScored dataset saved:")
print(OUTPUT_PATH)