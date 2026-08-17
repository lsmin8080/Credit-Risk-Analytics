from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA_PATH = Path("data/credit_risk_clean.csv")

df = pd.read_csv(DATA_PATH)

# --------------------------------------------------
# 1. Target and features
# --------------------------------------------------

X = df.drop(columns=["TARGET", "SK_ID_CURR"])
y = df["TARGET"]

categorical_features = X.select_dtypes(
    include=["object", "category"]
).columns.tolist()

numeric_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

print("=" * 60)
print("MODEL DATA")
print("=" * 60)

print(f"Observations: {len(df):,}")
print(f"Features: {X.shape[1]}")
print(f"Default Rate: {y.mean():.2%}")

print(f"\nNumeric Features: {len(numeric_features)}")
print(f"Categorical Features: {len(categorical_features)}")


# --------------------------------------------------
# 2. Preprocessing
# --------------------------------------------------

numeric_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        )
    ]
)

categorical_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "onehot",
            OneHotEncoder(
                handle_unknown="ignore"
            )
        )
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            numeric_pipeline,
            numeric_features
        ),
        (
            "categorical",
            categorical_pipeline,
            categorical_features
        )
    ]
)


# --------------------------------------------------
# 3. Train / test split
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTRAIN / TEST SPLIT")
print(f"Training observations: {len(X_train):,}")
print(f"Testing observations: {len(X_test):,}")


# --------------------------------------------------
# 4. Logistic Regression
# --------------------------------------------------

model = Pipeline(
    steps=[
        (
            "preprocessor",
            preprocessor
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced"
            )
        )
    ]
)

print("\nTraining Logistic Regression...")

model.fit(X_train, y_train)

print("Training complete.")


# --------------------------------------------------
# 5. Predictions
# --------------------------------------------------

predicted_probability = model.predict_proba(X_test)[:, 1]
predicted_class = model.predict(X_test)

auc = roc_auc_score(
    y_test,
    predicted_probability
)


# --------------------------------------------------
# 6. Model performance
# --------------------------------------------------

print("\n" + "=" * 60)
print("LOGISTIC REGRESSION PERFORMANCE")
print("=" * 60)

print(f"\nROC-AUC: {auc:.4f}")

print("\nCONFUSION MATRIX")
print(
    confusion_matrix(
        y_test,
        predicted_class
    )
)

print("\nCLASSIFICATION REPORT")
print(
    classification_report(
        y_test,
        predicted_class,
        digits=4
    )
)