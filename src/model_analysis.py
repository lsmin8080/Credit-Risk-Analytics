from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA_PATH = Path("data/credit_risk_clean.csv")
IMAGE_DIR = Path("images")

IMAGE_DIR.mkdir(exist_ok=True)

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
# Logistic preprocessing
# --------------------------------------------------

log_numeric = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    (
        "onehot",
        OneHotEncoder(handle_unknown="ignore")
    )
])

log_preprocessor = ColumnTransformer([
    ("numeric", log_numeric, numeric_features),
    ("categorical", categorical, categorical_features)
])


# --------------------------------------------------
# Random Forest preprocessing
# --------------------------------------------------

rf_numeric = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

rf_preprocessor = ColumnTransformer([
    ("numeric", rf_numeric, numeric_features),
    ("categorical", categorical, categorical_features)
])


# --------------------------------------------------
# Models
# --------------------------------------------------

logistic_model = Pipeline([
    ("preprocessor", log_preprocessor),
    (
        "classifier",
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        )
    )
])

rf_model = Pipeline([
    ("preprocessor", rf_preprocessor),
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


print("Training Logistic Regression...")
logistic_model.fit(X_train, y_train)

print("Training Random Forest...")
rf_model.fit(X_train, y_train)


# --------------------------------------------------
# ROC probabilities
# --------------------------------------------------

log_prob = logistic_model.predict_proba(X_test)[:, 1]
rf_prob = rf_model.predict_proba(X_test)[:, 1]

log_auc = roc_auc_score(y_test, log_prob)
rf_auc = roc_auc_score(y_test, rf_prob)

log_fpr, log_tpr, _ = roc_curve(y_test, log_prob)
rf_fpr, rf_tpr, _ = roc_curve(y_test, rf_prob)


# --------------------------------------------------
# ROC Curve
# --------------------------------------------------

plt.figure(figsize=(8, 6))

plt.plot(
    log_fpr,
    log_tpr,
    label=f"Logistic Regression (AUC = {log_auc:.3f})"
)

plt.plot(
    rf_fpr,
    rf_tpr,
    label=f"Random Forest (AUC = {rf_auc:.3f})"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Credit Default Model ROC Curve")
plt.legend()

plt.tight_layout()

plt.savefig(
    IMAGE_DIR / "model_roc_curve.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# Random Forest Feature Importance
# --------------------------------------------------

preprocessor = rf_model.named_steps["preprocessor"]
classifier = rf_model.named_steps["classifier"]

feature_names = preprocessor.get_feature_names_out()

importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": classifier.feature_importances_
})

importance = importance.sort_values(
    "Importance",
    ascending=False
)

print("\n" + "=" * 60)
print("TOP 15 RANDOM FOREST FEATURES")
print("=" * 60)

print(
    importance.head(15).to_string(index=False)
)


# --------------------------------------------------
# Feature Importance Chart
# --------------------------------------------------

top_features = importance.head(15).sort_values(
    "Importance"
)

plt.figure(figsize=(9, 7))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.xlabel("Feature Importance")
plt.ylabel("Feature")
plt.title("Top Credit Default Risk Drivers")

plt.tight_layout()

plt.savefig(
    IMAGE_DIR / "feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


print("\nMODEL COMPARISON")
print(f"Logistic ROC-AUC: {log_auc:.4f}")
print(f"Random Forest ROC-AUC: {rf_auc:.4f}")

print("\nCharts saved:")
print("images/model_roc_curve.png")
print("images/feature_importance.png")