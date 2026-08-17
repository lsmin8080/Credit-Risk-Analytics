from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

DATA_PATH = Path("data/credit_risk_clean.csv")
IMAGE_DIR = Path("images")

IMAGE_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_PATH)

print("=" * 60)
print("CREDIT RISK EDA")
print("=" * 60)

# --------------------------------------------------
# 1. Overall default rate
# --------------------------------------------------

default_rate = df["TARGET"].mean()

print(f"\nOverall Default Rate: {default_rate:.2%}")


# --------------------------------------------------
# 2. Default rate by contract type
# --------------------------------------------------

contract_risk = (
    df.groupby("NAME_CONTRACT_TYPE")["TARGET"]
    .agg(["mean", "count"])
    .sort_values("mean", ascending=False)
)

contract_risk["mean"] *= 100

print("\nDEFAULT RATE BY CONTRACT TYPE")
print(contract_risk.round(2))


# --------------------------------------------------
# 3. Default rate by education
# --------------------------------------------------

education_risk = (
    df.groupby("NAME_EDUCATION_TYPE")["TARGET"]
    .agg(["mean", "count"])
    .sort_values("mean", ascending=False)
)

education_risk["mean"] *= 100

print("\nDEFAULT RATE BY EDUCATION")
print(education_risk.round(2))


# --------------------------------------------------
# 4. Default rate by income type
# --------------------------------------------------

income_risk = (
    df.groupby("NAME_INCOME_TYPE")["TARGET"]
    .agg(["mean", "count"])
    .sort_values("mean", ascending=False)
)

income_risk["mean"] *= 100

print("\nDEFAULT RATE BY INCOME TYPE")
print(income_risk.round(2))


# --------------------------------------------------
# 5. Age risk bands
# --------------------------------------------------

df["AGE_GROUP"] = pd.cut(
    df["AGE_YEARS"],
    bins=[0, 30, 40, 50, 60, 100],
    labels=["<30", "30-39", "40-49", "50-59", "60+"]
)

age_risk = (
    df.groupby("AGE_GROUP", observed=False)["TARGET"]
    .agg(["mean", "count"])
)

age_risk["mean"] *= 100

print("\nDEFAULT RATE BY AGE")
print(age_risk.round(2))


# --------------------------------------------------
# 6. Credit-to-income risk bands
# --------------------------------------------------

df["CREDIT_INCOME_GROUP"] = pd.qcut(
    df["CREDIT_INCOME_RATIO"],
    q=5,
    duplicates="drop"
)

credit_income_risk = (
    df.groupby(
        "CREDIT_INCOME_GROUP",
        observed=False
    )["TARGET"]
    .agg(["mean", "count"])
)

credit_income_risk["mean"] *= 100

print("\nDEFAULT RATE BY CREDIT / INCOME")
print(credit_income_risk.round(2))


# --------------------------------------------------
# 7. Plot: default rate by age
# --------------------------------------------------

plt.figure(figsize=(8, 5))

age_risk["mean"].plot(kind="bar")

plt.title("Default Rate by Age Group")
plt.xlabel("Age Group")
plt.ylabel("Default Rate (%)")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    IMAGE_DIR / "default_rate_by_age.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 8. Plot: default rate by education
# --------------------------------------------------

plt.figure(figsize=(9, 5))

education_risk["mean"].sort_values().plot(
    kind="barh"
)

plt.title("Default Rate by Education Level")
plt.xlabel("Default Rate (%)")
plt.ylabel("Education Level")
plt.tight_layout()

plt.savefig(
    IMAGE_DIR / "default_rate_by_education.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 9. Plot: EXT_SOURCE_2 vs default
# --------------------------------------------------

plt.figure(figsize=(8, 5))

df[df["TARGET"] == 0]["EXT_SOURCE_2"].hist(
    bins=40,
    alpha=0.6,
    density=True,
    label="Non-Default"
)

df[df["TARGET"] == 1]["EXT_SOURCE_2"].hist(
    bins=40,
    alpha=0.6,
    density=True,
    label="Default"
)

plt.title("EXT_SOURCE_2 Distribution by Default Status")
plt.xlabel("EXT_SOURCE_2")
plt.ylabel("Density")
plt.legend()
plt.tight_layout()

plt.savefig(
    IMAGE_DIR / "ext_source_2_default.png",
    dpi=300
)

plt.close()

print("\nEDA charts saved to images/")