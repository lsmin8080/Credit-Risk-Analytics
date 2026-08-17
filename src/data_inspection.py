from pathlib import Path
import pandas as pd

DATA_PATH = Path("data/application_train.csv")

df = pd.read_csv(DATA_PATH)

print("=" * 60)
print("DATASET SHAPE")
print("=" * 60)
print(df.shape)

print("\n" + "=" * 60)
print("TARGET DISTRIBUTION")
print("=" * 60)
print(df["TARGET"].value_counts())
print(df["TARGET"].value_counts(normalize=True))

print("\n" + "=" * 60)
print("FIRST 20 COLUMNS")
print("=" * 60)
print(df.columns[:20].tolist())

print("\n" + "=" * 60)
print("MISSING VALUES - TOP 20")
print("=" * 60)
missing = df.isnull().mean().sort_values(ascending=False).head(20)
print((missing * 100).round(2))