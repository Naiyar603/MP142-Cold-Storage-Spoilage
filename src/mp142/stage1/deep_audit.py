
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[3]

train = pd.read_csv(ROOT / "data/raw/train.csv")
later = pd.read_csv(ROOT / "data/raw/later.csv")
holdout = pd.read_csv(ROOT / "data/raw/holdout_features.csv")

print("\n========== A. ALL COLUMN NAMES ==========")
print("TRAIN:", train.columns.tolist())
print("HOLDOUT:", holdout.columns.tolist())

print("\n========== B. UNIQUE VALUES IN TEXT COLUMNS ==========")
for col in train.select_dtypes(include="object").columns:
    print(f"\n{col}")
    print(train[col].value_counts(dropna=False).to_string())

print("\n========== C. NUMERIC EXTREME VALUES ==========")
for col in train.select_dtypes(include="number").columns:
    print(f"\n{col}")
    print("Smallest values:")
    print(train[col].nsmallest(10).to_list())
    print("Largest values:")
    print(train[col].nlargest(10).to_list())

print("\n========== D. EXACT REPEATED NUMERIC VALUES ==========")
for col in train.select_dtypes(include="number").columns:
    counts = train[col].value_counts()
    repeated = counts[counts >= 10]
    print(f"\n{col}")
    print(repeated.to_string())

print("\n========== E. NUMERIC STATISTICS BY CHAMBER ==========")
numeric = train.select_dtypes(include="number").columns.tolist()
print(
    train.groupby("chamber")[numeric]
    .agg(["min", "mean", "max"])
    .to_string()
)

print("\n========== F. DUPLICATE DETAILS ==========")
print("Exact extra duplicate rows:", train.duplicated().sum())
print("Repeated record IDs:", train["record_id"].duplicated().sum())

print("\n========== G. DATE RANGE ==========")
print("Train:", train["date"].min(), "to", train["date"].max())
print("Later:", later["date"].min(), "to", later["date"].max())
print("Holdout:", holdout["date"].min(), "to", holdout["date"].max())

print("\n========== AUDIT COMPLETED ==========")
