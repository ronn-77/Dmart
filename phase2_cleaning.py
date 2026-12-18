"""
Phase 2 — Data Cleaning & Feature Engineering
Modules: M2.1 Clean dtypes | M2.2 Date features | M2.3 Business metrics | M2.4 Outliers
Saves: outputs/dmart_clean.csv
"""

import pandas as pd
import numpy as np
import os

os.makedirs("outputs", exist_ok=True)

# ─────────────────────────────────────────
# Load raw data
# ─────────────────────────────────────────
df = pd.read_csv("DMart_South_India_Sales_Data.csv")

print("=" * 55)
print("M2.1  CLEAN & FIX DATA TYPES")
print("=" * 55)

# Parse Order Date
df["Order Date"] = pd.to_datetime(df["Order Date"])

# Strip whitespace from string columns
str_cols = df.select_dtypes(include="str").columns
for c in str_cols:
    df[c] = df[c].str.strip()

# Standardise State & City names (title case)
df["State"] = df["State"].str.title()
df["City"]  = df["City"].str.title()

# Drop exact duplicates
before = len(df)
df = df.drop_duplicates().reset_index(drop=True)
print(f"Rows before dedup: {before} -> after: {len(df)}")

# Ensure numeric types
num_cols = ["Sales", "Discount", "Profit", "Quantity", "Profit Margin (%)"]
for c in num_cols:
    df[c] = pd.to_numeric(df[c], errors="coerce")

print("dtypes after cleaning:")
print(df.dtypes)

# ─────────────────────────────────────────
# M2.2  Date Feature Extraction
# ─────────────────────────────────────────
print("\n" + "=" * 55)
print("M2.2  DATE FEATURE EXTRACTION")
print("=" * 55)

df["Year"]        = df["Order Date"].dt.year
df["Month"]       = df["Order Date"].dt.month
df["Month_Name"]  = df["Order Date"].dt.strftime("%b")
df["Quarter"]     = df["Order Date"].dt.quarter.map({1:"Q1",2:"Q2",3:"Q3",4:"Q4"})
df["Day_of_Week"] = df["Order Date"].dt.day_name()
df["Week_No"]     = df["Order Date"].dt.isocalendar().week.astype(int)
df["Is_Weekend"]  = df["Day_of_Week"].isin(["Saturday", "Sunday"]).astype(int)

print("New date columns: Year, Month, Month_Name, Quarter, Day_of_Week, Week_No, Is_Weekend OK")

# ─────────────────────────────────────────
# M2.3  Derived Business Metrics
# ─────────────────────────────────────────
print("\n" + "=" * 55)
print("M2.3  DERIVED BUSINESS METRICS")
print("=" * 55)

df["Discount_Amount"]  = (df["Sales"] * df["Discount"]).round(2)
df["Revenue_per_Unit"] = (df["Sales"] / df["Quantity"]).round(2)
df["Profit_per_Unit"]  = (df["Profit"] / df["Quantity"]).round(2)
df["Is_Loss"]          = (df["Profit"] < 0).astype(int)

print("Derived: Discount_Amount, Revenue_per_Unit, Profit_per_Unit, Is_Loss OK")
print(f"Loss transactions: {df['Is_Loss'].sum()} ({df['Is_Loss'].mean()*100:.1f}%)")

# ─────────────────────────────────────────
# M2.4  Outlier Detection (IQR method)
# ─────────────────────────────────────────
print("\n" + "=" * 55)
print("M2.4  OUTLIER DETECTION (IQR)")
print("=" * 55)

outlier_report = {}
for col in ["Sales", "Profit", "Discount", "Quantity"]:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    n_out = ((df[col] < lower) | (df[col] > upper)).sum()
    outlier_report[col] = {"Q1": Q1, "Q3": Q3, "lower_fence": lower, "upper_fence": upper, "outlier_count": n_out}
    print(f"  {col:20s}: {n_out} outliers  (fence [{lower:.2f}, {upper:.2f}])")

# Save clean dataset
df.to_csv("outputs/dmart_clean.csv", index=False)
print(f"\nClean dataset saved -> outputs/dmart_clean.csv  ({len(df)} rows x {len(df.columns)} cols) OK")
print("\nPhase 2 complete OK")
