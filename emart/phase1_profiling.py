"""
Phase 1 — Data Acquisition & Profiling
Modules: M1.1 Load & Inspect | M1.2 Nulls & Duplicates | M1.3 Auto Profile
"""

import pandas as pd
import numpy as np
import os

# ─────────────────────────────────────────
# M1.1  Load & Inspect Raw Data
# ─────────────────────────────────────────
CSV_PATH = "DMart_South_India_Sales_Data.csv"
df = pd.read_csv(CSV_PATH)

print("=" * 55)
print("M1.1  LOAD & INSPECT RAW DATA")
print("=" * 55)
print(f"Shape        : {df.shape[0]} rows × {df.shape[1]} columns")
print(f"\nColumn dtypes:\n{df.dtypes}")
print(f"\nFirst 3 rows:\n{df.head(3).to_string()}")

# ─────────────────────────────────────────
# M1.2  Missing Values & Duplicates Check
# ─────────────────────────────────────────
print("\n" + "=" * 55)
print("M1.2  MISSING VALUES & DUPLICATES")
print("=" * 55)

null_counts = df.isnull().sum()
null_pct    = (null_counts / len(df) * 100).round(2)
null_report = pd.DataFrame({"null_count": null_counts, "null_%": null_pct})
print(null_report[null_report.null_count > 0] if null_counts.sum() > 0 else "No missing values found OK")

dup_count = df.duplicated().sum()
print(f"\nDuplicate rows : {dup_count}")

# ─────────────────────────────────────────
# M1.3  Automated Profiling Report
# ─────────────────────────────────────────
print("\n" + "=" * 55)
print("M1.3  GENERATING PROFILING REPORT")
print("=" * 55)

try:
    from ydata_profiling import ProfileReport
    profile = ProfileReport(df, title="DMart South India — Data Profile", explorative=True)
    profile.to_file("outputs/profile_report.html")
    print("Profile report saved -> outputs/profile_report.html OK")
except ImportError:
    # Fallback: manual descriptive stats
    print("ydata-profiling not installed — generating manual stats instead.\n")
    desc = df.describe(include="all").T
    desc["skewness"] = df.select_dtypes(include=np.number).skew()
    desc["kurtosis"] = df.select_dtypes(include=np.number).kurt()
    os.makedirs("outputs", exist_ok=True)
    desc.to_csv("outputs/descriptive_stats.csv")
    print("Descriptive stats saved -> outputs/descriptive_stats.csv OK")
    print(df.describe(include=np.number).round(2).to_string())

print("\nPhase 1 complete OK")
