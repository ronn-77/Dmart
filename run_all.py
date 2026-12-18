"""
run_all.py — Master runner: executes all phases then launches dashboard
Usage:  python run_all.py
"""

import subprocess
import sys
import os

PYTHON = sys.executable
PHASES = [
    ("Phase 2 — Data Cleaning & Feature Engineering", "phase2_cleaning.py"),
    ("Phase 3 — EDA & Descriptive Statistics",        "phase3_eda.py"),
    ("Phase 4 — Statistical Hypothesis Testing",      "phase4_statistics.py"),
    ("Phase 5 — Predictive Modelling",                "phase5_modelling.py"),
]

print("\n" + "=" * 60)
print("  DMart South India — Full Analytics Pipeline")
print("=" * 60 + "\n")

for label, script in PHASES:
    print(f"\n>>  {label}")
    print("-" * 60)
    result = subprocess.run([PYTHON, script], capture_output=False, text=True)
    if result.returncode != 0:
        print(f"  FAIL  {script} failed — check errors above.")
        sys.exit(1)
    print(f"  OK  {script} completed.")

print("\n" + "=" * 60)
print("  All phases complete!")
print("  Launching dashboard on http://127.0.0.1:8050 …")
print("=" * 60 + "\n")

os.system(f"{PYTHON} dashboard_app.py")
