"""
Phase 5 — Predictive Modelling
Modules: M5.1 Profit Regression | M5.2 Feature Importance | M5.3 Sales Forecasting
Saves: outputs/model_metrics.csv + outputs/dmart_model.pkl + charts
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import os, pickle

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model  import LinearRegression
from sklearn.ensemble      import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics       import r2_score, mean_squared_error, mean_absolute_error

os.makedirs("outputs/charts", exist_ok=True)
sns.set_theme(style="whitegrid")
PALETTE = ["#3b82d4","#7c5cd8","#16a34a","#d97706","#dc2626","#0891b2"]

df = pd.read_csv("outputs/dmart_clean.csv", parse_dates=["Order Date"])

# ─────────────────────────────────────────
# M5.1  Profit Prediction — Regression
# ─────────────────────────────────────────
print("=" * 55)
print("M5.1  Profit Prediction Model")
print("=" * 55)

# Encode categoricals
df_ml = df.copy()
le = {}
for col in ["Category","Sub Category","State","City","Region","Quarter","Day_of_Week"]:
    if col in df_ml.columns:
        enc = LabelEncoder()
        df_ml[col + "_enc"] = enc.fit_transform(df_ml[col].astype(str))
        le[col] = enc

FEATURES = ["Sales","Discount","Quantity","Category_enc","Sub Category_enc",
            "State_enc","Region_enc","Month","Quarter_enc","Discount_Amount"]
TARGET   = "Profit"

X = df_ml[FEATURES].fillna(0)
y = df_ml[TARGET].fillna(0)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

models = {
    "Linear Regression":    LinearRegression(),
    "Random Forest":        RandomForestRegressor(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1),
    "Gradient Boosting":    GradientBoostingRegressor(n_estimators=200, max_depth=5, random_state=42),
}

metrics_rows = []
best_model = None
best_r2    = -999

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    r2   = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae  = mean_absolute_error(y_test, y_pred)
    cv   = cross_val_score(model, X, y, cv=5, scoring="r2").mean()
    metrics_rows.append({"Model": name, "R2": round(r2,4), "RMSE": round(rmse,2),
                         "MAE": round(mae,2), "CV R2 (5-fold)": round(cv,4)})
    print(f"  {name:25s}: R2={r2:.4f}  RMSE={rmse:.2f}  MAE={mae:.2f}  CV-R2={cv:.4f}")
    if r2 > best_r2:
        best_r2    = r2
        best_model = model
        best_name  = name
        best_preds = y_pred

metrics_df = pd.DataFrame(metrics_rows)
metrics_df.to_csv("outputs/model_metrics.csv", index=False)
print(f"\nBest model: {best_name}  (R2={best_r2:.4f})")

# Actual vs Predicted plot
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
axes[0].scatter(y_test, best_preds, alpha=0.4, s=15, color=PALETTE[0])
lim = [min(y_test.min(), best_preds.min()), max(y_test.max(), best_preds.max())]
axes[0].plot(lim, lim, "r--", lw=1.5)
axes[0].set_xlabel("Actual Profit (Rs.)")
axes[0].set_ylabel("Predicted Profit (Rs.)")
axes[0].set_title(f"M5.1 — Actual vs Predicted\n{best_name}  R2={best_r2:.4f}", fontsize=11, fontweight="bold")

residuals = y_test - best_preds
axes[1].scatter(best_preds, residuals, alpha=0.4, s=15, color=PALETTE[1])
axes[1].axhline(0, color="#dc2626", lw=1.5)
axes[1].set_xlabel("Predicted Profit (Rs.)")
axes[1].set_ylabel("Residuals (Rs.)")
axes[1].set_title("M5.1 — Residual Plot", fontsize=11, fontweight="bold")

plt.tight_layout()
plt.savefig("outputs/charts/m5_1_actual_vs_predicted.png", dpi=150, bbox_inches="tight")
plt.close()
print("  -> outputs/charts/m5_1_actual_vs_predicted.png OK")

# Model comparison bar
fig, ax = plt.subplots(figsize=(9, 5))
ax.bar(metrics_df["Model"], metrics_df["R2"], color=PALETTE[:len(metrics_df)])
ax.set_ylim(0, 1)
ax.set_ylabel("R2 Score")
ax.set_title("M5.1 — Model Comparison (R2)", fontsize=12, fontweight="bold")
for i, v in enumerate(metrics_df["R2"]):
    ax.text(i, v + 0.01, f"{v:.4f}", ha="center", fontsize=10, fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/charts/m5_1_model_comparison.png", dpi=150, bbox_inches="tight")
plt.close()

# Save best model
with open("outputs/dmart_model.pkl", "wb") as f:
    pickle.dump({"model": best_model, "features": FEATURES, "encoders": le}, f)
print(f"  -> Best model saved -> outputs/dmart_model.pkl OK")

# ─────────────────────────────────────────
# M5.2  Feature Importance
# ─────────────────────────────────────────
print("\n" + "=" * 55)
print("M5.2  Feature Importance")
print("=" * 55)

# Use feature_importances_ for tree models, abs(coef_) for linear models
if hasattr(best_model, "feature_importances_"):
    importances = best_model.feature_importances_
else:
    importances = np.abs(best_model.coef_) / (np.abs(best_model.coef_).sum() + 1e-9)

feat_imp = pd.Series(importances, index=FEATURES).sort_values(ascending=True)
fig, ax = plt.subplots(figsize=(10, 6))
colors_fi = [PALETTE[0] if v >= feat_imp.median() else "#cbd5e1" for v in feat_imp.values]
ax.barh(feat_imp.index, feat_imp.values, color=colors_fi, edgecolor="white")
ax.set_xlabel("Feature Importance Score")
ax.set_title(f"M5.2 — Feature Importance ({best_name})", fontsize=13, fontweight="bold")
for i, (k, v) in enumerate(feat_imp.items()):
    ax.text(v + 0.001, i, f"{v:.4f}", va="center", fontsize=9)
plt.tight_layout()
plt.savefig("outputs/charts/m5_2_feature_importance.png", dpi=150, bbox_inches="tight")
plt.close()
print("  -> outputs/charts/m5_2_feature_importance.png OK")
print(feat_imp.sort_values(ascending=False).to_string())

# ─────────────────────────────────────────
# M5.3  Sales Forecasting (ARIMA-style trend)
# ─────────────────────────────────────────
print("\n" + "=" * 55)
print("M5.3  Sales Forecasting")
print("=" * 55)

monthly_sales = (df.groupby(["Year","Month"])["Sales"].sum()
                   .reset_index()
                   .assign(Date=lambda x: pd.to_datetime(x[["Year","Month"]].assign(day=1)))
                   .sort_values("Date")
                   .set_index("Date")["Sales"])

# Simple rolling-window forecast using linear extrapolation
n_forecast = 3
x_num = np.arange(len(monthly_sales))
m, b  = np.polyfit(x_num, monthly_sales.values, 1)
trend_line = m * x_num + b

# Forecast next 3 months
last_date = monthly_sales.index[-1]
future_dates = pd.date_range(last_date + pd.offsets.MonthBegin(1), periods=n_forecast, freq="MS")
future_x     = np.arange(len(monthly_sales), len(monthly_sales) + n_forecast)
forecast_vals = m * future_x + b

# Rolling mean residual std for confidence band
resid_std = (monthly_sales.values - trend_line).std()

fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(monthly_sales.index, monthly_sales.values/1e3, lw=2, color=PALETTE[0], label="Historical Sales")
ax.plot(monthly_sales.index, trend_line/1e3, "--", lw=1.5, color=PALETTE[2], label="Trend Line")
ax.plot(future_dates, forecast_vals/1e3, "o--", lw=2, color=PALETTE[4], markersize=7, label="Forecast (3 months)")
ax.fill_between(future_dates,
                (forecast_vals - 1.96*resid_std)/1e3,
                (forecast_vals + 1.96*resid_std)/1e3,
                color=PALETTE[4], alpha=0.15, label="95% CI")
ax.set_ylabel("Sales (Rs.K)")
ax.set_title("M5.3 — Sales Forecast (Next 3 Months)", fontsize=13, fontweight="bold")
ax.legend()
ax.grid(True, alpha=0.4)
plt.tight_layout()
plt.savefig("outputs/charts/m5_3_sales_forecast.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"  Forecast for next 3 months:")
for d, v in zip(future_dates, forecast_vals):
    print(f"    {d.strftime('%b %Y')} : Rs.{v:,.0f}")
print("  -> outputs/charts/m5_3_sales_forecast.png OK")
print("\nPhase 5 complete OK")
