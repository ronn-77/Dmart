"""
Phase 3 — EDA & Descriptive Statistics
Modules: M3.1 Univariate | M3.2 Category | M3.3 Geo | M3.4 Time-Series | M3.5 Correlation
Saves all charts to outputs/charts/
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import os

os.makedirs("outputs/charts", exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted")
PALETTE = ["#3b82d4", "#7c5cd8", "#16a34a", "#d97706", "#dc2626", "#0891b2"]

df = pd.read_csv("outputs/dmart_clean.csv", parse_dates=["Order Date"])

# ─────────────────────────────────────────
# M3.1  Univariate Analysis
# ─────────────────────────────────────────
print("M3.1  Univariate Analysis …")

fig, axes = plt.subplots(2, 3, figsize=(16, 9))
fig.suptitle("M3.1 — Univariate Distributions", fontsize=15, fontweight="bold", y=1.01)

cols = ["Sales", "Profit", "Quantity", "Discount", "Profit Margin (%)", "Discount_Amount"]
titles = ["Sales (₹)", "Profit (₹)", "Quantity Sold", "Discount Rate", "Profit Margin (%)", "Discount Amount (₹)"]

for ax, col, title in zip(axes.flat, cols, titles):
    data = df[col].dropna()
    ax.hist(data, bins=40, color=PALETTE[0], edgecolor="white", alpha=0.85)
    ax.axvline(data.mean(),   color="#dc2626", linestyle="--", lw=1.5, label=f"Mean {data.mean():.1f}")
    ax.axvline(data.median(), color="#16a34a", linestyle="-",  lw=1.5, label=f"Median {data.median():.1f}")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel(col)
    ax.set_ylabel("Count")
    ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig("outputs/charts/m3_1_univariate.png", dpi=150, bbox_inches="tight")
plt.close()
print("  -> outputs/charts/m3_1_univariate.png OK")

# ─────────────────────────────────────────
# M3.2  Category & Sub-Category Analysis
# ─────────────────────────────────────────
print("M3.2  Category Analysis …")

cat_grp = df.groupby("Category").agg(
    Total_Sales=("Sales", "sum"),
    Total_Profit=("Profit", "sum"),
    Avg_Margin=("Profit Margin (%)", "mean"),
    Count=("Sales", "count")
).sort_values("Total_Sales", ascending=False).reset_index()

# --- Grouped bar: Sales & Profit by Category
fig, ax = plt.subplots(figsize=(14, 6))
x = np.arange(len(cat_grp))
width = 0.4
bars1 = ax.bar(x - width/2, cat_grp["Total_Sales"]/1e6,  width, label="Total Sales (₹M)",  color=PALETTE[0], alpha=0.9)
bars2 = ax.bar(x + width/2, cat_grp["Total_Profit"]/1e6, width, label="Total Profit (₹M)", color=PALETTE[2], alpha=0.9)
ax.set_xticks(x)
ax.set_xticklabels(cat_grp["Category"], rotation=30, ha="right", fontsize=10)
ax.set_ylabel("Amount (₹ Millions)")
ax.set_title("M3.2 — Sales & Profit by Category", fontsize=13, fontweight="bold")
ax.legend()
ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))
for bar in bars1: ax.annotate(f"₹{bar.get_height():.1f}M", xy=(bar.get_x()+bar.get_width()/2, bar.get_height()),
                               xytext=(0,3), textcoords="offset points", ha="center", fontsize=7)
plt.tight_layout()
plt.savefig("outputs/charts/m3_2_category_bar.png", dpi=150, bbox_inches="tight")
plt.close()

# --- Profit margin bar (sorted)
fig, ax = plt.subplots(figsize=(12, 5))
margin_sorted = cat_grp.sort_values("Avg_Margin", ascending=True)
colors_bar = [PALETTE[2] if v >= 0 else PALETTE[4] for v in margin_sorted["Avg_Margin"]]
ax.barh(margin_sorted["Category"], margin_sorted["Avg_Margin"], color=colors_bar, edgecolor="white")
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("Average Profit Margin (%)")
ax.set_title("M3.2 — Avg Profit Margin by Category", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/charts/m3_2_margin_bar.png", dpi=150, bbox_inches="tight")
plt.close()

# --- Pareto chart
cumulative = cat_grp["Total_Sales"].cumsum() / cat_grp["Total_Sales"].sum() * 100
fig, ax1 = plt.subplots(figsize=(13, 5))
ax2 = ax1.twinx()
ax1.bar(cat_grp["Category"], cat_grp["Total_Sales"]/1e6, color=PALETTE[0], alpha=0.85)
ax2.plot(cat_grp["Category"], cumulative, color=PALETTE[4], marker="o", lw=2)
ax2.axhline(80, color="#d97706", linestyle="--", lw=1.2, label="80% threshold")
ax1.set_xticklabels(cat_grp["Category"], rotation=30, ha="right")
ax1.set_ylabel("Sales (₹M)", color=PALETTE[0])
ax2.set_ylabel("Cumulative %", color=PALETTE[4])
ax2.set_ylim(0, 110)
ax1.set_title("M3.2 — Pareto Chart (Sales by Category)", fontsize=13, fontweight="bold")
ax2.legend(loc="upper left")
plt.tight_layout()
plt.savefig("outputs/charts/m3_2_pareto.png", dpi=150, bbox_inches="tight")
plt.close()
print("  -> 3 category charts saved OK")

# ─────────────────────────────────────────
# M3.3  Geo Analysis
# ─────────────────────────────────────────
print("M3.3  Geo Analysis …")

state_grp = df.groupby("State").agg(
    Total_Sales=("Sales","sum"),
    Total_Profit=("Profit","sum"),
    Avg_Margin=("Profit Margin (%)","mean"),
    Transactions=("Sales","count")
).sort_values("Total_Sales", ascending=False).reset_index()

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
# Sales by State
axes[0].barh(state_grp["State"][::-1], state_grp["Total_Sales"][::-1]/1e6, color=PALETTE[0], edgecolor="white")
axes[0].set_xlabel("Total Sales (₹M)")
axes[0].set_title("Sales by State", fontsize=12, fontweight="bold")
# Profit by State
axes[1].barh(state_grp["State"][::-1], state_grp["Total_Profit"][::-1]/1e6, color=PALETTE[2], edgecolor="white")
axes[1].set_xlabel("Total Profit (₹M)")
axes[1].set_title("Profit by State", fontsize=12, fontweight="bold")
fig.suptitle("M3.3 — Geographic Performance", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/charts/m3_3_state_bars.png", dpi=150, bbox_inches="tight")
plt.close()

# Top / Bottom 10 cities
city_grp = df.groupby("City").agg(Total_Sales=("Sales","sum"), Total_Profit=("Profit","sum")).reset_index()
top10    = city_grp.nlargest(10, "Total_Sales")
bot10    = city_grp.nsmallest(10, "Total_Sales")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
axes[0].barh(top10["City"][::-1], top10["Total_Sales"][::-1]/1e3, color=PALETTE[0])
axes[0].set_xlabel("Sales (₹K)")
axes[0].set_title("Top 10 Cities by Sales", fontsize=11, fontweight="bold")
axes[1].barh(bot10["City"][::-1], bot10["Total_Sales"][::-1]/1e3, color=PALETTE[4])
axes[1].set_xlabel("Sales (₹K)")
axes[1].set_title("Bottom 10 Cities by Sales", fontsize=11, fontweight="bold")
fig.suptitle("M3.3 — City Performance", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/charts/m3_3_cities.png", dpi=150, bbox_inches="tight")
plt.close()
print("  -> 2 geo charts saved OK")

# ─────────────────────────────────────────
# M3.4  Time-Series & Seasonality
# ─────────────────────────────────────────
print("M3.4  Time-Series Analysis …")

monthly = df.groupby(["Year","Month"]).agg(Sales=("Sales","sum"), Profit=("Profit","sum")).reset_index()
monthly["Date"] = pd.to_datetime(monthly[["Year","Month"]].assign(day=1))
monthly.sort_values("Date", inplace=True)

fig, axes = plt.subplots(2, 1, figsize=(14, 9), sharex=True)
for yr, grp in monthly.groupby("Year"):
    axes[0].plot(grp["Date"], grp["Sales"]/1e3,  marker="o", markersize=4, label=str(yr))
    axes[1].plot(grp["Date"], grp["Profit"]/1e3, marker="o", markersize=4, label=str(yr))
axes[0].set_ylabel("Sales (₹K)")
axes[0].set_title("Monthly Sales Trend", fontsize=12, fontweight="bold")
axes[0].legend(title="Year")
axes[1].set_ylabel("Profit (₹K)")
axes[1].set_title("Monthly Profit Trend", fontsize=12, fontweight="bold")
axes[1].legend(title="Year")
fig.suptitle("M3.4 — Time-Series Trends (2015–2018)", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/charts/m3_4_monthly_trend.png", dpi=150, bbox_inches="tight")
plt.close()

# YoY bar
yoy = df.groupby("Year").agg(Sales=("Sales","sum"), Profit=("Profit","sum")).reset_index()
fig, ax = plt.subplots(figsize=(9, 5))
x = np.arange(len(yoy))
ax.bar(x - 0.2, yoy["Sales"]/1e6,  0.4, label="Sales (₹M)",  color=PALETTE[0])
ax.bar(x + 0.2, yoy["Profit"]/1e6, 0.4, label="Profit (₹M)", color=PALETTE[2])
ax.set_xticks(x)
ax.set_xticklabels(yoy["Year"].astype(str))
ax.set_ylabel("₹ Millions")
ax.set_title("M3.4 — Year-on-Year Performance", fontsize=13, fontweight="bold")
ax.legend()
plt.tight_layout()
plt.savefig("outputs/charts/m3_4_yoy.png", dpi=150, bbox_inches="tight")
plt.close()

# Monthly seasonality heatmap
pivot = df.groupby(["Year","Month"])["Sales"].sum().unstack(fill_value=0)
fig, ax = plt.subplots(figsize=(13, 4))
sns.heatmap(pivot/1e3, annot=True, fmt=".0f", cmap="Blues", linewidths=0.5, ax=ax,
            xticklabels=["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"])
ax.set_title("M3.4 — Monthly Sales Heatmap (₹K)", fontsize=13, fontweight="bold")
ax.set_ylabel("Year")
plt.tight_layout()
plt.savefig("outputs/charts/m3_4_seasonality_heatmap.png", dpi=150, bbox_inches="tight")
plt.close()
print("  -> 3 time-series charts saved OK")

# ─────────────────────────────────────────
# M3.5  Correlation & Bivariate Analysis
# ─────────────────────────────────────────
print("M3.5  Correlation Analysis …")

# Correlation heatmap
num_df = df[["Sales","Discount","Profit","Quantity","Profit Margin (%)","Discount_Amount","Revenue_per_Unit","Profit_per_Unit"]]
corr = num_df.corr()
fig, ax = plt.subplots(figsize=(10, 8))
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm", center=0,
            linewidths=0.5, ax=ax, square=True, cbar_kws={"shrink": 0.8})
ax.set_title("M3.5 — Correlation Matrix (Numeric Features)", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/charts/m3_5_correlation_heatmap.png", dpi=150, bbox_inches="tight")
plt.close()

# Scatter: Discount vs Profit Margin
fig, ax = plt.subplots(figsize=(9, 6))
scatter = ax.scatter(df["Discount"], df["Profit Margin (%)"],
                     c=df["Sales"], cmap="Blues", alpha=0.5, s=20, edgecolors="none")
plt.colorbar(scatter, ax=ax, label="Sales (₹)")
# regression line
m, b = np.polyfit(df["Discount"].dropna(), df["Profit Margin (%)"].dropna(), 1)
x_line = np.linspace(df["Discount"].min(), df["Discount"].max(), 100)
ax.plot(x_line, m*x_line + b, color="#dc2626", lw=2, label=f"Trend: y={m:.1f}x+{b:.1f}")
ax.set_xlabel("Discount Rate")
ax.set_ylabel("Profit Margin (%)")
ax.set_title("M3.5 — Discount vs Profit Margin", fontsize=13, fontweight="bold")
ax.legend()
plt.tight_layout()
plt.savefig("outputs/charts/m3_5_discount_vs_margin.png", dpi=150, bbox_inches="tight")
plt.close()

# Violin: Sales by Category
fig, ax = plt.subplots(figsize=(14, 6))
top_cats = df["Category"].value_counts().head(8).index
sns.violinplot(data=df[df["Category"].isin(top_cats)], x="Category", y="Sales",
               palette=PALETTE, ax=ax, inner="quartile")
ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right")
ax.set_title("M3.5 — Sales Distribution by Category (Violin)", fontsize=13, fontweight="bold")
ax.set_ylabel("Sales (₹)")
plt.tight_layout()
plt.savefig("outputs/charts/m3_5_violin_sales_category.png", dpi=150, bbox_inches="tight")
plt.close()

# Box: Profit by State
fig, ax = plt.subplots(figsize=(12, 6))
sns.boxplot(data=df, x="State", y="Profit", palette=PALETTE[:len(df["State"].unique())], ax=ax)
ax.set_title("M3.5 — Profit Distribution by State", fontsize=13, fontweight="bold")
ax.set_ylabel("Profit (₹)")
plt.tight_layout()
plt.savefig("outputs/charts/m3_5_box_profit_state.png", dpi=150, bbox_inches="tight")
plt.close()

print("  -> 4 correlation/bivariate charts saved OK")
print("\nPhase 3 complete OK")
