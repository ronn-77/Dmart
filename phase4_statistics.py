"""
Phase 4 — Statistical Hypothesis Testing
Modules: M4.1 ANOVA | M4.2 Correlation Test | M4.3 T-Test | M4.4 Chi-Square
Saves: outputs/hypothesis_results.csv + charts
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import os

os.makedirs("outputs/charts", exist_ok=True)
sns.set_theme(style="whitegrid")
PALETTE = ["#3b82d4", "#7c5cd8", "#16a34a", "#d97706", "#dc2626", "#0891b2"]

df = pd.read_csv("outputs/dmart_clean.csv", parse_dates=["Order Date"])

results = []

# ─────────────────────────────────────────
# M4.1  ANOVA — Profit across States
# ─────────────────────────────────────────
print("=" * 55)
print("M4.1  ANOVA — Profit Across States")
print("=" * 55)

state_groups = [grp["Profit"].dropna().values for _, grp in df.groupby("State")]
f_stat, p_val = stats.f_oneway(*state_groups)
conclusion = "REJECT H0 — Profit differs significantly across states" if p_val < 0.05 else "FAIL TO REJECT H0"

print(f"  F-statistic : {f_stat:.4f}")
print(f"  p-value     : {p_val:.6f}")
print(f"  Conclusion  : {conclusion}")
results.append({"Test": "One-Way ANOVA", "Variable": "Profit by State",
                "Statistic": round(f_stat,4), "p-value": round(p_val,6), "Conclusion": conclusion})

# Box plot with state means annotated
fig, ax = plt.subplots(figsize=(12, 6))
state_order = df.groupby("State")["Profit"].median().sort_values(ascending=False).index.tolist()
sns.boxplot(data=df, x="State", y="Profit", order=state_order, palette=PALETTE, ax=ax)
ax.set_title(f"M4.1 — Profit by State  (ANOVA p={p_val:.4f})", fontsize=13, fontweight="bold")
ax.set_ylabel("Profit (₹)")
# Annotate means
for i, state in enumerate(state_order):
    mn = df[df["State"] == state]["Profit"].mean()
    ax.text(i, ax.get_ylim()[1]*0.92, f"μ={mn:.0f}", ha="center", fontsize=8, color="#dc2626")
plt.tight_layout()
plt.savefig("outputs/charts/m4_1_anova_boxplot.png", dpi=150, bbox_inches="tight")
plt.close()
print("  -> outputs/charts/m4_1_anova_boxplot.png OK")

# ─────────────────────────────────────────
# M4.2  Pearson & Spearman — Discount vs Profit Margin
# ─────────────────────────────────────────
print("\n" + "=" * 55)
print("M4.2  Correlation — Discount vs Profit Margin")
print("=" * 55)

x_data = df["Discount"].dropna()
y_data = df["Profit Margin (%)"].dropna()
idx    = x_data.index.intersection(y_data.index)
x_data, y_data = x_data[idx], y_data[idx]

r_pearson,  p_pearson  = stats.pearsonr(x_data,  y_data)
r_spearman, p_spearman = stats.spearmanr(x_data, y_data)

print(f"  Pearson  r={r_pearson:.4f}   p={p_pearson:.6f}")
print(f"  Spearman rho={r_spearman:.4f}  p={p_spearman:.6f}")

for name, r, p in [("Pearson",r_pearson,p_pearson),("Spearman",r_spearman,p_spearman)]:
    conc = "Significant negative correlation" if (r < 0 and p < 0.05) else \
           "Significant positive correlation" if (r > 0 and p < 0.05) else "No significant correlation"
    results.append({"Test": f"{name} Correlation","Variable":"Discount vs Profit Margin",
                    "Statistic": round(r,4),"p-value": round(p,6),"Conclusion": conc})

fig, ax = plt.subplots(figsize=(9, 6))
ax.scatter(x_data, y_data, alpha=0.3, s=15, color=PALETTE[0])
m, b = np.polyfit(x_data, y_data, 1)
x_line = np.linspace(x_data.min(), x_data.max(), 200)
ax.plot(x_line, m*x_line + b, color="#dc2626", lw=2)
ax.set_xlabel("Discount Rate")
ax.set_ylabel("Profit Margin (%)")
ax.set_title(f"M4.2 — Discount vs Profit Margin\n(Pearson r={r_pearson:.3f}, p={p_pearson:.4f})",
             fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/charts/m4_2_correlation_scatter.png", dpi=150, bbox_inches="tight")
plt.close()
print("  -> outputs/charts/m4_2_correlation_scatter.png OK")

# ─────────────────────────────────────────
# M4.3  T-Test — High vs Low Discount Groups
# ─────────────────────────────────────────
print("\n" + "=" * 55)
print("M4.3  T-Test — High vs Low Discount Sales Groups")
print("=" * 55)

high_disc = df[df["Discount"] >  0.3]["Sales"].dropna()
low_disc  = df[df["Discount"] <= 0.3]["Sales"].dropna()

# Shapiro-Wilk normality (sample up to 5000)
sw_h = stats.shapiro(high_disc.sample(min(len(high_disc), 1000), random_state=42))
sw_l = stats.shapiro(low_disc.sample(min(len(low_disc),  1000), random_state=42))
print(f"  Shapiro-Wilk (High disc): stat={sw_h.statistic:.4f} p={sw_h.pvalue:.4f}")
print(f"  Shapiro-Wilk (Low disc) : stat={sw_l.statistic:.4f} p={sw_l.pvalue:.4f}")

t_stat, p_ttest = stats.ttest_ind(high_disc, low_disc, equal_var=False)
conc_t = "Significant difference in Sales between groups" if p_ttest < 0.05 else "No significant difference"
print(f"  Welch t-stat={t_stat:.4f}  p={p_ttest:.6f}")
print(f"  Conclusion: {conc_t}")
results.append({"Test":"Welch T-Test","Variable":"Sales (High vs Low Discount)",
                "Statistic":round(t_stat,4),"p-value":round(p_ttest,6),"Conclusion":conc_t})

plot_df = pd.concat([
    high_disc.rename("Sales").to_frame().assign(Group="High Discount (>0.3)"),
    low_disc.rename("Sales").to_frame().assign(Group="Low Discount (≤0.3)")
])
fig, ax = plt.subplots(figsize=(9, 6))
sns.violinplot(data=plot_df, x="Group", y="Sales", palette=[PALETTE[4], PALETTE[0]], ax=ax, inner="quartile")
ax.set_title(f"M4.3 — Sales: High vs Low Discount\n(t={t_stat:.3f}, p={p_ttest:.4f})", fontsize=12, fontweight="bold")
ax.set_ylabel("Sales (₹)")
plt.tight_layout()
plt.savefig("outputs/charts/m4_3_ttest_violin.png", dpi=150, bbox_inches="tight")
plt.close()
print("  -> outputs/charts/m4_3_ttest_violin.png OK")

# ─────────────────────────────────────────
# M4.4  Chi-Square — Category vs Region
# ─────────────────────────────────────────
print("\n" + "=" * 55)
print("M4.4  Chi-Square — Category vs Region")
print("=" * 55)

contingency = pd.crosstab(df["Category"], df["Region"])
chi2, p_chi, dof, expected = stats.chi2_contingency(contingency)

# Cramér's V
n = contingency.sum().sum()
cramers_v = np.sqrt(chi2 / (n * (min(contingency.shape) - 1)))

conc_chi = "Category and Region are NOT independent (significant association)" if p_chi < 0.05 else "No significant association"
print(f"  chi2={chi2:.4f}  df={dof}  p={p_chi:.6f}")
print(f"  Cramér's V = {cramers_v:.4f}  (effect size: {'small' if cramers_v<0.1 else 'medium' if cramers_v<0.3 else 'large'})")
print(f"  Conclusion: {conc_chi}")
results.append({"Test":"Chi-Square","Variable":"Category vs Region",
                "Statistic":round(chi2,4),"p-value":round(p_chi,6),"Conclusion":conc_chi})

fig, ax = plt.subplots(figsize=(12, 7))
sns.heatmap(contingency, annot=True, fmt="d", cmap="Blues", linewidths=0.5, ax=ax)
ax.set_title(f"M4.4 — Category × Region Contingency Table\n(chi2={chi2:.2f}, p={p_chi:.4f}, Cramér's V={cramers_v:.3f})",
             fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/charts/m4_4_chi_heatmap.png", dpi=150, bbox_inches="tight")
plt.close()
print("  -> outputs/charts/m4_4_chi_heatmap.png OK")

# ─────────────────────────────────────────
# Save hypothesis results summary
# ─────────────────────────────────────────
results_df = pd.DataFrame(results)
results_df.to_csv("outputs/hypothesis_results.csv", index=False)
print("\nHypothesis test results saved -> outputs/hypothesis_results.csv OK")
print(results_df.to_string(index=False))
print("\nPhase 4 complete OK")
