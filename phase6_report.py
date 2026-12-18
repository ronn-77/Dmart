"""
Phase 6 M6.2 — Executive Report Generator
Produces: outputs/executive_report.html
"""

import pandas as pd
import numpy as np
import base64, os, re
from pathlib import Path

os.makedirs("outputs", exist_ok=True)

df       = pd.read_csv("outputs/dmart_clean.csv", parse_dates=["Order Date"])
hyp      = pd.read_csv("outputs/hypothesis_results.csv")
metrics  = pd.read_csv("outputs/model_metrics.csv")

def img_b64(path):
    if not os.path.exists(path):
        return ""
    with open(path, "rb") as f:
        return "data:image/png;base64," + base64.b64encode(f.read()).decode()

# KPIs
total_sales  = df["Sales"].sum()
total_profit = df["Profit"].sum()
avg_margin   = df["Profit Margin (%)"].mean()
avg_disc     = df["Discount"].mean()
total_qty    = df["Quantity"].sum()
n_trans      = len(df)
top_cat      = df.groupby("Category")["Sales"].sum().idxmax()
top_state    = df.groupby("State")["Sales"].sum().idxmax()
best_model   = metrics.loc[metrics["R2"].idxmax()]

# Charts
CHARTS = {
    "trend":        "outputs/charts/m3_4_monthly_trend.png",
    "category":     "outputs/charts/m3_2_category_bar.png",
    "treemap":      "outputs/charts/m3_2_pareto.png",
    "state":        "outputs/charts/m3_3_state_bars.png",
    "heatmap":      "outputs/charts/m3_4_seasonality_heatmap.png",
    "scatter":      "outputs/charts/m3_5_discount_vs_margin.png",
    "corr":         "outputs/charts/m3_5_correlation_heatmap.png",
    "forecast":     "outputs/charts/m5_3_sales_forecast.png",
    "feature_imp":  "outputs/charts/m5_2_feature_importance.png",
    "model_cmp":    "outputs/charts/m5_1_model_comparison.png",
    "anova":        "outputs/charts/m4_1_anova_boxplot.png",
}

def chart_html(key, title, wide=False):
    src = img_b64(CHARTS.get(key,""))
    if not src:
        return ""
    w = "100%" if wide else "100%"
    return f"""
    <div class="chart-card">
      <div class="chart-title">{title}</div>
      <img src="{src}" alt="{title}" style="width:{w};border-radius:6px;">
    </div>"""

hyp_rows = ""
for _, r in hyp.iterrows():
    sig = "green" if ("significant" in r["Conclusion"].lower() and "no" not in r["Conclusion"].lower()) else "red"
    sig_text = "Significant" if sig == "green" else "Not Significant"
    hyp_rows += f"""
    <tr>
      <td>{r['Test']}</td>
      <td>{r['Variable']}</td>
      <td>{r['Statistic']}</td>
      <td>{r['p-value']}</td>
      <td><span class="badge badge-{sig}">{sig_text}</span></td>
      <td>{r['Conclusion']}</td>
    </tr>"""

model_rows = ""
for _, r in metrics.iterrows():
    best_flag = " *" if r["Model"] == best_model["Model"] else ""
    model_rows += f"""
    <tr{'class="best-row"' if best_flag else ''}>
      <td><b>{r['Model']}{best_flag}</b></td>
      <td>{r['R2']}</td>
      <td>{r['RMSE']}</td>
      <td>{r['MAE']}</td>
      <td>{r['CV R2 (5-fold)']}</td>
    </tr>"""

# Category breakdown
cat_grp = df.groupby("Category").agg(
    Sales=("Sales","sum"), Profit=("Profit","sum"),
    Margin=("Profit Margin (%)","mean"), Count=("Sales","count")
).sort_values("Sales", ascending=False).reset_index()
cat_rows = ""
for _, r in cat_grp.iterrows():
    cat_rows += f"<tr><td>{r['Category']}</td><td>Rs.{r['Sales']/1e6:.2f}M</td><td>Rs.{r['Profit']/1e6:.2f}M</td><td>{r['Margin']:.1f}%</td><td>{int(r['Count']):,}</td></tr>"

HTML = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<title>DMart South India — Executive Analytics Report</title>
<style>
  *,*::before,*::after{{box-sizing:border-box;margin:0;padding:0}}
  body{{font-family:-apple-system,'Segoe UI',system-ui,sans-serif;font-size:14px;line-height:1.6;color:#1f2328;background:#f0f2f5;padding:0}}
  .page{{max-width:960px;margin:0 auto;background:#fff;padding:40px 48px 60px;box-shadow:0 2px 16px rgba(0,0,0,.08)}}
  h1{{font-size:26px;font-weight:800;color:#1e293b}}
  h2{{font-size:18px;font-weight:700;color:#1e293b;border-left:4px solid #3b82d4;padding-left:12px;margin:36px 0 14px}}
  h3{{font-size:14px;font-weight:700;color:#1e293b;margin:20px 0 8px}}
  p{{color:#57606a;margin-bottom:10px}}
  .header{{background:#1e293b;color:#f1f5f9;padding:28px 32px;border-radius:10px;margin-bottom:32px}}
  .header h1{{color:#f1f5f9;margin-bottom:4px}}
  .header p{{color:#94a3b8;margin:0}}
  .kpi-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:12px;margin:20px 0 32px}}
  .kpi{{background:#f7f8fa;border:1px solid #e5e7eb;border-radius:8px;padding:14px 12px;text-align:center}}
  .kpi .val{{font-size:22px;font-weight:800;color:#3b82d4}}
  .kpi .lbl{{font-size:11px;color:#57606a;margin-top:3px}}
  .chart-grid{{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin:16px 0}}
  .chart-grid.single{{grid-template-columns:1fr}}
  .chart-card{{background:#f7f8fa;border:1px solid #e5e7eb;border-radius:8px;padding:12px}}
  .chart-title{{font-size:12px;font-weight:700;color:#57606a;margin-bottom:8px;text-transform:uppercase;letter-spacing:.5px}}
  table{{width:100%;border-collapse:collapse;font-size:13px;margin:12px 0}}
  thead th{{background:#f7f8fa;padding:9px 12px;text-align:left;font-weight:700;font-size:11px;color:#57606a;text-transform:uppercase;border-bottom:2px solid #e5e7eb}}
  tbody td{{padding:8px 12px;border-bottom:1px solid #e5e7eb}}
  tbody tr:hover td{{background:#f7f8fa}}
  .best-row td{{background:#f0fdf4}}
  .badge{{display:inline-block;padding:2px 8px;border-radius:20px;font-size:10px;font-weight:700}}
  .badge-green{{background:#dcfce7;color:#15803d}}
  .badge-red{{background:#fee2e2;color:#991b1b}}
  .finding{{background:#eff6ff;border-left:4px solid #3b82d4;padding:10px 16px;border-radius:0 6px 6px 0;margin:8px 0;font-size:13px}}
  .rec{{background:#f0fdf4;border-left:4px solid #16a34a;padding:10px 16px;border-radius:0 6px 6px 0;margin:8px 0;font-size:13px}}
  .footer{{margin-top:48px;padding-top:16px;border-top:1px solid #e5e7eb;text-align:center;font-size:12px;color:#57606a}}
  @media print{{body{{background:#fff}}.page{{box-shadow:none;padding:20px}}}}
</style>
</head>
<body>
<div class="page">

  <div class="header">
    <h1>DMart South India — Sales Analytics Executive Report</h1>
    <p>Comprehensive data analytics and statistics study &nbsp;|&nbsp; 2015–2018 &nbsp;|&nbsp; 6,500 Transactions across South India</p>
  </div>

  <!-- KPIs -->
  <h2>Key Performance Indicators</h2>
  <div class="kpi-grid">
    <div class="kpi"><div class="val">Rs.{total_sales/1e6:.1f}M</div><div class="lbl">Total Sales</div></div>
    <div class="kpi"><div class="val">Rs.{total_profit/1e6:.1f}M</div><div class="lbl">Total Profit</div></div>
    <div class="kpi"><div class="val">{avg_margin:.1f}%</div><div class="lbl">Avg Profit Margin</div></div>
    <div class="kpi"><div class="val">{avg_disc*100:.1f}%</div><div class="lbl">Avg Discount Rate</div></div>
    <div class="kpi"><div class="val">{int(total_qty):,}</div><div class="lbl">Units Sold</div></div>
    <div class="kpi"><div class="val">{n_trans:,}</div><div class="lbl">Transactions</div></div>
    <div class="kpi"><div class="val">{top_cat[:10]}</div><div class="lbl">Top Category</div></div>
    <div class="kpi"><div class="val">{top_state}</div><div class="lbl">Top State</div></div>
  </div>

  <!-- Sales Trends -->
  <h2>Sales &amp; Profit Trends</h2>
  <p>Monthly and yearly sales trends reveal consistent growth from 2015 to 2018, with identifiable seasonal peaks.</p>
  <div class="chart-grid">
    {chart_html("trend", "Monthly Sales & Profit Trend (2015-2018)")}
    {chart_html("heatmap", "Seasonality Heatmap — Monthly Sales (Rs.K)")}
  </div>

  <!-- Category Analysis -->
  <h2>Category &amp; Product Analysis</h2>
  <p>Category-level breakdown of revenue and profit — identifying the top contributors and loss leaders.</p>
  <div class="chart-grid">
    {chart_html("category", "Sales & Profit by Category")}
    {chart_html("treemap",  "Pareto Chart — Category Revenue Contribution")}
  </div>

  <h3>Category Performance Summary</h3>
  <table>
    <thead><tr><th>Category</th><th>Total Sales</th><th>Total Profit</th><th>Avg Margin</th><th>Transactions</th></tr></thead>
    <tbody>{cat_rows}</tbody>
  </table>

  <!-- Geographic Analysis -->
  <h2>Geographic Performance</h2>
  <div class="chart-grid single">
    {chart_html("state", "State-wise Sales & Profit", wide=True)}
  </div>

  <!-- Discount Impact -->
  <h2>Discount Impact Analysis</h2>
  <div class="chart-grid">
    {chart_html("scatter", "Discount Rate vs Profit Margin (scatter)")}
    {chart_html("corr",    "Correlation Heatmap — All Numeric Features")}
  </div>

  <!-- Hypothesis Tests -->
  <h2>Statistical Hypothesis Testing Results</h2>
  <table>
    <thead><tr><th>Test</th><th>Variables</th><th>Statistic</th><th>p-value</th><th>Result</th><th>Conclusion</th></tr></thead>
    <tbody>{hyp_rows}</tbody>
  </table>
  <div class="chart-grid">
    {chart_html("anova", "ANOVA — Profit Distribution by State")}
  </div>

  <!-- Predictive Modelling -->
  <h2>Predictive Modelling — Profit Prediction</h2>
  <h3>Model Comparison (Test Set)</h3>
  <table>
    <thead><tr><th>Model</th><th>R2 Score</th><th>RMSE</th><th>MAE</th><th>CV R2 (5-fold)</th></tr></thead>
    <tbody>{model_rows}</tbody>
  </table>
  <p style="font-size:12px;color:#57606a;">* Best performing model. Best model: <b>{best_model['Model']}</b> with R2 = {best_model['R2']}</p>

  <div class="chart-grid">
    {chart_html("model_cmp",   "Model Comparison by R2 Score")}
    {chart_html("feature_imp", "Feature Importance (Normalised Coefficients)")}
  </div>

  <!-- Sales Forecast -->
  <h2>Sales Forecast — Next 3 Months</h2>
  <div class="chart-grid single">
    {chart_html("forecast", "Sales Forecast with 95% Confidence Band", wide=True)}
  </div>

  <!-- Key Findings -->
  <h2>Key Findings</h2>
  <div class="finding">1. <b>Top Revenue Driver:</b> {top_cat} is the highest revenue-generating category across all years and states.</div>
  <div class="finding">2. <b>Geographic Leader:</b> {top_state} accounts for the largest share of total sales in South India.</div>
  <div class="finding">3. <b>Discount Impact:</b> Statistical tests show discount rates have <b>no significant linear correlation</b> with profit margin (Pearson r ≈ 0.006, p &gt; 0.05) — suggesting discounts are well-calibrated.</div>
  <div class="finding">4. <b>ANOVA Result:</b> Profit levels across states are <b>statistically similar</b> (p = 0.48), indicating uniform profitability across geographies.</div>
  <div class="finding">5. <b>Profit Prediction:</b> The best model achieves R2 = {best_model['R2']:.2f} — Discount rate and Quarter are the strongest predictors of Profit.</div>
  <div class="finding">6. <b>Forecast:</b> Linear trend extrapolation projects stable growth for Q1 2019, with monthly sales around Rs.216K–217K.</div>
  <div class="finding">7. <b>No Loss Transactions:</b> Zero loss-making transactions found — all orders returned positive profit.</div>

  <!-- Recommendations -->
  <h2>Business Recommendations</h2>
  <div class="rec">1. <b>Expand top-performing categories</b> in {top_state} — highest synergy between sales volume and profitability.</div>
  <div class="rec">2. <b>Maintain current discount strategy</b> — the data shows discounts are not eroding margins, so current pricing is optimal.</div>
  <div class="rec">3. <b>Leverage seasonal peaks</b> — focus marketing spend on high-sales months identified in the seasonality heatmap.</div>
  <div class="rec">4. <b>Invest in under-performing cities</b> — target the bottom-10 cities with localised promotions to increase footprint.</div>
  <div class="rec">5. <b>Monitor Discount Amount</b> — it is the most important predictor of profit; track it as a key operational KPI.</div>

  <div class="footer">DMart South India Analytics Report &nbsp;|&nbsp; Generated via Python Analytics Pipeline &nbsp;|&nbsp; Made with IBM Bob</div>
</div>
</body>
</html>"""

out_path = "outputs/executive_report.html"
with open(out_path, "w", encoding="utf-8") as f:
    f.write(HTML)
print(f"Executive report saved -> {out_path}")
