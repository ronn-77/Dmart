"""
Phase 6 — Interactive Plotly Dash Dashboard
DMart South India Sales Analytics Dashboard
Run: python dashboard_app.py
Then open: http://127.0.0.1:8050
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from dash import Dash, dcc, html, Input, Output, callback
import os

# ─────────────────────────────────────────
# Load & Prepare Data
# ─────────────────────────────────────────
CSV_PATH = "outputs/dmart_clean.csv"
if not os.path.exists(CSV_PATH):
    raise FileNotFoundError(
        "Run phase2_cleaning.py first to generate outputs/dmart_clean.csv"
    )

df = pd.read_csv(CSV_PATH, parse_dates=["Order Date"])

# Fallback column derivation in case running standalone
if "Discount_Amount" not in df.columns:
    df["Discount_Amount"]  = (df["Sales"] * df["Discount"]).round(2)
if "Revenue_per_Unit" not in df.columns:
    df["Revenue_per_Unit"] = (df["Sales"] / df["Quantity"]).round(2)
if "Profit_per_Unit" not in df.columns:
    df["Profit_per_Unit"]  = (df["Profit"] / df["Quantity"]).round(2)
if "Is_Loss" not in df.columns:
    df["Is_Loss"]          = (df["Profit"] < 0).astype(int)
if "Year" not in df.columns:
    df["Year"]       = df["Order Date"].dt.year
if "Month" not in df.columns:
    df["Month"]      = df["Order Date"].dt.month
if "Month_Name" not in df.columns:
    df["Month_Name"] = df["Order Date"].dt.strftime("%b")
if "Quarter" not in df.columns:
    df["Quarter"]    = df["Order Date"].dt.quarter.map({1:"Q1",2:"Q2",3:"Q3",4:"Q4"})

STATES      = sorted(df["State"].dropna().unique())
CATEGORIES  = sorted(df["Category"].dropna().unique())
YEARS       = sorted(df["Year"].dropna().unique())

# ─────────────────────────────────────────
# Color palette
# ─────────────────────────────────────────
C_BLUE   = "#3b82d4"
C_PURPLE = "#7c5cd8"
C_GREEN  = "#16a34a"
C_ORANGE = "#d97706"
C_RED    = "#dc2626"
C_TEAL   = "#0891b2"
PALETTE  = [C_BLUE, C_PURPLE, C_GREEN, C_ORANGE, C_RED, C_TEAL,
            "#8b5cf6","#ec4899","#14b8a6","#f59e0b"]

# ─────────────────────────────────────────
# App Initialisation
# ─────────────────────────────────────────
app = Dash(
    __name__,
    title="DMart South India — Analytics Dashboard",
    suppress_callback_exceptions=True,
)

# ─────────────────────────────────────────
# Styles
# ─────────────────────────────────────────
CARD_STYLE = {
    "background": "#ffffff",
    "border":     "1px solid #e5e7eb",
    "borderRadius": "10px",
    "padding":    "16px 20px 12px",
    "boxShadow":  "0 1px 4px rgba(0,0,0,0.06)",
}

CAPTION_STYLE = {
    "fontSize":    "11px",
    "color":       "#57606a",
    "fontStyle":   "italic",
    "marginTop":   "6px",
    "paddingTop":  "6px",
    "borderTop":   "1px dashed #e5e7eb",
    "lineHeight":  "1.5",
    "textAlign":   "center",
}

KPI_CARD = {
    **CARD_STYLE,
    "textAlign": "center",
    "minWidth":  "140px",
    "flex":      "1",
}

FILTER_STYLE = {
    "background": "#f7f8fa",
    "padding": "16px 24px",
    "borderBottom": "1px solid #e5e7eb",
    "display": "flex",
    "gap": "24px",
    "flexWrap": "wrap",
    "alignItems": "flex-end",
}

CHART_ROW = {
    "display": "flex",
    "gap": "16px",
    "marginBottom": "16px",
    "flexWrap": "wrap",
}

# ─────────────────────────────────────────
# Layout
# ─────────────────────────────────────────
app.layout = html.Div(
    style={"fontFamily": "-apple-system,'Segoe UI',system-ui,sans-serif",
           "background": "#f0f2f5", "minHeight": "100vh"},
    children=[

        # ── Header ──
        html.Div(
            style={"background": "#1e293b", "padding": "18px 32px",
                   "display": "flex", "alignItems": "center", "gap": "16px"},
            children=[
                html.Div("🛒", style={"fontSize": "28px"}),
                html.Div([
                    html.H1("DMart South India — Sales Analytics",
                            style={"color": "#f1f5f9", "fontSize": "20px",
                                   "fontWeight": "700", "margin": "0"}),
                    html.P("Interactive Dashboard | 2015–2018 | 6,502 Transactions",
                           style={"color": "#94a3b8", "fontSize": "12px", "margin": "0"}),
                ]),
            ],
        ),

        # ── Filters ──
        html.Div(
            style=FILTER_STYLE,
            children=[
                html.Div([
                    html.Label("State", style={"fontSize":"12px","fontWeight":"600","color":"#57606a"}),
                    dcc.Dropdown(
                        id="filter-state",
                        options=[{"label": "All States", "value": "ALL"}] +
                                [{"label": s, "value": s} for s in STATES],
                        value="ALL", clearable=False,
                        style={"width": "180px", "fontSize": "13px"},
                    ),
                ]),
                html.Div([
                    html.Label("Category", style={"fontSize":"12px","fontWeight":"600","color":"#57606a"}),
                    dcc.Dropdown(
                        id="filter-category",
                        options=[{"label": "All Categories", "value": "ALL"}] +
                                [{"label": c, "value": c} for c in CATEGORIES],
                        value="ALL", clearable=False,
                        style={"width": "200px", "fontSize": "13px"},
                    ),
                ]),
                html.Div([
                    html.Label("Year", style={"fontSize":"12px","fontWeight":"600","color":"#57606a"}),
                    dcc.Dropdown(
                        id="filter-year",
                        options=[{"label": "All Years", "value": "ALL"}] +
                                [{"label": str(y), "value": y} for y in YEARS],
                        value="ALL", clearable=False,
                        style={"width": "140px", "fontSize": "13px"},
                    ),
                ]),
                html.Div([
                    html.Label("Region", style={"fontSize":"12px","fontWeight":"600","color":"#57606a"}),
                    dcc.Dropdown(
                        id="filter-region",
                        options=[{"label": "All Regions", "value": "ALL"}] +
                                [{"label": r, "value": r} for r in sorted(df["Region"].dropna().unique())],
                        value="ALL", clearable=False,
                        style={"width": "160px", "fontSize": "13px"},
                    ),
                ]),
            ],
        ),

        # ── KPI Row ──
        html.Div(id="kpi-row",
                 style={"display":"flex","gap":"16px","padding":"16px 24px","flexWrap":"wrap"}),

        # ── Main Content ──
        html.Div(
            style={"padding": "0 24px 24px"},
            children=[

                # Row 1: Sales Trend + Category Bar
                html.Div(style=CHART_ROW, children=[
                    html.Div([
                        dcc.Graph(id="chart-trend"),
                        html.P("Monthly revenue and profit plotted over time — reveals growth trends and seasonal peaks across years.",
                               style=CAPTION_STYLE),
                    ], style={**CARD_STYLE,"flex":"2","minWidth":"320px"}),
                    html.Div([
                        dcc.Graph(id="chart-category"),
                        html.P("Side-by-side comparison of total sales and profit for each product category.",
                               style=CAPTION_STYLE),
                    ], style={**CARD_STYLE,"flex":"1","minWidth":"280px"}),
                ]),

                # Row 2: State Map + Profit Margin Heatmap
                html.Div(style=CHART_ROW, children=[
                    html.Div([
                        dcc.Graph(id="chart-state"),
                        html.P("Bar height shows total sales per state; colour intensity reflects average profit margin — darker = higher margin.",
                               style=CAPTION_STYLE),
                    ], style={**CARD_STYLE,"flex":"1","minWidth":"300px"}),
                    html.Div([
                        dcc.Graph(id="chart-heatmap"),
                        html.P("Grid of sales (Rs.K) by year and month — darker cells indicate higher-revenue periods.",
                               style=CAPTION_STYLE),
                    ], style={**CARD_STYLE,"flex":"1","minWidth":"300px"}),
                ]),

                # Row 3: Discount vs Margin Scatter + Profit by Quarter
                html.Div(style=CHART_ROW, children=[
                    html.Div([
                        dcc.Graph(id="chart-scatter"),
                        html.P("Each dot is a transaction; bubble size = sales value. Trend line shows whether higher discounts reduce profit margin.",
                               style=CAPTION_STYLE),
                    ], style={**CARD_STYLE,"flex":"1","minWidth":"300px"}),
                    html.Div([
                        dcc.Graph(id="chart-quarter"),
                        html.P("Grouped bars showing sales and profit for each quarter across years — identifies strong and weak quarters.",
                               style=CAPTION_STYLE),
                    ], style={**CARD_STYLE,"flex":"1","minWidth":"300px"}),
                ]),

                # Row 4: Sub-category Treemap + Box Plot
                html.Div(style=CHART_ROW, children=[
                    html.Div([
                        dcc.Graph(id="chart-treemap"),
                        html.P("Rectangle size = revenue contribution; colour (red-yellow-green) = profit margin. Drill down from category to sub-category.",
                               style=CAPTION_STYLE),
                    ], style={**CARD_STYLE,"flex":"2","minWidth":"320px"}),
                    html.Div([
                        dcc.Graph(id="chart-box"),
                        html.P("Box spread shows profit margin range per category; notch = median confidence interval; dots = outliers.",
                               style=CAPTION_STYLE),
                    ], style={**CARD_STYLE,"flex":"1","minWidth":"280px"}),
                ]),

                # Row 5: Top Cities + Profit Distribution
                html.Div(style=CHART_ROW, children=[
                    html.Div([
                        dcc.Graph(id="chart-cities"),
                        html.P("Top 15 cities ranked by total sales; green overlay shows profit generated in each city.",
                               style=CAPTION_STYLE),
                    ], style={**CARD_STYLE,"flex":"1","minWidth":"300px"}),
                    html.Div([
                        dcc.Graph(id="chart-violin"),
                        html.P("Width of each violin shows how frequently that sales value occurs; inner box marks the interquartile range.",
                               style=CAPTION_STYLE),
                    ], style={**CARD_STYLE,"flex":"1","minWidth":"300px"}),
                ]),

                # Row 6: Forecast + Revenue Donut
                html.Div(style=CHART_ROW, children=[
                    html.Div([
                        dcc.Graph(id="chart-forecast"),
                        html.P("Historical sales (blue), fitted trend (green dotted), and 3-month forecast (red dashed) with 95% confidence band.",
                               style=CAPTION_STYLE),
                    ], style={**CARD_STYLE,"flex":"2","minWidth":"320px"}),
                    html.Div([
                        dcc.Graph(id="chart-donut"),
                        html.P("Each slice shows a category's percentage share of total revenue — hover for exact values.",
                               style=CAPTION_STYLE),
                    ], style={**CARD_STYLE,"flex":"1","minWidth":"260px"}),
                ]),

            ],
        ),

        # Footer
        html.Div(
            "DMart South India Analytics Dashboard • Built with Plotly Dash • IBM Bob",
            style={"textAlign":"center","padding":"14px","fontSize":"11px",
                   "color":"#94a3b8","borderTop":"1px solid #e5e7eb","background":"#f7f8fa"},
        ),
    ],
)

# ─────────────────────────────────────────
# Helper: apply filters
# ─────────────────────────────────────────
def filter_df(state, category, year, region):
    d = df.copy()
    if state    != "ALL": d = d[d["State"]    == state]
    if category != "ALL": d = d[d["Category"] == category]
    if year     != "ALL": d = d[d["Year"]     == year]
    if region   != "ALL": d = d[d["Region"]   == region]
    return d

CHART_LAYOUT = dict(
    font_family="-apple-system,'Segoe UI',system-ui,sans-serif",
    font_size=11,
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    margin=dict(l=10, r=10, t=40, b=10),
    colorway=PALETTE,
)

# ─────────────────────────────────────────
# Callback — KPIs
# ─────────────────────────────────────────
@app.callback(
    Output("kpi-row", "children"),
    [Input("filter-state","value"), Input("filter-category","value"),
     Input("filter-year","value"),  Input("filter-region","value")]
)
def update_kpis(state, category, year, region):
    d = filter_df(state, category, year, region)
    if d.empty:
        return []

    total_sales   = d["Sales"].sum()
    total_profit  = d["Profit"].sum()
    avg_margin    = d["Profit Margin (%)"].mean()
    avg_discount  = d["Discount"].mean()
    total_qty     = d["Quantity"].sum()
    total_trans   = len(d)
    loss_pct      = d["Is_Loss"].mean() * 100 if "Is_Loss" in d.columns else 0
    top_cat       = d.groupby("Category")["Sales"].sum().idxmax()

    kpis = [
        ("💰 Total Sales",    f"₹{total_sales/1e6:.2f}M",   C_BLUE),
        ("📈 Total Profit",   f"₹{total_profit/1e6:.2f}M",  C_GREEN),
        ("📊 Avg Margin",     f"{avg_margin:.1f}%",          C_PURPLE),
        ("🏷️ Avg Discount",   f"{avg_discount*100:.1f}%",    C_ORANGE),
        ("📦 Total Qty Sold", f"{int(total_qty):,}",         C_TEAL),
        ("🧾 Transactions",   f"{total_trans:,}",            "#1e293b"),
        ("⚠️ Loss Txns",      f"{loss_pct:.1f}%",            C_RED),
        ("🏆 Top Category",   top_cat[:14],                   C_PURPLE),
    ]

    cards = []
    for label, value, color in kpis:
        cards.append(html.Div(
            style={**KPI_CARD, "borderTop": f"3px solid {color}"},
            children=[
                html.P(label,  style={"fontSize":"11px","color":"#57606a","marginBottom":"4px"}),
                html.P(value,  style={"fontSize":"20px","fontWeight":"700","color":color,"margin":"0"}),
            ],
        ))
    return cards

# ─────────────────────────────────────────
# Callback — Sales Trend Line
# ─────────────────────────────────────────
@app.callback(
    Output("chart-trend","figure"),
    [Input("filter-state","value"), Input("filter-category","value"),
     Input("filter-year","value"),  Input("filter-region","value")]
)
def chart_trend(state, category, year, region):
    d = filter_df(state, category, year, region)
    monthly = d.groupby(["Year","Month"]).agg(Sales=("Sales","sum"), Profit=("Profit","sum")).reset_index()
    monthly["Date"] = pd.to_datetime(monthly[["Year","Month"]].assign(day=1))
    monthly.sort_values("Date", inplace=True)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=monthly["Date"], y=monthly["Sales"]/1e3,
                             name="Sales (₹K)", line=dict(color=C_BLUE, width=2.5),
                             fill="tozeroy", fillcolor="rgba(59,130,212,0.08)", mode="lines+markers", marker_size=4))
    fig.add_trace(go.Scatter(x=monthly["Date"], y=monthly["Profit"]/1e3,
                             name="Profit (₹K)", line=dict(color=C_GREEN, width=2), mode="lines+markers", marker_size=4))
    fig.update_layout(**CHART_LAYOUT, title="Monthly Sales & Profit Trend",
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                      xaxis_title="", yaxis_title="₹ Thousands")
    return fig

# ─────────────────────────────────────────
# Callback — Category Bar
# ─────────────────────────────────────────
@app.callback(
    Output("chart-category","figure"),
    [Input("filter-state","value"), Input("filter-category","value"),
     Input("filter-year","value"),  Input("filter-region","value")]
)
def chart_category(state, category, year, region):
    d = filter_df(state, category, year, region)
    cat = d.groupby("Category").agg(Sales=("Sales","sum"), Profit=("Profit","sum")).reset_index()
    cat.sort_values("Sales", ascending=True, inplace=True)

    fig = go.Figure()
    fig.add_trace(go.Bar(y=cat["Category"], x=cat["Sales"]/1e3,  name="Sales",
                         orientation="h", marker_color=C_BLUE, opacity=0.9))
    fig.add_trace(go.Bar(y=cat["Category"], x=cat["Profit"]/1e3, name="Profit",
                         orientation="h", marker_color=C_GREEN, opacity=0.9))
    fig.update_layout(**CHART_LAYOUT, title="Sales & Profit by Category",
                      barmode="overlay", xaxis_title="₹ Thousands",
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
    return fig

# ─────────────────────────────────────────
# Callback — State Performance
# ─────────────────────────────────────────
@app.callback(
    Output("chart-state","figure"),
    [Input("filter-state","value"), Input("filter-category","value"),
     Input("filter-year","value"),  Input("filter-region","value")]
)
def chart_state(state, category, year, region):
    d = filter_df(state, category, year, region)
    sg = d.groupby("State").agg(
        Sales=("Sales","sum"), Profit=("Profit","sum"),
        Margin=("Profit Margin (%)","mean"), Count=("Sales","count")
    ).reset_index().sort_values("Sales", ascending=False)

    fig = px.bar(sg, x="State", y="Sales", color="Margin",
                 color_continuous_scale="Blues",
                 text=sg["Sales"].apply(lambda x: f"₹{x/1e6:.1f}M"),
                 hover_data={"Profit": ":.0f", "Margin": ":.1f", "Count": True})
    fig.update_traces(textposition="outside", textfont_size=10)
    fig.update_layout(**CHART_LAYOUT, title="Sales by State (colour = Avg Margin %)",
                      xaxis_title="", yaxis_title="Sales (₹)",
                      coloraxis_colorbar=dict(title="Margin %", len=0.5))
    return fig

# ─────────────────────────────────────────
# Callback — Seasonality Heatmap
# ─────────────────────────────────────────
@app.callback(
    Output("chart-heatmap","figure"),
    [Input("filter-state","value"), Input("filter-category","value"),
     Input("filter-year","value"),  Input("filter-region","value")]
)
def chart_heatmap(state, category, year, region):
    d = filter_df(state, category, year, region)
    pivot = d.groupby(["Year","Month"])["Sales"].sum().unstack(fill_value=0)
    month_labels = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
    cols_present = [month_labels[c-1] for c in pivot.columns]

    fig = go.Figure(go.Heatmap(
        z=pivot.values/1e3,
        x=cols_present,
        y=[str(y) for y in pivot.index],
        colorscale="Blues",
        hoverongaps=False,
        text=(pivot.values/1e3).round(0),
        texttemplate="%{text:.0f}K",
        textfont_size=9,
    ))
    fig.update_layout(**CHART_LAYOUT, title="Monthly Sales Heatmap (₹K)",
                      xaxis_title="Month", yaxis_title="Year")
    return fig

# ─────────────────────────────────────────
# Callback — Discount vs Profit Margin Scatter
# ─────────────────────────────────────────
@app.callback(
    Output("chart-scatter","figure"),
    [Input("filter-state","value"), Input("filter-category","value"),
     Input("filter-year","value"),  Input("filter-region","value")]
)
def chart_scatter(state, category, year, region):
    d = filter_df(state, category, year, region).sample(min(1500, len(filter_df(state, category, year, region))), random_state=42)
    fig = px.scatter(d, x="Discount", y="Profit Margin (%)",
                     color="Category", size="Sales",
                     size_max=18, opacity=0.65,
                     hover_data=["State","City","Sales","Profit"],
                     color_discrete_sequence=PALETTE,
                     trendline="ols")
    fig.update_layout(**CHART_LAYOUT, title="Discount vs Profit Margin",
                      xaxis_title="Discount Rate", yaxis_title="Profit Margin (%)")
    return fig

# ─────────────────────────────────────────
# Callback — Quarterly Performance
# ─────────────────────────────────────────
@app.callback(
    Output("chart-quarter","figure"),
    [Input("filter-state","value"), Input("filter-category","value"),
     Input("filter-year","value"),  Input("filter-region","value")]
)
def chart_quarter(state, category, year, region):
    d = filter_df(state, category, year, region)
    qg = d.groupby(["Year","Quarter"]).agg(Sales=("Sales","sum"), Profit=("Profit","sum")).reset_index()
    qg["YQ"] = qg["Year"].astype(str) + " " + qg["Quarter"]

    fig = go.Figure()
    fig.add_trace(go.Bar(x=qg["YQ"], y=qg["Sales"]/1e3,  name="Sales",
                         marker_color=C_BLUE, opacity=0.85))
    fig.add_trace(go.Bar(x=qg["YQ"], y=qg["Profit"]/1e3, name="Profit",
                         marker_color=C_GREEN, opacity=0.85))
    fig.update_layout(**CHART_LAYOUT, title="Quarterly Sales & Profit",
                      barmode="group", xaxis_title="Quarter", yaxis_title="₹ Thousands",
                      xaxis_tickangle=-45,
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
    return fig

# ─────────────────────────────────────────
# Callback — Sub-Category Treemap
# ─────────────────────────────────────────
@app.callback(
    Output("chart-treemap","figure"),
    [Input("filter-state","value"), Input("filter-category","value"),
     Input("filter-year","value"),  Input("filter-region","value")]
)
def chart_treemap(state, category, year, region):
    d = filter_df(state, category, year, region)
    tg = d.groupby(["Category","Sub Category"]).agg(
        Sales=("Sales","sum"), Profit=("Profit","sum"),
        Margin=("Profit Margin (%)","mean")
    ).reset_index()
    tg = tg[tg["Sales"] > 0]

    fig = px.treemap(tg, path=[px.Constant("All"), "Category","Sub Category"],
                     values="Sales", color="Margin",
                     color_continuous_scale="RdYlGn",
                     hover_data={"Profit":":.0f","Margin":":.1f"},
                     color_continuous_midpoint=tg["Margin"].median())
    fig.update_traces(textinfo="label+value+percent parent", textfont_size=11)
    fig.update_layout(**CHART_LAYOUT, title="Revenue Treemap by Category & Sub-Category (colour = Profit Margin %)",
                      coloraxis_colorbar=dict(title="Margin %"))
    return fig

# ─────────────────────────────────────────
# Callback — Box Plot Profit by Category
# ─────────────────────────────────────────
@app.callback(
    Output("chart-box","figure"),
    [Input("filter-state","value"), Input("filter-category","value"),
     Input("filter-year","value"),  Input("filter-region","value")]
)
def chart_box(state, category, year, region):
    d = filter_df(state, category, year, region)
    fig = px.box(d, x="Category", y="Profit Margin (%)",
                 color="Category", color_discrete_sequence=PALETTE,
                 points="outliers", notched=True)
    fig.update_layout(**CHART_LAYOUT, title="Profit Margin Distribution by Category",
                      showlegend=False, xaxis_title="",
                      xaxis_tickangle=-30)
    return fig

# ─────────────────────────────────────────
# Callback — Top Cities
# ─────────────────────────────────────────
@app.callback(
    Output("chart-cities","figure"),
    [Input("filter-state","value"), Input("filter-category","value"),
     Input("filter-year","value"),  Input("filter-region","value")]
)
def chart_cities(state, category, year, region):
    d = filter_df(state, category, year, region)
    cg = d.groupby("City").agg(Sales=("Sales","sum"), Profit=("Profit","sum"),
                                Margin=("Profit Margin (%)","mean")).reset_index()
    top15 = cg.nlargest(15, "Sales")

    fig = go.Figure()
    fig.add_trace(go.Bar(y=top15["City"][::-1], x=top15["Sales"][::-1]/1e3,
                         name="Sales", orientation="h", marker_color=C_BLUE, opacity=0.9))
    fig.add_trace(go.Bar(y=top15["City"][::-1], x=top15["Profit"][::-1]/1e3,
                         name="Profit", orientation="h", marker_color=C_GREEN, opacity=0.9))
    fig.update_layout(**CHART_LAYOUT, title="Top 15 Cities by Sales",
                      barmode="overlay", xaxis_title="₹ Thousands",
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
    return fig

# ─────────────────────────────────────────
# Callback — Violin Sales by Category
# ─────────────────────────────────────────
@app.callback(
    Output("chart-violin","figure"),
    [Input("filter-state","value"), Input("filter-category","value"),
     Input("filter-year","value"),  Input("filter-region","value")]
)
def chart_violin(state, category, year, region):
    d = filter_df(state, category, year, region)
    top_cats = d["Category"].value_counts().head(8).index
    d_top = d[d["Category"].isin(top_cats)]

    fig = px.violin(d_top, x="Category", y="Sales",
                    color="Category", box=True, points="outliers",
                    color_discrete_sequence=PALETTE)
    fig.update_layout(**CHART_LAYOUT, title="Sales Distribution by Category (Violin)",
                      showlegend=False, xaxis_title="", yaxis_title="Sales (₹)",
                      xaxis_tickangle=-30)
    return fig

# ─────────────────────────────────────────
# Callback — Sales Forecast
# ─────────────────────────────────────────
@app.callback(
    Output("chart-forecast","figure"),
    [Input("filter-state","value"), Input("filter-category","value"),
     Input("filter-year","value"),  Input("filter-region","value")]
)
def chart_forecast(state, category, year, region):
    d = filter_df(state, category, year, region)
    ms = d.groupby(["Year","Month"])["Sales"].sum().reset_index()
    ms["Date"] = pd.to_datetime(ms[["Year","Month"]].assign(day=1))
    ms.sort_values("Date", inplace=True)

    x_num = np.arange(len(ms))
    m_coef, b_coef = np.polyfit(x_num, ms["Sales"].values, 1)
    trend = m_coef * x_num + b_coef
    resid_std = (ms["Sales"].values - trend).std()

    last_date = ms["Date"].iloc[-1]
    future_dates = pd.date_range(last_date + pd.offsets.MonthBegin(1), periods=3, freq="MS")
    fut_x = np.arange(len(ms), len(ms)+3)
    fut_v = m_coef * fut_x + b_coef

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ms["Date"], y=ms["Sales"]/1e3,
                             name="Historical", line=dict(color=C_BLUE, width=2.5),
                             fill="tozeroy", fillcolor="rgba(59,130,212,0.07)", mode="lines+markers", marker_size=4))
    fig.add_trace(go.Scatter(x=ms["Date"], y=trend/1e3,
                             name="Trend", line=dict(color=C_GREEN, width=1.5, dash="dot"), mode="lines"))
    fig.add_trace(go.Scatter(x=future_dates, y=fut_v/1e3,
                             name="Forecast", line=dict(color=C_RED, width=2.5, dash="dash"),
                             mode="lines+markers", marker_symbol="diamond", marker_size=8))
    fig.add_trace(go.Scatter(
        x=list(future_dates) + list(reversed(future_dates)),
        y=list((fut_v + 1.96*resid_std)/1e3) + list(reversed((fut_v - 1.96*resid_std)/1e3)),
        fill="toself", fillcolor="rgba(220,38,38,0.08)",
        line=dict(color="rgba(0,0,0,0)"), showlegend=False, name="95% CI",
    ))
    fig.update_layout(**CHART_LAYOUT, title="Sales Forecast — Next 3 Months (Linear Trend)",
                      xaxis_title="", yaxis_title="Sales (₹K)",
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
    return fig

# ─────────────────────────────────────────
# Callback — Category Revenue Donut
# ─────────────────────────────────────────
@app.callback(
    Output("chart-donut","figure"),
    [Input("filter-state","value"), Input("filter-category","value"),
     Input("filter-year","value"),  Input("filter-region","value")]
)
def chart_donut(state, category, year, region):
    d = filter_df(state, category, year, region)
    cg = d.groupby("Category")["Sales"].sum().reset_index().sort_values("Sales", ascending=False)

    fig = go.Figure(go.Pie(
        labels=cg["Category"], values=cg["Sales"],
        hole=0.5,
        marker_colors=PALETTE[:len(cg)],
        textinfo="label+percent",
        insidetextorientation="radial",
        textfont_size=10,
    ))
    fig.update_layout(**CHART_LAYOUT, title="Revenue Share by Category",
                      showlegend=False,
                      annotations=[dict(text="Revenue<br>Share", x=0.5, y=0.5,
                                        font_size=11, showarrow=False)])
    return fig

# ─────────────────────────────────────────
# Run
# ─────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "=" * 55)
    print("  DMart South India Analytics Dashboard")
    print("  Open in browser: http://127.0.0.1:8050")
    print("=" * 55 + "\n")
    app.run(debug=False, port=8050)
