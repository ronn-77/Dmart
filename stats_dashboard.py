"""
stats_dashboard.py -- Statistical Analysis Dashboard (port 8051)
4 tabs: Distributions | Correlations | Discount Behaviour | Hypothesis Lab
Numeric variables only. Run: python stats_dashboard.py
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from scipy import stats
from scipy.stats import (pearsonr, spearmanr, shapiro, normaltest,
                         ttest_ind, mannwhitneyu, f_oneway, kruskal,
                         gaussian_kde)
import statsmodels.api as sm
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.nonparametric.smoothers_lowess import lowess

import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

import dash
from dash import dcc, html, Input, Output, State, dash_table
import dash_bootstrap_components as dbc
import io, base64

# ----------------------------------------------------------------
# DATA -- numeric columns only
# ----------------------------------------------------------------
RAW = pd.read_csv("DMart_South_India_Sales_Data.csv", parse_dates=["Order Date"])
RAW["Year"] = RAW["Order Date"].dt.year.astype(int)
NUMERIC_COLS = ["Sales", "Discount", "Profit", "Quantity", "Profit Margin (%)"]
DF = RAW[NUMERIC_COLS + ["Year"]].dropna(subset=NUMERIC_COLS).reset_index(drop=True)
YEARS_ALL = sorted(DF["Year"].unique().tolist())

VAR_LABELS = {
    "Sales":           "Sales (Rs.)",
    "Discount":        "Discount Rate",
    "Profit":          "Profit (Rs.)",
    "Quantity":        "Quantity (units)",
    "Profit Margin (%)": "Profit Margin (%)",
}

DISC_BINS   = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35]
DISC_LABELS = ["10-15%", "15-20%", "20-25%", "25-30%", "30-35%"]

# ----------------------------------------------------------------
# PALETTE
# ----------------------------------------------------------------
C = dict(
    blue="#3b82d4", purple="#7c5cd8", green="#16a34a",
    orange="#d97706", red="#dc2626", teal="#0891b2",
    bg="#f8fafc", border="#e5e7eb", text="#1f2328", muted="#57606a",
)
PAL = [C["blue"], C["purple"], C["green"], C["orange"], C["red"], C["teal"]]

BASE = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="-apple-system,'Segoe UI',sans-serif", size=11, color=C["text"]),
    margin=dict(l=14, r=14, t=40, b=14),
    colorway=PAL,
)

# ----------------------------------------------------------------
# HELPERS
# ----------------------------------------------------------------
def flt(years, disc):
    lo, hi = disc[0] / 100, disc[1] / 100
    return DF[
        (DF["Year"].isin(years)) &
        (DF["Discount"] >= lo) &
        (DF["Discount"] <= hi)
    ].copy()


def eff_r(r):
    return "Weak" if abs(r) < 0.3 else ("Moderate" if abs(r) < 0.6 else "Strong")


def cohens_d(a, b):
    denom = np.sqrt((np.std(a, ddof=1) ** 2 + np.std(b, ddof=1) ** 2) / 2)
    return (np.mean(a) - np.mean(b)) / (denom if denom != 0 else 1)


def eta_sq(f, k, n):
    return (f * (k - 1)) / ((f * (k - 1)) + (n - k))


def cap(text):
    return html.P(text, style={
        "fontSize": "11px", "color": C["muted"], "fontStyle": "italic",
        "borderTop": "1px dashed " + C["border"],
        "paddingTop": "5px", "marginTop": "4px", "textAlign": "center",
    })


def card(title, *body):
    return dbc.Card([
        dbc.CardHeader(html.Strong(title, className="small")),
        dbc.CardBody(list(body)),
    ], className="mb-3 shadow-sm")


def tbl(df_, tid):
    return dash_table.DataTable(
        id=tid,
        data=df_.to_dict("records"),
        columns=[{"name": c, "id": c} for c in df_.columns],
        style_table={"overflowX": "auto", "fontSize": "12px"},
        style_header={
            "backgroundColor": "#f7f8fa", "fontWeight": "700",
            "fontSize": "11px", "border": "1px solid #e5e7eb", "color": "#57606a",
        },
        style_cell={"padding": "6px 10px", "border": "1px solid #e5e7eb"},
        style_data_conditional=[{"if": {"row_index": "odd"}, "backgroundColor": "#f7f8fa"}],
        page_size=15,
        sort_action="native",
    )


def kpis_row(pairs, colors):
    cols = []
    for (lbl, val), col in zip(pairs, colors):
        cols.append(dbc.Col(dbc.Card(dbc.CardBody([
            html.P(lbl, className="text-muted small mb-0"),
            html.H5(val, className="mb-0 fw-bold", style={"color": col}),
        ]), className="text-center shadow-sm", style={"borderTop": "3px solid " + col})))
    return dbc.Row(cols, className="g-2 mb-3")


def takeaways(bullets):
    return dbc.Card([
        dbc.CardHeader(html.Strong("Key Takeaways", className="small")),
        dbc.CardBody(html.Ul(
            [html.Li(b, className="mb-1 small") for b in bullets],
            className="mb-0",
        )),
    ], color="light", className="mt-2 mb-3")


def add_band(d):
    d = d.copy()
    d["Band"] = pd.cut(d["Discount"], bins=DISC_BINS, labels=DISC_LABELS, include_lowest=True)
    return d


# ----------------------------------------------------------------
# APP
# ----------------------------------------------------------------
app = dash.Dash(
    __name__,
    external_stylesheets=[
        dbc.themes.FLATLY,
        "https://cdn.jsdelivr.net/npm/bootstrap-icons@1.11.3/font/bootstrap-icons.min.css",
    ],
    title="DMart -- Statistical Analysis",
    suppress_callback_exceptions=True,
)

sidebar = dbc.Card([
    dbc.CardHeader(html.Strong("Filters")),
    dbc.CardBody([
        html.Label("Year", className="fw-semibold small"),
        dcc.Checklist(
            id="g-year",
            options=[{"label": " " + str(y), "value": y} for y in YEARS_ALL],
            value=YEARS_ALL,
            inputStyle={"marginRight": "5px"},
            labelStyle={"display": "block", "fontSize": "13px"},
        ),
        html.Hr(),
        html.Label("Variable (Distributions / Correlations)", className="fw-semibold small"),
        dcc.Dropdown(
            id="g-var",
            options=[{"label": v, "value": k} for k, v in VAR_LABELS.items()],
            value="Sales", clearable=False, style={"fontSize": "13px"},
        ),
        html.Hr(),
        html.Label("Discount Range", className="fw-semibold small"),
        dcc.RangeSlider(
            id="g-disc", min=10, max=35, step=1, value=[10, 35],
            marks={i: str(i) + "%" for i in range(10, 36, 5)},
            tooltip={"placement": "bottom", "always_visible": False},
        ),
        html.Hr(),
        html.Label("Significance Level (alpha)", className="fw-semibold small"),
        dcc.RadioItems(
            id="g-alpha",
            options=[{"label": " " + str(a), "value": a} for a in [0.01, 0.05, 0.10]],
            value=0.05,
            inputStyle={"marginRight": "5px"},
            labelStyle={"display": "inline-block", "marginRight": "10px", "fontSize": "13px"},
        ),
        html.Hr(),
        dbc.Button("Export CSV", id="btn-export", color="primary", size="sm",
                   outline=True, className="w-100"),
        dcc.Download(id="dl-export"),
    ]),
], className="mb-3 shadow-sm", style={"position": "sticky", "top": "10px"})

TS  = {"padding": "7px 16px", "fontSize": "13px"}
TSA = dict(**TS, **{"borderTop": "3px solid " + C["blue"], "fontWeight": "700", "background": "#fff"})

app.layout = dbc.Container(fluid=True,
    style={"background": C["bg"], "minHeight": "100vh", "paddingBottom": "40px"},
    children=[
        dbc.Row(dbc.Col(html.Div(
            style={
                "background": "#1e293b", "padding": "14px 28px",
                "display": "flex", "alignItems": "center",
                "gap": "14px", "marginBottom": "16px",
            },
            children=[
                html.Span("chart_bar", style={"fontSize": "26px", "color": "#f1f5f9"}),
                html.Div([
                    html.H5("DMart -- Statistical Analysis Dashboard",
                            style={"color": "#f1f5f9", "margin": "0", "fontWeight": "700"}),
                    html.Small("Numeric variables only  |  2015-2018  |  port 8051",
                               style={"color": "#94a3b8"}),
                ]),
            ],
        ))),
        dbc.Row([
            dbc.Col(sidebar, width=2),
            dbc.Col(width=10, children=[
                dcc.Tabs(id="tabs", value="tab-dist", children=[
                    dcc.Tab(label="Distributions",      value="tab-dist",  style=TS, selected_style=TSA),
                    dcc.Tab(label="Correlations",       value="tab-corr",  style=TS, selected_style=TSA),
                    dcc.Tab(label="Discount Behaviour", value="tab-disc",  style=TS, selected_style=TSA),
                    dcc.Tab(label="Hypothesis Lab",     value="tab-hyp",   style=TS, selected_style=TSA),
                ]),
                html.Div(id="tab-content", style={"paddingTop": "14px"}),
            ]),
        ]),
        html.Hr(),
        html.P(
            "DMart Statistical Analysis Dashboard  |  Plotly Dash + SciPy + Statsmodels  |  IBM Bob",
            className="text-center text-muted small pb-2",
        ),
    ],
)

GI = [
    Input("g-year",  "value"),
    Input("g-var",   "value"),
    Input("g-disc",  "value"),
    Input("g-alpha", "value"),
    Input("tabs",    "value"),
]


@app.callback(Output("tab-content", "children"), GI)
def render(years, var, disc, alpha, tab):
    d = flt(years or YEARS_ALL, disc or [10, 35])
    if d.empty:
        return dbc.Alert("No data for the selected filters.", color="warning")
    alpha = float(alpha) if alpha is not None else 0.05
    if tab == "tab-dist":  return build_dist(d, var, alpha)
    if tab == "tab-corr":  return build_corr(d, var, alpha)
    if tab == "tab-disc":  return build_disc(d, alpha)
    if tab == "tab-hyp":   return build_hyp(d, alpha)
    return html.Div()


@app.callback(
    Output("dl-export", "data"),
    Input("btn-export", "n_clicks"),
    [State("g-year", "value"), State("g-disc", "value")],
    prevent_initial_call=True,
)
def export(n, years, disc):
    d = flt(years or YEARS_ALL, disc or [10, 35])
    buf = io.StringIO()
    d[NUMERIC_COLS].describe().T.reset_index().to_csv(buf, index=False)
    return dict(
        content=base64.b64encode(buf.getvalue().encode()).decode(),
        filename="dmart_stats.csv", base64=True, type="text/csv",
    )


# ================================================================
# TAB 1 -- DISTRIBUTIONS
# ================================================================
def build_dist(d, var, alpha):
    s   = d[var].dropna()
    lbl = VAR_LABELS.get(var, var)
    mn, med = s.mean(), s.median()
    try:
        mode_v = float(s.mode().iloc[0])
    except Exception:
        mode_v = mn
    std_ = s.std()
    sk   = s.skew()
    kurt = s.kurt()
    q1, q3 = s.quantile(0.25), s.quantile(0.75)

    if sk > 0.5:
        shape = "Right-skewed -- a few very high values pull the mean above the median."
    elif sk < -0.5:
        shape = "Left-skewed -- a few very low values pull the mean below the median."
    else:
        shape = "Approximately symmetric -- mean and median are close."

    kp = kpis_row(
        [("Mean", f"{mn:.2f}"), ("Median", f"{med:.2f}"), ("Std Dev", f"{std_:.2f}"),
         ("Skewness", f"{sk:.3f}"), ("IQR", f"{q3-q1:.2f}"), ("N", f"{len(s):,}")],
        [C["blue"], C["green"], C["purple"], C["orange"], C["teal"], C["muted"]],
    )

    kde_x = np.linspace(s.min(), s.max(), 300)
    kde   = gaussian_kde(s)
    fig_h = go.Figure()
    fig_h.add_trace(go.Histogram(
        x=s, nbinsx=50, histnorm="probability density",
        name="Frequency", marker_color=C["blue"], opacity=0.55,
    ))
    fig_h.add_trace(go.Scatter(
        x=kde_x, y=kde(kde_x), mode="lines", name="KDE",
        line=dict(color=C["purple"], width=2.5),
    ))
    for v_, col_, nm_ in [
        (mn,     C["red"],   "Mean"),
        (med,    C["green"], "Median"),
        (mode_v, C["teal"],  "Mode"),
    ]:
        fig_h.add_vline(x=v_, line_color=col_, line_width=1.8, line_dash="dash",
                        annotation_text=nm_, annotation_position="top")
    fig_h.update_layout(**BASE, title="Distribution -- " + lbl,
                        xaxis_title=lbl, yaxis_title="Density", height=300)

    qq = stats.probplot(s, dist="norm")
    fig_qq = go.Figure()
    fig_qq.add_trace(go.Scatter(
        x=qq[0][0], y=qq[0][1], mode="markers",
        marker=dict(color=C["blue"], size=4, opacity=0.55), name="Data",
    ))
    fig_qq.add_trace(go.Scatter(
        x=qq[0][0], y=qq[1][0] * qq[0][0] + qq[1][1],
        mode="lines", line=dict(color=C["red"], width=2), name="Normal line",
    ))
    fig_qq.update_layout(**BASE, title="Q-Q Plot -- " + lbl, height=300,
                         xaxis_title="Theoretical quantiles",
                         yaxis_title="Sample quantiles")

    samp = s.sample(min(5000, len(s)), random_state=42)
    sw_s, sw_p = shapiro(samp)
    da_s, da_p = normaltest(s)
    norm_df = pd.DataFrame({
        "Test":      ["Shapiro-Wilk (sample=5k)", "D'Agostino K2"],
        "Statistic": [round(sw_s, 4), round(da_s, 4)],
        "p-value":   [f"{sw_p:.3e}", f"{da_p:.3e}"],
        "Verdict":   [
            "Normal" if sw_p >= alpha else "Not Normal",
            "Normal" if da_p >= alpha else "Not Normal",
        ],
    })

    fig_sm = make_subplots(rows=1, cols=5, subplot_titles=NUMERIC_COLS)
    for i, col_ in enumerate(NUMERIC_COLS):
        fig_sm.add_trace(go.Histogram(
            x=d[col_], nbinsx=30, marker_color=PAL[i],
            opacity=0.75, showlegend=False,
        ), row=1, col=i + 1)
    fig_sm.update_layout(**BASE, height=240, showlegend=False,
                         title="All Five Variables -- Shape at a Glance")

    tw = [
        lbl + f": mean {mn:.2f}, median {med:.2f} -- " + shape,
        f"Skewness {sk:.3f} | Kurtosis {kurt:.3f}.",
        f"Normality (Shapiro-Wilk p={sw_p:.2e}): "
        + ("normal" if sw_p >= alpha else "NOT normal")
        + f" at alpha={alpha}.",
    ]

    return html.Div([
        kp,
        dbc.Alert([html.Strong("Shape: "), shape],
                  color="info" if abs(sk) <= 0.5 else "warning",
                  className="py-2 small"),
        dbc.Row([
            dbc.Col(card(
                "Histogram + KDE",
                dcc.Graph(figure=fig_h),
                cap("Bars = frequency density. Purple curve = smoothed shape (KDE). "
                    "Dashed lines mark Mean (red), Median (green), Mode (teal)."),
            ), width=8),
            dbc.Col(card(
                "Q-Q Plot",
                dcc.Graph(figure=fig_qq),
                cap("If data is normal, points fall on the red line. "
                    "Curves or bends indicate skewness or heavy tails."),
            ), width=4),
        ]),
        card("Normality Tests",
             tbl(norm_df, "tbl-norm"),
             cap("Shapiro-Wilk tests a 5,000-row sample; D'Agostino tests all rows. "
                 "p < alpha means the variable is NOT normally distributed.")),
        card("All Variables -- Histogram Overview",
             dcc.Graph(figure=fig_sm),
             cap("Quick shape check for all five numeric variables. "
                 "Narrow peaks = concentrated values; wide spread = high variability.")),
        takeaways(tw),
    ])


# ================================================================
# TAB 2 -- CORRELATIONS
# ================================================================
def build_corr(d, var, alpha):
    nc = d[NUMERIC_COLS]

    p_corr = nc.corr(method="pearson").round(2)
    fig_ph = go.Figure(go.Heatmap(
        z=p_corr.values,
        x=list(p_corr.columns),
        y=list(p_corr.index),
        colorscale="RdBu", zmid=0, zmin=-1, zmax=1,
        text=p_corr.values,
        texttemplate="%{text}",
        textfont=dict(size=12, color="black"),
        colorbar=dict(
            title="r",
            tickvals=[-1, -0.5, 0, 0.5, 1],
            ticktext=["-1 (inverse)", "-0.5", "0 (none)", "0.5", "1 (perfect)"],
        ),
        hoverongaps=False,
    ))
    fig_ph.update_layout(
        **BASE,
        title="Pearson Correlation -- How strongly do pairs move together?",
        height=360,
    )

    pair_rows = []
    for i, c1 in enumerate(NUMERIC_COLS):
        for c2 in NUMERIC_COLS[i + 1:]:
            r_, p_ = pearsonr(nc[c1], nc[c2])
            pair_rows.append({
                "Variable 1":    c1,
                "Variable 2":    c2,
                "r":             round(r_, 3),
                "p-value":       round(p_, 5),
                "Strength":      eff_r(r_),
                "Significant":   "Yes" if p_ < alpha else "No",
                "Interpretation": (
                    "As " + c1 + " rises, " + c2 +
                    (" rises" if r_ > 0 else " falls") +
                    " -- " + eff_r(r_).lower() + " link."
                ),
            })
    pair_df = pd.DataFrame(pair_rows).sort_values("r", key=abs, ascending=False)

    x_col = var if var != "Profit" else "Sales"
    y_col = "Profit"
    X_ = sm.add_constant(d[x_col].values)
    ols = sm.OLS(d[y_col].values, X_).fit()
    slope, intercept = ols.params[1], ols.params[0]
    r2_, p_ols = ols.rsquared, ols.pvalues[1]

    x_range = np.linspace(d[x_col].min(), d[x_col].max(), 200)
    fig_reg = go.Figure()
    fig_reg.add_trace(go.Scatter(
        x=d[x_col], y=d[y_col], mode="markers",
        marker=dict(color=C["blue"], size=4, opacity=0.35), name="Data",
    ))
    fig_reg.add_trace(go.Scatter(
        x=x_range, y=slope * x_range + intercept,
        mode="lines", line=dict(color=C["red"], width=2.5), name="Fit",
    ))
    fig_reg.update_layout(
        **BASE,
        title=f"OLS Regression: {x_col} -> Profit  (R2={r2_:.3f})",
        xaxis_title=VAR_LABELS.get(x_col, x_col),
        yaxis_title="Profit (Rs.)",
        height=300,
    )

    fig_res = go.Figure()
    fig_res.add_trace(go.Scatter(
        x=ols.fittedvalues, y=ols.resid, mode="markers",
        marker=dict(color=C["purple"], size=4, opacity=0.45), showlegend=False,
    ))
    fig_res.add_hline(y=0, line_color=C["red"], line_width=1.5)
    fig_res.update_layout(
        **BASE, title="Residuals vs Fitted Values", height=260,
        xaxis_title="Fitted (predicted) Profit",
        yaxis_title="Residual (error)",
    )

    Xm   = sm.add_constant(d[["Discount", "Quantity", "Profit Margin (%)"]].copy())
    olsm = sm.OLS(d["Profit"], Xm).fit()
    vif_df = pd.DataFrame({
        "Predictor":   ["Discount", "Quantity", "Profit Margin (%)"],
        "Coefficient": olsm.params[1:].round(3).values,
        "p-value":     [f"{v:.4f}" for v in olsm.pvalues[1:]],
        "Significant": ["Yes" if v < alpha else "No" for v in olsm.pvalues[1:]],
        "VIF":         [round(variance_inflation_factor(Xm.values, i + 1), 2) for i in range(3)],
    })

    tw = [
        f"Strongest pair: {pair_df.iloc[0]['Variable 1']} <-> {pair_df.iloc[0]['Variable 2']} "
        f"(r={pair_df.iloc[0]['r']}, {pair_df.iloc[0]['Strength']}).",
        f"OLS {x_col}->Profit: slope={slope:.3f}, R2={r2_:.3f}. "
        + ("Statistically significant." if p_ols < alpha else "Not significant."),
        "Multi-regression Adj R2=" + str(round(olsm.rsquared_adj, 3)) +
        " -- Profit Margin is the strongest predictor.",
    ]

    return html.Div([
        card("Correlation Heatmap -- All Numeric Pairs",
             dcc.Graph(figure=fig_ph),
             cap("Each cell shows the Pearson r between two variables. "
                 "Red = positive relationship, Blue = inverse. "
                 "Numbers closer to +/-1 are stronger.")),
        card("Ranked Pair Table -- Strength of Each Relationship",
             tbl(pair_df, "tbl-pairs"),
             cap("All 10 pairs ranked by absolute r. "
                 "Strength: Weak <0.3, Moderate 0.3-0.6, Strong >0.6. "
                 "'Significant=Yes' means p < selected alpha.")),
        dbc.Row([
            dbc.Col(card(
                f"Simple Regression: {x_col} -> Profit",
                dcc.Graph(figure=fig_reg),
                html.P([html.Strong("Slope: "), f"{slope:.3f}  |  ",
                        html.Strong("R2: "), f"{r2_:.3f}  |  ",
                        html.Strong("p: "), f"{p_ols:.4f}"],
                       className="small mt-1 mb-0"),
                cap("Each dot is one order. The red line is the best-fit prediction. "
                    "R2 tells how much of Profit is explained by this single variable."),
            ), width=7),
            dbc.Col(card(
                "Residuals",
                dcc.Graph(figure=fig_res),
                cap("Error = Actual - Predicted. "
                    "Random scatter around zero is good. "
                    "A pattern means the model is missing something."),
            ), width=5),
        ]),
        card("Multiple Regression: Discount + Quantity + Profit Margin -> Profit",
             html.P([html.Strong("Adjusted R2: "),
                     f"{round(olsm.rsquared_adj, 3)}  -- ",
                     "this % of Profit variation is explained by all three predictors combined."],
                    className="small mb-2"),
             tbl(vif_df, "tbl-vif"),
             cap("Coefficient = effect on Profit per 1-unit rise in that variable. "
                 "VIF > 10 flags multicollinearity (predictors overlapping).")),
        takeaways(tw),
    ])


# ================================================================
# TAB 3 -- DISCOUNT BEHAVIOUR
# ================================================================
def build_disc(d, alpha):
    d2 = add_band(d)
    d2 = d2[d2["Band"].notna()]

    bs = d2.groupby("Band", observed=True).agg(
        Avg_Qty    =("Quantity",         "mean"),
        Total_Qty  =("Quantity",         "sum"),
        Avg_Sales  =("Sales",            "mean"),
        Avg_Profit =("Profit",           "mean"),
        Avg_Margin =("Profit Margin (%)", "mean"),
        Orders     =("Sales",            "count"),
    ).reset_index()
    bs["Band"] = bs["Band"].astype(str)

    sweet_q = bs.loc[bs["Avg_Qty"].idxmax(),    "Band"]
    sweet_p = bs.loc[bs["Avg_Profit"].idxmax(), "Band"]
    best_qv = bs["Avg_Qty"].max()
    marg_at = bs.loc[bs["Band"] == sweet_q, "Avg_Margin"].values[0]

    fig_b = make_subplots(specs=[[{"secondary_y": True}]])
    fig_b.add_trace(go.Bar(x=bs["Band"], y=bs["Avg_Qty"],
                            name="Avg Quantity", marker_color=C["blue"], opacity=0.85),
                    secondary_y=False)
    fig_b.add_trace(go.Bar(x=bs["Band"], y=bs["Avg_Sales"] / 1e3,
                            name="Avg Sales (Rs.K)", marker_color=C["teal"], opacity=0.75),
                    secondary_y=False)
    fig_b.add_trace(go.Scatter(x=bs["Band"], y=bs["Avg_Margin"],
                                name="Profit Margin %", mode="lines+markers",
                                line=dict(color=C["red"], width=2.5), marker_size=8),
                    secondary_y=True)
    fig_b.update_layout(**BASE,
                         title="Discount Band -- Avg Quantity, Sales & Profit Margin",
                         barmode="group", height=340,
                         legend=dict(orientation="h", y=1.12, x=0))
    fig_b.update_yaxes(title_text="Quantity / Sales (Rs.K)", secondary_y=False)
    fig_b.update_yaxes(title_text="Profit Margin (%)", secondary_y=True)

    da  = d["Discount"].values
    qa  = d["Quantity"].values
    srt = np.argsort(da)
    lq  = lowess(qa[srt], da[srt], frac=0.35, return_sorted=True)
    fig_lq = go.Figure()
    fig_lq.add_trace(go.Scatter(x=da, y=qa, mode="markers",
                                 marker=dict(color=C["blue"], size=4, opacity=0.25),
                                 name="Orders"))
    fig_lq.add_trace(go.Scatter(x=lq[:, 0], y=lq[:, 1], mode="lines",
                                 name="Trend", line=dict(color=C["red"], width=3)))
    fig_lq.update_layout(**BASE, title="Discount Rate vs Quantity Ordered",
                          xaxis_title="Discount Rate", yaxis_title="Quantity", height=290)

    sa = d["Sales"].values
    ls = lowess(sa[srt], da[srt], frac=0.35, return_sorted=True)
    fig_ls = go.Figure()
    fig_ls.add_trace(go.Scatter(x=da, y=sa, mode="markers",
                                 marker=dict(color=C["purple"], size=4, opacity=0.25),
                                 name="Orders"))
    fig_ls.add_trace(go.Scatter(x=ls[:, 0], y=ls[:, 1], mode="lines",
                                 name="Trend", line=dict(color=C["orange"], width=3)))
    fig_ls.update_layout(**BASE, title="Discount Rate vs Sales Value",
                          xaxis_title="Discount Rate", yaxis_title="Sales (Rs.)", height=290)

    piv = d2.groupby(["Year", "Band"], observed=True)["Quantity"].mean().unstack(fill_value=0)
    piv.columns = piv.columns.astype(str)
    fig_hm = go.Figure(go.Heatmap(
        z=piv.values, x=list(piv.columns), y=[str(y) for y in piv.index],
        colorscale="Blues",
        text=piv.values.round(1), texttemplate="%{text}",
        textfont=dict(size=11, color="black"),
        colorbar=dict(title="Avg Qty"),
        hoverongaps=False,
    ))
    fig_hm.update_layout(**BASE,
        title="Avg Units Ordered per Discount Band and Year",
        xaxis=dict(title="Discount Band", tickangle=0),
        yaxis=dict(title="Year"),
        height=260,
    )

    disp = bs.copy().round(2)
    disp.columns = ["Discount Band", "Avg Qty", "Total Qty",
                    "Avg Sales", "Avg Profit", "Avg Margin %", "Orders"]

    insight = (
        f"Customers order the most units (avg {best_qv:.1f}) at the {sweet_q} discount band, "
        f"but profit margin there is only {marg_at:.1f}%. "
        f"The highest profit per order is in the {sweet_p} band."
    )

    tw = [
        f"Most units ordered at {sweet_q} discount (avg {best_qv:.1f} units/order).",
        "Best profit per order: " + sweet_p + " band. " +
        ("Same as peak-volume band." if sweet_q == sweet_p else "Different from peak-volume band."),
        f"Profit margin at peak-volume band ({sweet_q}): {marg_at:.1f}%.",
    ]

    return html.Div([
        card("Summary by Discount Band",
             tbl(disp, "tbl-disc"),
             cap("Each row is one 5-point discount band. "
                 "Compare how quantity, sales, profit and margin change as discounts increase.")),
        card("Avg Quantity & Sales vs Profit Margin by Band",
             dcc.Graph(figure=fig_b),
             dbc.Alert(
                 [html.Strong("Sweet Spots -- "),
                  f"Peak volume: {sweet_q}  |  Peak profit: {sweet_p}  |  ",
                  "Same band!" if sweet_q == sweet_p
                  else "They differ -- volume and profit don't peak together."],
                 color="success" if sweet_q == sweet_p else "warning",
                 className="py-1 small mt-2",
             ),
             cap("Blue bars = avg quantity. Teal bars = avg sales. "
                 "Red line (right axis) = avg profit margin %. "
                 "Watch how margin moves as discount increases.")),
        dbc.Row([
            dbc.Col(card(
                "Does Higher Discount Mean More Units?",
                dcc.Graph(figure=fig_lq),
                cap("Each dot = one order. Red curve = smoothed trend (LOWESS). "
                    "Upward slope means more discount drives more quantity."),
            ), width=6),
            dbc.Col(card(
                "Does Higher Discount Mean Higher Sales Value?",
                dcc.Graph(figure=fig_ls),
                cap("Orange curve = smoothed trend. "
                    "Flat or falling line means higher discounts don't lift basket value."),
            ), width=6),
        ]),
        card("Avg Units Ordered -- Discount Band x Year",
             dcc.Graph(figure=fig_hm),
             cap("Each cell shows the average quantity for that discount band in that year. "
                 "Darker blue = more units ordered.")),
        dbc.Alert([html.Strong("Insight: "), insight], color="info", className="py-2 small"),
        takeaways(tw),
    ])


# ================================================================
# TAB 4 -- HYPOTHESIS LAB
# ================================================================
def build_hyp(d, alpha):
    alpha  = float(alpha) if alpha is not None else 0.05
    disc   = d["Discount"].values
    qty    = d["Quantity"].values
    sales  = d["Sales"].values
    profit = d["Profit"].values
    margin = d["Profit Margin (%)"].values
    hi     = d[d["Discount"] >= 0.25]
    lo     = d[d["Discount"] <  0.25]
    d2     = add_band(d)

    tests = []

    # T1 -- Discount vs Quantity (Pearson)
    r1, p1 = pearsonr(disc, qty)
    tests.append(dict(
        n=1,
        q="Does Discount rate correlate with Quantity ordered?",
        h0="Discount and Quantity are uncorrelated (r = 0).",
        h1="There is a significant linear correlation between them.",
        stat=f"r = {r1:.4f}",
        p=round(p1, 5),
        dof=len(d) - 2,
        effect=f"r = {r1:.4f} ({eff_r(r1)})",
        ok=bool(p1 < alpha),
        conc=(
            "Significant -- discount does influence quantity ordered."
            if p1 < alpha else
            "No significant linear link between discount rate and quantity."
        ) + f"  (Pearson r = {r1:.4f}, p = {p1:.4f})",
    ))

    # T2 -- Discount vs Profit Margin (Pearson)
    r2, p2 = pearsonr(disc, margin)
    tests.append(dict(
        n=2,
        q="Does Discount rate affect Profit Margin?",
        h0="Discount and Profit Margin are uncorrelated.",
        h1="There is a significant correlation between them.",
        stat=f"r = {r2:.4f}",
        p=round(p2, 5),
        dof=len(d) - 2,
        effect=f"r = {r2:.4f} ({eff_r(r2)})",
        ok=bool(p2 < alpha),
        conc=(
            "Significant -- higher discounts affect profit margin."
            if p2 < alpha else
            "No significant effect of discount rate on profit margin."
        ) + f"  (r = {r2:.4f}, p = {p2:.4f})",
    ))

    # T3 -- High vs Low Discount: Quantity (Welch t + Mann-Whitney)
    t3, p3   = ttest_ind(hi["Quantity"], lo["Quantity"], equal_var=False)
    _u3, pu3 = mannwhitneyu(hi["Quantity"], lo["Quantity"], alternative="two-sided")
    cd3      = cohens_d(hi["Quantity"].values, lo["Quantity"].values)
    tests.append(dict(
        n=3,
        q="High-discount (>=25%) vs Low-discount (<25%): does Quantity differ?",
        h0="Mean Quantity is the same in both discount groups.",
        h1="High-discount orders have a different mean Quantity.",
        stat=f"t = {t3:.4f}",
        p=round(p3, 5),
        dof=len(hi) + len(lo) - 2,
        effect=f"Cohen d = {cd3:.4f}",
        ok=bool(p3 < alpha),
        conc=(
            f"High-disc avg qty = {hi['Quantity'].mean():.2f} | "
            f"Low-disc avg qty = {lo['Quantity'].mean():.2f}. "
            f"Welch t = {t3:.4f}, p = {p3:.4f}  |  Mann-Whitney p = {pu3:.4f}. "
        ) + ("Significant difference." if p3 < alpha else "No significant difference."),
    ))

    # T4 -- High vs Low Discount: Profit (Welch t)
    t4, p4 = ttest_ind(hi["Profit"], lo["Profit"], equal_var=False)
    cd4    = cohens_d(hi["Profit"].values, lo["Profit"].values)
    tests.append(dict(
        n=4,
        q="High-discount vs Low-discount: does mean Profit differ?",
        h0="Mean Profit is the same in both discount groups.",
        h1="Profit differs between high and low discount groups.",
        stat=f"t = {t4:.4f}",
        p=round(p4, 5),
        dof=len(hi) + len(lo) - 2,
        effect=f"Cohen d = {cd4:.4f}",
        ok=bool(p4 < alpha),
        conc=(
            f"High-disc avg profit = {hi['Profit'].mean():.2f} | "
            f"Low-disc avg profit = {lo['Profit'].mean():.2f}. "
            f"Welch t = {t4:.4f}, p = {p4:.4f}. "
        ) + ("Significant difference." if p4 < alpha else "No significant difference."),
    ))

    # T5 -- ANOVA + Kruskal: Quantity across discount bands
    bgs = [
        d2[d2["Band"] == b]["Quantity"].dropna().values
        for b in DISC_LABELS if len(d2[d2["Band"] == b]) > 1
    ]
    vlb = [b for b in DISC_LABELS if len(d2[d2["Band"] == b]) > 1]
    if len(bgs) >= 2:
        f5, pf5  = f_oneway(*bgs)
        _h5, ph5 = kruskal(*bgs)
        n5 = sum(len(g) for g in bgs)
        e5 = eta_sq(f5, len(bgs), n5)
        tests.append(dict(
            n=5,
            q="Does mean Quantity differ across the five discount bands?",
            h0="Mean Quantity is equal across all discount bands.",
            h1="At least one band has a significantly different mean Quantity.",
            stat=f"F = {f5:.4f}",
            p=round(pf5, 5),
            dof=len(bgs) - 1,
            effect=f"eta2 = {e5:.4f}",
            ok=bool(pf5 < alpha),
            conc=(
                f"ANOVA F = {f5:.4f}, p = {pf5:.4f}  |  Kruskal-Wallis p = {ph5:.4f}. "
            ) + (
                "Significant -- quantity varies across discount bands."
                if pf5 < alpha else
                "No significant difference in quantity across bands."
            ),
        ))
    else:
        tests.append(dict(
            n=5, q="ANOVA -- Quantity by Discount Band",
            h0="N/A", h1="N/A", stat="N/A", p=1.0, dof=0, effect="N/A", ok=False,
            conc="Not enough data in each band for the current filter.",
        ))

    # T6 -- ANOVA: Sales across years
    yg = [
        d[d["Year"] == yr]["Sales"].dropna().values
        for yr in sorted(d["Year"].unique())
    ]
    if len(yg) >= 2:
        f6, pf6 = f_oneway(*yg)
        e6 = eta_sq(f6, len(yg), len(d))
        tests.append(dict(
            n=6,
            q="Does mean Sales differ significantly across years (2015-2018)?",
            h0="Mean Sales is equal across all years.",
            h1="At least one year has a different mean Sales.",
            stat=f"F = {f6:.4f}",
            p=round(pf6, 5),
            dof=len(yg) - 1,
            effect=f"eta2 = {e6:.4f}",
            ok=bool(pf6 < alpha),
            conc=(
                f"One-way ANOVA F = {f6:.4f}, p = {pf6:.4f}. "
            ) + (
                "Significant year-to-year Sales difference."
                if pf6 < alpha else
                "No significant Sales change across years."
            ),
        ))
    else:
        tests.append(dict(
            n=6, q="ANOVA -- Sales across years",
            h0="N/A", h1="N/A", stat="N/A", p=1.0, dof=0, effect="N/A", ok=False,
            conc="Need data from at least two years.",
        ))

    # Summary table
    sum_rows = []
    for t in tests:
        q_short = (t["q"][:62] + "...") if len(t["q"]) > 62 else t["q"]
        sum_rows.append({
            "Test":      "T" + str(t["n"]),
            "Question":  q_short,
            "Statistic": t["stat"],
            "p-value":   t["p"],
            "Effect":    t["effect"],
            "Decision":  "Reject H0" if t["ok"] else "Fail to Reject H0",
        })
    sum_df = pd.DataFrame(sum_rows)

    # Individual test cards
    cards_ = []
    for t in tests:

        if t["n"] in [1, 2]:
            y_arr = qty   if t["n"] == 1 else margin
            y_lbl = "Quantity" if t["n"] == 1 else "Profit Margin (%)"
            xf    = np.linspace(float(disc.min()), float(disc.max()), 100)
            m_, b_ = np.polyfit(disc, y_arr, 1)
            fig_m = go.Figure()
            fig_m.add_trace(go.Scatter(
                x=disc[:800].tolist(), y=y_arr[:800].tolist(), mode="markers",
                marker=dict(color=C["blue"], size=3, opacity=0.35), showlegend=False,
            ))
            fig_m.add_trace(go.Scatter(
                x=xf.tolist(), y=(m_ * xf + b_).tolist(), mode="lines",
                line=dict(color=C["red"], width=2), showlegend=False,
            ))
            fig_m.update_layout(**{**BASE, "margin": dict(l=5, r=5, t=18, b=5)},
                                 height=160,
                                 xaxis_title="Discount Rate",
                                 yaxis_title=y_lbl)

        elif t["n"] in [3, 4]:
            metric = "Quantity" if t["n"] == 3 else "Profit"
            fig_m  = go.Figure()
            for grp, grp_lbl, grp_col in [
                (hi, "High disc >=25%", C["red"]),
                (lo, "Low disc <25%",   C["blue"]),
            ]:
                fig_m.add_trace(go.Box(
                    y=grp[metric].tolist(), name=grp_lbl,
                    marker_color=grp_col, boxpoints=False,
                ))
            fig_m.update_layout(**{**BASE, "margin": dict(l=5, r=5, t=18, b=5)},
                                 height=160, showlegend=True,
                                 legend=dict(orientation="h", y=1.3, x=0),
                                 yaxis_title=metric)

        else:
            p_val = float(t["p"])
            a_val = float(alpha)
            y_max = max(p_val, a_val) * 2.0 + 0.02
            fig_m = go.Figure(go.Bar(
                x=["p-value", "alpha"],
                y=[p_val, a_val],
                marker_color=[
                    C["red"]    if t["ok"] else C["blue"],
                    C["orange"],
                ],
                text=[f"{p_val:.5f}", str(a_val)],
                textposition="outside",
            ))
            fig_m.update_layout(**{**BASE, "margin": dict(l=5, r=5, t=18, b=5)},
                                 height=160, showlegend=False,
                                 yaxis=dict(range=[0, y_max]))

        badge_color = "success" if t["ok"] else "secondary"
        badge_text  = "Reject H0 -- Significant" if t["ok"] else "Fail to Reject H0"

        cards_.append(dbc.Card([
            dbc.CardHeader(html.Strong("T" + str(t["n"]) + ": " + t["q"], className="small")),
            dbc.CardBody(dbc.Row([
                dbc.Col([
                    html.P([html.Strong("H0: "), t["h0"]], className="small mb-1"),
                    html.P([html.Strong("H1: "), t["h1"]], className="small mb-2"),
                    html.Table(html.Tbody([
                        html.Tr([html.Td(html.Strong("Statistic"), className="pe-3 small"),
                                 html.Td(t["stat"],     className="small")]),
                        html.Tr([html.Td(html.Strong("p-value"),   className="pe-3 small"),
                                 html.Td(str(t["p"]),   className="small")]),
                        html.Tr([html.Td(html.Strong("df"),        className="pe-3 small"),
                                 html.Td(str(t["dof"]), className="small")]),
                        html.Tr([html.Td(html.Strong("Effect"),    className="pe-3 small"),
                                 html.Td(t["effect"],   className="small")]),
                    ]), className="table table-sm table-borderless w-auto mb-2"),
                    dbc.Badge(badge_text, color=badge_color, className="fs-6"),
                    html.P(t["conc"], className="small text-muted fst-italic mt-2 mb-0"),
                ], width=7),
                dbc.Col(dcc.Graph(figure=fig_m, config={"displayModeBar": False}), width=5),
            ])),
        ], className="mb-3 shadow-sm"))

    tukey_sec = html.Div()
    if len(bgs) >= 2 and tests[4]["ok"]:
        all_q = np.concatenate(bgs)
        all_l = np.concatenate([[vlb[i]] * len(g) for i, g in enumerate(bgs)])
        tr    = pairwise_tukeyhsd(all_q, all_l)
        tk_df = pd.DataFrame(
            data=tr._results_table.data[1:],
            columns=[str(c) for c in tr._results_table.data[0]],
        )
        tukey_sec = card(
            "Tukey Post-Hoc -- Which Discount Band Pairs Differ in Quantity? (T5 follow-up)",
            tbl(tk_df, "tbl-tukey"),
            cap("Pairwise comparison of all discount bands. "
                "reject=True means those two bands have significantly different average quantities."),
        )

    tw = [
        f"T1 (Discount vs Quantity): r = {r1:.4f} -- "
        + ("significant correlation." if p1 < alpha else "no significant correlation."),
        "T3 (High vs Low discount on Quantity): "
        + ("significant difference" if tests[2]["ok"] else "no significant difference")
        + f" (p = {tests[2]['p']}).",
        "T6 (Sales across years): "
        + ("year significantly affects Sales" if tests[5]["ok"] else "Sales is stable across years")
        + f" (p = {tests[5]['p']}).",
    ]

    return html.Div([
        card("All 6 Tests at a Glance",
             tbl(sum_df, "tbl-hyp-sum"),
             cap("All 6 tests summarised. 'Reject H0' (green) means a real effect was detected. "
                 "Click any column header to sort.")),
        html.Div(cards_),
        tukey_sec,
        takeaways(tw),
    ])


# --- shared helper ---
def _datatable(df_, tid):
    return tbl(df_, tid)


# --- RUN ---
if __name__ == "__main__":
    print("\n" + "=" * 55)
    print("  DMart Statistical Analysis Dashboard")
    print("  Open: http://127.0.0.1:8051")
    print("=" * 55 + "\n")
    app.run(debug=False, port=8051)
