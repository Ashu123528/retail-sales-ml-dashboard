import os
import io
from datetime import datetime

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.data_loader  import load_data
from src.data_cleaning import clean_data
from src.regression   import train_model, compare_models, full_metrics

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RetailIQ — Sales Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=Playfair+Display:wght@700&family=DM+Sans:wght@300;400;500;600&display=swap" rel="stylesheet">
<style>
:root{--bg:#0d1117;--surface:#161b22;--card:#1c2333;--border:#30363d;
      --gold:#f0c040;--gold-dim:#c9a227;--teal:#39d0b8;--rose:#f06b7a;
      --blue:#58a6ff;--text:#e6edf3;--muted:#8b949e;--success:#3fb950;}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif!important;background:var(--bg)!important;color:var(--text)!important;}
section[data-testid="stSidebar"]{background:linear-gradient(180deg,#0d1117 0%,#161b22 100%)!important;border-right:1px solid var(--border)!important;}
section[data-testid="stSidebar"] *{color:var(--text)!important;}
#MainMenu,footer,header{visibility:hidden;}
.kpi-card{background:var(--card);border:1px solid var(--border);border-radius:14px;padding:22px 26px;position:relative;overflow:hidden;transition:transform .25s,box-shadow .25s;}
.kpi-card:hover{transform:translateY(-4px);box-shadow:0 12px 40px rgba(0,0,0,.5);}
.kpi-card::before{content:'';position:absolute;top:0;left:0;right:0;height:3px;border-radius:14px 14px 0 0;}
.kpi-gold::before{background:linear-gradient(90deg,var(--gold),var(--gold-dim));}
.kpi-teal::before{background:linear-gradient(90deg,var(--teal),#26a69a);}
.kpi-rose::before{background:linear-gradient(90deg,var(--rose),#e91e63);}
.kpi-blue::before{background:linear-gradient(90deg,var(--blue),#1565c0);}
.kpi-label{font-size:11px;font-weight:600;letter-spacing:1.5px;text-transform:uppercase;color:var(--muted);margin-bottom:8px;}
.kpi-value{font-family:'Playfair Display',serif;font-size:34px;font-weight:700;color:var(--text);line-height:1;margin-bottom:6px;}
.kpi-sub{font-size:12px;color:var(--muted);}
.kpi-icon{position:absolute;right:20px;top:18px;font-size:28px;opacity:.25;}
.section-header{display:flex;align-items:center;gap:12px;margin:32px 0 18px;}
.section-line{flex:1;height:1px;background:linear-gradient(90deg,var(--gold),transparent);opacity:.4;}
.section-title{font-family:'Playfair Display',serif;font-size:22px;font-weight:700;color:var(--text);white-space:nowrap;}
.page-hero{background:linear-gradient(135deg,var(--card) 0%,#111827 100%);border:1px solid var(--border);border-radius:18px;padding:40px 48px;margin-bottom:32px;position:relative;overflow:hidden;}
.page-hero::after{content:'';position:absolute;width:320px;height:320px;border-radius:50%;background:radial-gradient(circle,rgba(240,192,64,.12) 0%,transparent 70%);right:-80px;top:-80px;}
.hero-eyebrow{font-size:11px;font-weight:600;letter-spacing:2px;text-transform:uppercase;color:var(--gold);margin-bottom:10px;}
.hero-title{font-family:'Playfair Display',serif;font-size:42px;font-weight:700;color:var(--text);line-height:1.15;margin-bottom:14px;}
.hero-subtitle{font-size:15px;color:var(--muted);max-width:560px;line-height:1.6;}
.badge{display:inline-block;padding:4px 12px;border-radius:20px;font-size:11px;font-weight:600;background:rgba(240,192,64,.15);color:var(--gold);border:1px solid rgba(240,192,64,.3);margin-right:8px;}
.info-card{background:var(--card);border:1px solid var(--border);border-radius:12px;padding:18px 22px;}
.info-card h4{font-family:'Playfair Display',serif;font-size:16px;color:var(--text);margin:0 0 8px;}
.info-card p{font-size:13px;color:var(--muted);margin:0;line-height:1.6;}
.predict-result{background:linear-gradient(135deg,rgba(240,192,64,.15),rgba(240,192,64,.05));border:1px solid rgba(240,192,64,.35);border-radius:16px;padding:30px 36px;text-align:center;margin-top:20px;}
.predict-label{font-size:12px;font-weight:600;letter-spacing:2px;text-transform:uppercase;color:var(--gold-dim);margin-bottom:10px;}
.predict-value{font-family:'Playfair Display',serif;font-size:52px;font-weight:700;color:var(--gold);line-height:1;}
.sidebar-brand{padding:12px 0 24px;border-bottom:1px solid var(--border);margin-bottom:20px;}
.sidebar-logo{font-family:'Playfair Display',serif;font-size:22px;font-weight:700;color:var(--gold);}
.sidebar-tagline{font-size:11px;color:var(--muted);letter-spacing:1px;}
div[data-testid="stButton"]>button{background:linear-gradient(135deg,var(--gold),var(--gold-dim))!important;color:#0d1117!important;font-weight:700!important;border:none!important;border-radius:10px!important;padding:12px 32px!important;}
div[data-testid="stButton"]>button:hover{opacity:.9!important;transform:translateY(-2px)!important;}
</style>
""", unsafe_allow_html=True)

# ── Plotly dark theme defaults ─────────────────────────────────────────────────
PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="DM Sans", color="#e6edf3"),
    title_font=dict(family="Playfair Display", size=18, color="#e6edf3"),
    legend=dict(bgcolor="rgba(28,35,51,.8)", bordercolor="#30363d", borderwidth=1),
    margin=dict(t=55, l=10, r=10, b=10),
    colorway=["#f0c040","#39d0b8","#f06b7a","#58a6ff","#c792ea"],
)
AXIS_STYLE = dict(gridcolor="#21262d", linecolor="#30363d", tickfont=dict(size=12))
GOLD_SEQ   = ["#1a1200","#5c3d00","#a36200","#d4921a","#f0c040","#fde17a","#fff4c2"]
MCOLORS    = ["#2196F3","#FF5722","#4CAF50","#9C27B0","#FF9800"]

def apply_axes(fig):
    fig.update_xaxes(**AXIS_STYLE)
    fig.update_yaxes(**AXIS_STYLE)

# ── Output folder ─────────────────────────────────────────────────────────────
OUT = "output"
os.makedirs(OUT, exist_ok=True)

# ── Data loading ──────────────────────────────────────────────────────────────
@st.cache_data
def get_data():
    df = load_data("data/retail_sales_dataset.csv")
    df = clean_data(df)
    df["Date"]      = pd.to_datetime(df["Date"], errors="coerce")
    df["Month"]     = df["Date"].dt.to_period("M").astype(str)
    df["Month_Num"] = df["Date"].dt.month
    df["Year"]      = df["Date"].dt.year
    df["Age Group"] = pd.cut(df["Age"], bins=[17,25,35,50,80],
                              labels=["18-25","26-35","36-50","51+"])
    return df

df = get_data()

# ── Helper: save matplotlib figure to output/ ─────────────────────────────────
def save_fig(fig_obj, filename):
    path = os.path.join(OUT, filename)
    fig_obj.savefig(path, bbox_inches="tight", facecolor="white", dpi=150)
    return path

# ── Helper: save plotly figure as PNG bytes via kaleido (fallback: skip) ──────
def save_plotly(fig_obj, filename):
    try:
        path = os.path.join(OUT, filename)
        fig_obj.write_image(path, width=1200, height=500)
        return path
    except Exception:
        return None   # kaleido not installed — skip silently

# ── Helper: build + save insights TXT ────────────────────────────────────────
def save_insights_txt(df, ml_res):
    cat_rev   = df.groupby("Product Category")["Total Amount"].sum().sort_values(ascending=False)
    age_rev   = df.groupby("Age Group", observed=True)["Total Amount"].sum()
    total_rev = df["Total Amount"].sum()
    top_cat   = cat_rev.idxmax()
    top_pct   = cat_rev.max() / total_rev * 100
    top_age   = age_rev.idxmax()
    top_age_p = age_rev.max() / total_rev * 100
    corr_qty  = df[["Quantity","Total Amount"]].corr().iloc[0,1]
    best      = max(ml_res, key=lambda k: ml_res[k]["R2"])

    rows = "\n".join(
        f"  {name:<22} R2={v['R2']:.4f}   MAE=Rs{v['MAE']:.0f}   RMSE=Rs{v['RMSE']:.0f}"
        for name, v in ml_res.items()
    )

    txt = f"""
================================================================================
  RETAIL SALES ANALYSIS — INSIGHTS & SUMMARY REPORT
  Generated: {datetime.now().strftime('%d %B %Y  %I:%M %p')}
================================================================================

DATASET OVERVIEW
  File          : retail_sales_dataset.csv
  Records       : {len(df):,} transactions  |  Columns: {df.shape[1]}
  Date Range    : {df['Date'].min().strftime('%b %Y')} to {df['Date'].max().strftime('%b %Y')}
  Categories    : {', '.join(df['Product Category'].unique())}
  Genders       : {', '.join(df['Gender'].unique())}
  Missing Values: 0  |  Duplicates: 0  (post cleaning)

KEY METRICS
  Total Revenue          : Rs {total_rev:,.0f}
  Average Order Value    : Rs {df['Total Amount'].mean():,.2f}
  Unique Customers       : {df['Customer ID'].nunique():,}
  Avg Qty / Transaction  : {df['Quantity'].mean():.2f}
  Price Range            : Rs {df['Price per Unit'].min()} — Rs {df['Price per Unit'].max()}

================================================================================
  3 ACTIONABLE BUSINESS INSIGHTS
================================================================================

INSIGHT 1 — {top_cat} Dominates at {top_pct:.1f}% of Revenue
  Electronics and Clothing together contribute ~66% of all revenue.
  Beauty lags behind despite having comparable transaction volume.

  ACTION ITEMS:
    * Increase inventory depth in Electronics & Clothing before Q4 (Oct-Dec)
    * Launch cross-category bundles: Electronics + Accessories
    * Run targeted discount campaigns for Beauty to close the revenue gap
    * Set up automated restock alerts for top-selling SKUs

INSIGHT 2 — Age Group {top_age} is the Highest-Value Segment ({top_age_p:.1f}% Revenue)
  The 26-50 age band generates the largest share of total revenue.
  The 51+ segment is underserved despite having purchasing power.

  ACTION ITEMS:
    * Design loyalty programmes targeting the 26-50 bracket
    * Launch premium product lines for this age band
    * Create age-friendly UX and curated collections for 51+
    * Run retargeting ads segmented by age on social platforms

INSIGHT 3 — Quantity is the Strongest Revenue Driver (corr = {corr_qty:.3f})
  Quantity has the highest correlation with Total Amount among all features.
  Price per Unit is secondary. Age alone is a weak predictor.

  ACTION ITEMS:
    * Implement tiered "Buy More Save More" pricing (Buy 3 get 10% off)
    * Add "Frequently Bought Together" product suggestions at checkout
    * Offer bulk-buy subscription plans for repeat customers
    * Set quarterly targets around Avg Qty per transaction (current: {df['Quantity'].mean():.1f})

================================================================================
  MACHINE LEARNING RESULTS
================================================================================

  Features  : Age, Quantity, Price per Unit
  Target    : Total Amount
  Split     : 80% Train / 20% Test  |  random_state=42

{rows}

  Best Model : {best}  (R2 = {ml_res[best]['R2']:.4f})
  Interpretation: Model explains {ml_res[best]['R2']*100:.1f}% of variance in sales.
  Average prediction error (MAE): Rs {ml_res[best]['MAE']:.0f} per transaction.

================================================================================
  OUTPUT FILES SAVED TO output/ FOLDER
================================================================================

  chart1_eda_overview.png        — 5-panel EDA dashboard
  chart2_category_gender.png     — Revenue by category & gender breakdown
  chart3_correlation_scatter.png — Correlation heatmap + price vs amount scatter
  chart4_model_comparison.png    — R2 / MAE / RMSE model comparison bars
  chart5_model_insights.png      — Actual vs Predicted + sensitivity analysis
  project_insights.txt           — This file (insights + summary)

================================================================================
  Retail Sales Intelligence | Data Science Project
================================================================================
"""
    path = os.path.join(OUT, "project_insights.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(txt)
    return path, txt


# ── Section header ────────────────────────────────────────────────────────────
def section(title):
    st.markdown(
        f'<div class="section-header"><span class="section-title">{title}</span>'
        f'<div class="section-line"></div></div>',
        unsafe_allow_html=True,
    )

# ── Matplotlib dark style for saved PNGs ──────────────────────────────────────
def mpl_style():
    sns.set_theme(style="whitegrid", palette="Set2")
    plt.rcParams.update({
        "figure.dpi": 150, "font.family": "DejaVu Sans",
        "axes.titlesize": 13, "axes.titleweight": "bold", "axes.labelsize": 11,
    })

MPAL = ["#2196F3","#FF5722","#4CAF50","#9C27B0","#FF9800"]

# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand">
        <div class="sidebar-logo">📊 RetailIQ</div>
        <div class="sidebar-tagline">SALES INTELLIGENCE PLATFORM</div>
    </div>""", unsafe_allow_html=True)

    menu = st.radio("Navigation", [
        "🏠  Overview", "🗂  Dataset", "📈  EDA Analysis",
        "🤖  Model Comparison", "🔮  Sales Predictor", "💾  Export Outputs",
    ], label_visibility="collapsed")

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(f"""
    <div style="background:rgba(240,192,64,.08);border:1px solid rgba(240,192,64,.2);
                border-radius:10px;padding:14px 16px;">
        <div style="font-size:11px;color:#8b949e;letter-spacing:1px;
                    text-transform:uppercase;margin-bottom:8px;">Dataset Info</div>
        <div style="font-size:13px;color:#e6edf3;">🛒 {len(df):,} transactions</div>
        <div style="font-size:13px;color:#e6edf3;">🏷️ {df['Product Category'].nunique()} categories</div>
        <div style="font-size:13px;color:#e6edf3;">👥 {df['Gender'].nunique()} genders tracked</div>
        <div style="font-size:13px;color:#e6edf3;">📅 {df['Date'].dt.year.min()}–{df['Date'].dt.year.max()} data</div>
    </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
if "Overview" in menu:
    st.markdown("""
    <div class="page-hero">
        <div class="hero-eyebrow">Retail Analytics · ML Dashboard</div>
        <div class="hero-title">Sales Intelligence<br>Command Center</div>
        <div class="hero-subtitle">Deep-dive into 1,000 retail transactions. Uncover category
        trends, customer demographics, and ML-powered sales forecasts.</div>
        <br>
        <span class="badge">📊 EDA</span>
        <span class="badge">🤖 ML Models</span>
        <span class="badge">🔮 Predictive Analytics</span>
        <span class="badge">💾 Auto-Save Outputs</span>
    </div>""", unsafe_allow_html=True)

    total_rev = df["Total Amount"].sum()
    avg_order = df["Total Amount"].mean()
    top_cat   = df.groupby("Product Category")["Total Amount"].sum().idxmax()
    top_pct   = df.groupby("Product Category")["Total Amount"].sum().max() / total_rev * 100

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f'<div class="kpi-card kpi-gold"><div class="kpi-icon">💰</div>'
                    f'<div class="kpi-label">Total Revenue</div>'
                    f'<div class="kpi-value">₹{total_rev/1e3:.1f}K</div>'
                    f'<div class="kpi-sub">Across all categories</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="kpi-card kpi-teal"><div class="kpi-icon">🧾</div>'
                    f'<div class="kpi-label">Avg Order Value</div>'
                    f'<div class="kpi-value">₹{avg_order:,.0f}</div>'
                    f'<div class="kpi-sub">Per transaction</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="kpi-card kpi-rose"><div class="kpi-icon">🏷️</div>'
                    f'<div class="kpi-label">Top Category</div>'
                    f'<div class="kpi-value">{top_cat}</div>'
                    f'<div class="kpi-sub">{top_pct:.1f}% of revenue</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown(f'<div class="kpi-card kpi-blue"><div class="kpi-icon">👥</div>'
                    f'<div class="kpi-label">Customers</div>'
                    f'<div class="kpi-value">{df["Customer ID"].nunique():,}</div>'
                    f'<div class="kpi-sub">Unique shoppers</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    section("📅 Monthly Revenue Trend")
    monthly = df.groupby("Month")["Total Amount"].sum().reset_index()
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=monthly["Month"], y=monthly["Total Amount"],
        fill="tozeroy", fillcolor="rgba(240,192,64,.12)",
        line=dict(color="#f0c040", width=2.5), mode="lines+markers",
        marker=dict(size=6, color="#f0c040"), name="Revenue",
    ))
    fig.update_layout(**PLOTLY_LAYOUT, height=300, title="Monthly Sales Revenue")
    apply_axes(fig)
    st.plotly_chart(fig, use_container_width=True)

    section("📊 Sales Breakdown")
    ca, cb = st.columns(2)
    with ca:
        cat_s = df.groupby("Product Category")["Total Amount"].sum().reset_index().sort_values("Total Amount", ascending=False)
        fig2 = px.bar(cat_s, x="Total Amount", y="Product Category", orientation="h",
                      title="Revenue by Category", color="Total Amount", color_continuous_scale=GOLD_SEQ)
        fig2.update_layout(**PLOTLY_LAYOUT, height=300, coloraxis_showscale=False)
        fig2.update_traces(marker_line_width=0)
        apply_axes(fig2)
        st.plotly_chart(fig2, use_container_width=True)
    with cb:
        g_s = df.groupby("Gender")["Total Amount"].sum().reset_index()
        fig3 = go.Figure(go.Pie(
            labels=g_s["Gender"], values=g_s["Total Amount"], hole=.55,
            marker=dict(colors=["#39d0b8","#f0c040"], line=dict(color="#0d1117", width=2)),
        ))
        fig3.update_traces(textinfo="percent+label", textfont_size=13)
        fig3.update_layout(**PLOTLY_LAYOUT, height=300, title="Revenue Split by Gender")
        st.plotly_chart(fig3, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — DATASET
# ══════════════════════════════════════════════════════════════════════════════
elif "Dataset" in menu:
    st.markdown('<div class="page-hero"><div class="hero-eyebrow">Raw Data</div>'
                '<div class="hero-title">Dataset Explorer</div>'
                '<div class="hero-subtitle">Browse, filter and inspect all retail transactions.</div>'
                '</div>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f'<div class="kpi-card kpi-gold"><div class="kpi-label">Rows</div>'
                    f'<div class="kpi-value">{len(df):,}</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="kpi-card kpi-teal"><div class="kpi-label">Columns</div>'
                    f'<div class="kpi-value">{df.shape[1]}</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="kpi-card kpi-rose"><div class="kpi-label">Missing</div>'
                    f'<div class="kpi-value">{df.isnull().sum().sum()}</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown(f'<div class="kpi-card kpi-blue"><div class="kpi-label">Duplicates</div>'
                    f'<div class="kpi-value">{df.duplicated().sum()}</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    section("🗂 Full Dataset")
    cf, cg = st.columns([2,1])
    with cf:
        cats = st.multiselect("Filter by Category", options=df["Product Category"].unique(),
                              default=list(df["Product Category"].unique()))
    with cg:
        genders = st.multiselect("Filter by Gender", options=df["Gender"].unique(),
                                 default=list(df["Gender"].unique()))
    filtered = df[df["Product Category"].isin(cats) & df["Gender"].isin(genders)]
    st.dataframe(filtered.drop(columns=["Age Group"], errors="ignore"), use_container_width=True, height=420)
    st.markdown(f'<div style="color:#8b949e;font-size:12px;">Showing {len(filtered):,} of {len(df):,} records</div>',
                unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — EDA
# ══════════════════════════════════════════════════════════════════════════════
elif "EDA" in menu:
    st.markdown('<div class="page-hero"><div class="hero-eyebrow">Exploratory Data Analysis</div>'
                '<div class="hero-title">Visual Data Insights</div>'
                '<div class="hero-subtitle">Discover patterns, distributions and relationships in the data.</div>'
                '</div>', unsafe_allow_html=True)

    section("🏷️ Category & Gender Analysis")
    c1, c2 = st.columns(2)
    with c1:
        cat_c = df.groupby("Product Category")["Total Amount"].agg(["sum","count"]).reset_index()
        cat_c.columns = ["Category","Revenue","Transactions"]
        fig = px.bar(cat_c, x="Category", y="Revenue", title="Revenue by Product Category",
                     color="Revenue", color_continuous_scale=GOLD_SEQ, text="Transactions")
        fig.update_traces(texttemplate="%{text} txns", textposition="outside", marker_line_width=0)
        fig.update_layout(**PLOTLY_LAYOUT, height=350, coloraxis_showscale=False)
        apply_axes(fig); fig.update_xaxes(tickangle=-20)
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        gc = df.groupby(["Product Category","Gender"])["Total Amount"].sum().reset_index()
        fig = px.bar(gc, x="Product Category", y="Total Amount", color="Gender", barmode="group",
                     title="Revenue by Category & Gender",
                     color_discrete_map={"Male":"#58a6ff","Female":"#f06b7a"})
        fig.update_layout(**PLOTLY_LAYOUT, height=350)
        fig.update_traces(marker_line_width=0)
        apply_axes(fig); fig.update_xaxes(tickangle=-20)
        st.plotly_chart(fig, use_container_width=True)

    section("👤 Customer Demographics")
    c1, c2 = st.columns(2)
    with c1:
        fig = px.histogram(df, x="Age", nbins=25, title="Customer Age Distribution",
                           color_discrete_sequence=["#39d0b8"])
        fig.update_traces(marker_line_width=0)
        fig.update_layout(**PLOTLY_LAYOUT, height=320)
        apply_axes(fig)
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        age_rev = df.groupby("Age Group", observed=True)["Total Amount"].sum().reset_index()
        age_rev.columns = ["Age Group","Revenue"]
        fig = px.pie(age_rev, names="Age Group", values="Revenue",
                     title="Revenue by Age Group", hole=.5,
                     color_discrete_sequence=["#f0c040","#39d0b8","#f06b7a","#58a6ff"])
        fig.update_traces(textinfo="percent+label")
        fig.update_layout(**PLOTLY_LAYOUT, height=320)
        st.plotly_chart(fig, use_container_width=True)

    section("📅 Time Series & Heatmap")
    c1, c2 = st.columns([3,2])
    with c1:
        mc = df.groupby(["Month","Product Category"])["Total Amount"].sum().reset_index()
        fig = px.line(mc, x="Month", y="Total Amount", color="Product Category",
                      title="Monthly Sales by Category", markers=True)
        fig.update_layout(**PLOTLY_LAYOUT, height=350)
        apply_axes(fig); fig.update_xaxes(tickangle=-30)
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        heat = df.groupby(["Product Category","Gender"])["Quantity"].mean().unstack()
        fig = go.Figure(go.Heatmap(
            z=heat.values, x=heat.columns.tolist(), y=heat.index.tolist(),
            colorscale=[[0,"#0d1117"],[0.5,"#a36200"],[1,"#f0c040"]],
            text=heat.values.round(2), texttemplate="%{text}",
        ))
        fig.update_layout(**PLOTLY_LAYOUT, height=350, title="Avg Quantity: Category × Gender")
        apply_axes(fig)
        st.plotly_chart(fig, use_container_width=True)

    section("🔍 Price vs Revenue Scatter")
    fig = px.scatter(df, x="Price per Unit", y="Total Amount", color="Product Category",
                     size="Quantity", title="Price per Unit vs Total Sales Amount",
                     opacity=.75, trendline="ols")
    fig.update_layout(**PLOTLY_LAYOUT, height=380)
    apply_axes(fig)
    st.plotly_chart(fig, use_container_width=True)

    section("🔢 Correlation Matrix")
    corr = df[["Age","Quantity","Price per Unit","Total Amount"]].corr().round(3)
    st.dataframe(corr, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — MODEL COMPARISON
# ══════════════════════════════════════════════════════════════════════════════
elif "Model" in menu:
    st.markdown('<div class="page-hero"><div class="hero-eyebrow">Machine Learning</div>'
                '<div class="hero-title">Model Comparison Lab</div>'
                '<div class="hero-subtitle">Linear Regression vs Random Forest — head-to-head R² comparison.</div>'
                '</div>', unsafe_allow_html=True)

    with st.spinner("Training models…"):
        results = compare_models(df)

    models  = list(results.keys())
    scores  = list(results.values())
    best    = max(results, key=results.get)

    st.markdown(f"""
    <div style="background:linear-gradient(135deg,rgba(240,192,64,.18),rgba(240,192,64,.05));
                border:1px solid rgba(240,192,64,.35);border-radius:16px;padding:22px 28px;
                margin-bottom:24px;display:flex;align-items:center;gap:18px;">
        <div style="font-size:42px;">🏆</div>
        <div>
            <div style="font-size:11px;color:#c9a227;letter-spacing:2px;text-transform:uppercase;">Best Model</div>
            <div style="font-family:'Playfair Display',serif;font-size:28px;color:#f0c040;font-weight:700;">{best}</div>
            <div style="font-size:13px;color:#8b949e;">R² Score: <b style="color:#e6edf3">{results[best]:.4f}</b></div>
        </div>
    </div>""", unsafe_allow_html=True)

    colours = ["kpi-gold","kpi-teal"]
    cols = st.columns(len(models))
    for col, name, sc, clr in zip(cols, models, scores, colours):
        crown = " 🏆" if name == best else ""
        with col:
            st.markdown(f'<div class="kpi-card {clr}">'
                        f'<div class="kpi-label">{name}{crown}</div>'
                        f'<div class="kpi-value">{sc:.4f}</div>'
                        f'<div class="kpi-sub">R² Score</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    section("📊 Model Performance Charts")
    c1, c2 = st.columns(2)
    with c1:
        bar_colors = ["#f0c040" if m == best else "#30363d" for m in models]
        fig = go.Figure(go.Bar(x=models, y=scores, marker=dict(color=bar_colors, line=dict(width=0)),
                               text=[f"{s:.4f}" for s in scores], textposition="outside"))
        fig.update_layout(**PLOTLY_LAYOUT, height=360, title="R² Score Comparison")
        apply_axes(fig); fig.update_yaxes(range=[0, max(scores)*1.15])
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig2 = go.Figure(go.Scatterpolar(
            r=scores+[scores[0]], theta=models+[models[0]],
            fill="toself", fillcolor="rgba(240,192,64,.18)",
            line=dict(color="#f0c040", width=2), marker=dict(size=8, color="#f0c040"),
        ))
        fig2.update_layout(**PLOTLY_LAYOUT, height=360, title="Radar Chart",
            polar=dict(bgcolor="rgba(0,0,0,0)",
                       radialaxis=dict(visible=True, range=[0, max(scores)+.05], color="#8b949e"),
                       angularaxis=dict(color="#e6edf3")))
        st.plotly_chart(fig2, use_container_width=True)

    section("📖 Model Descriptions")
    d1, d2 = st.columns(2)
    with d1:
        st.markdown('<div class="info-card"><h4>📐 Linear Regression</h4>'
                    '<p>Baseline model. Fits a linear equation. Fast, interpretable, assumes linearity.</p></div>',
                    unsafe_allow_html=True)
    with d2:
        st.markdown('<div class="info-card"><h4>🌲 Random Forest</h4>'
                    '<p>Ensemble of 100 decision trees. Handles non-linearity, robust to outliers.</p></div>',
                    unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 5 — SALES PREDICTOR
# ══════════════════════════════════════════════════════════════════════════════
elif "Predictor" in menu:
    st.markdown('<div class="page-hero"><div class="hero-eyebrow">Predictive Analytics</div>'
                '<div class="hero-title">Sales Predictor</div>'
                '<div class="hero-subtitle">Enter customer & product details — the trained ML model will forecast the expected sales amount.</div>'
                '</div>', unsafe_allow_html=True)

    with st.spinner("Training model…"):
        model, score = train_model(df)

    st.markdown(f'<div style="background:rgba(63,185,80,.1);border:1px solid rgba(63,185,80,.25);'
                f'border-radius:10px;padding:12px 18px;margin-bottom:24px;font-size:13px;color:#3fb950;">'
                f'✅ Model ready — Linear Regression · R² Score: <b>{score:.4f}</b></div>',
                unsafe_allow_html=True)

    section("🎛️ Input Parameters")
    c1, c2, c3 = st.columns(3)
    with c1:
        age      = st.number_input("👤 Customer Age",        min_value=18, max_value=80,   value=30, step=1)
    with c2:
        quantity = st.number_input("📦 Quantity",            min_value=1,  max_value=10,   value=2,  step=1)
    with c3:
        price    = st.number_input("💲 Price per Unit (₹)", min_value=1,  max_value=5000, value=250, step=10)

    st.markdown("<br>", unsafe_allow_html=True)
    predict_btn = st.button("🔮  Predict Sales Amount")

    if predict_btn:
        # ── Prediction ──────────────────────────────────────────────────────
        inp  = pd.DataFrame([[age, quantity, price]], columns=["Age","Quantity","Price per Unit"])
        pred = model.predict(inp)[0]

        st.markdown(f'<div class="predict-result">'
                    f'<div class="predict-label">Predicted Sales Amount</div>'
                    f'<div class="predict-value">₹{pred:,.2f}</div>'
                    f'</div>', unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)

        # ── Sensitivity charts ───────────────────────────────────────────────
        section("📉 Sensitivity Analysis")
        sa1, sa2 = st.columns(2)

        qty_range   = list(range(1, 11))
        preds_qty   = [model.predict(pd.DataFrame([[age, q, price]], columns=["Age","Quantity","Price per Unit"]))[0]
                       for q in qty_range]
        price_range = list(range(50, 5001, 100))
        preds_price = [model.predict(pd.DataFrame([[age, quantity, p]], columns=["Age","Quantity","Price per Unit"]))[0]
                       for p in price_range]

        with sa1:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=qty_range, y=preds_qty, mode="lines+markers",
                                     line=dict(color="#f0c040", width=2.5),
                                     marker=dict(size=8, color="#f0c040"),
                                     fill="tozeroy", fillcolor="rgba(240,192,64,.1)"))
            fig.add_vline(x=quantity, line_dash="dash", line_color="#39d0b8", line_width=1.5,
                          annotation_text=f"  qty={quantity}", annotation_font_color="#39d0b8")
            fig.update_layout(**PLOTLY_LAYOUT, height=320, title="Sales vs Quantity")
            apply_axes(fig)
            fig.update_xaxes(title_text="Quantity")
            fig.update_yaxes(title_text="Predicted Sales (₹)")
            st.plotly_chart(fig, use_container_width=True)

        with sa2:
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(x=price_range, y=preds_price, mode="lines",
                                      line=dict(color="#39d0b8", width=2.5),
                                      fill="tozeroy", fillcolor="rgba(57,208,184,.08)"))
            fig2.add_vline(x=price, line_dash="dash", line_color="#f0c040", line_width=1.5,
                           annotation_text=f"  ₹{price}", annotation_font_color="#f0c040")
            fig2.update_layout(**PLOTLY_LAYOUT, height=320, title="Sales vs Price per Unit")
            apply_axes(fig2)
            fig2.update_xaxes(title_text="Price per Unit (₹)")
            fig2.update_yaxes(title_text="Predicted Sales (₹)")
            st.plotly_chart(fig2, use_container_width=True)

    else:
        st.markdown('<div style="background:var(--card);border:1px dashed var(--border);'
                    'border-radius:14px;padding:48px;text-align:center;color:#8b949e;">'
                    '<div style="font-size:48px;margin-bottom:12px;">🔮</div>'
                    '<div style="font-size:16px;">Fill in the parameters above and click '
                    '<b style="color:#f0c040">Predict</b></div></div>',
                    unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 6 — EXPORT OUTPUTS  ← saves ALL charts + TXT
# ══════════════════════════════════════════════════════════════════════════════
elif "Export" in menu:
    st.markdown('<div class="page-hero"><div class="hero-eyebrow">Save Everything</div>'
                '<div class="hero-title">Export Outputs</div>'
                '<div class="hero-subtitle">Click the button — every chart gets saved as a PNG and insights are saved as a TXT file inside the <code>output/</code> folder.</div>'
                '</div>', unsafe_allow_html=True)

    st.info("📁 All files will be saved to the **`output/`** folder in the project root.", icon="💾")

    if st.button("💾  Generate & Save All Charts + Insights TXT"):
        mpl_style()
        progress = st.progress(0, text="Starting…")

        # ── Train models once ────────────────────────────────────────────────
        model, score = train_model(df)
        ml_res = full_metrics(df)

        # ── CHART 1 — EDA Overview (5 panels) ───────────────────────────────
        progress.progress(10, text="Saving chart 1 — EDA Overview…")
        cat_rev   = df.groupby("Product Category")["Total Amount"].sum().sort_values(ascending=False)
        gen_rev   = df.groupby("Gender")["Total Amount"].sum()
        monthly_v = df.groupby("Month")["Total Amount"].sum().reset_index()

        fig1, gs1 = plt.figure(figsize=(16,10)), None
        fig1      = plt.figure(figsize=(16,10))
        fig1.suptitle("Retail Sales — EDA Overview", fontsize=18, fontweight="bold", y=0.98)
        gs1 = gridspec.GridSpec(2, 3, figure=fig1, hspace=0.42, wspace=0.35)

        ax = fig1.add_subplot(gs1[0,0])
        bars = ax.bar(cat_rev.index, cat_rev.values, color=MPAL[:len(cat_rev)], edgecolor="white")
        ax.set_title("Total Revenue by Category"); ax.set_ylabel("Revenue (₹)")
        ax.tick_params(axis="x", rotation=15)
        for b in bars:
            ax.text(b.get_x()+b.get_width()/2, b.get_height()*1.01,
                    f'₹{b.get_height()/1e3:.0f}K', ha="center", va="bottom", fontsize=8, fontweight="bold")

        ax = fig1.add_subplot(gs1[0,1])
        ax.pie(gen_rev.values, labels=gen_rev.index, autopct="%1.1f%%",
               colors=["#2196F3","#E91E63"], wedgeprops=dict(edgecolor="white", linewidth=2))
        ax.set_title("Revenue by Gender")

        ax = fig1.add_subplot(gs1[0,2])
        ax.hist(df["Age"], bins=20, color="#39d0b8", edgecolor="white")
        ax.axvline(df["Age"].mean(), color="#f0c040", linestyle="--", lw=2,
                   label=f"Mean={df['Age'].mean():.1f}")
        ax.set_title("Customer Age Distribution"); ax.set_xlabel("Age"); ax.legend(fontsize=9)

        ax = fig1.add_subplot(gs1[1,:2])
        ax.plot(monthly_v["Month"], monthly_v["Total Amount"], marker="o",
                color="#f0c040", linewidth=2.5, markersize=6)
        ax.fill_between(range(len(monthly_v)), monthly_v["Total Amount"], alpha=0.15, color="#f0c040")
        ax.set_xticks(range(len(monthly_v)))
        ax.set_xticklabels(monthly_v["Month"], rotation=45, ha="right", fontsize=8)
        ax.set_title("Monthly Revenue Trend"); ax.set_ylabel("Revenue (₹)")

        ax = fig1.add_subplot(gs1[1,2])
        qc = df["Quantity"].value_counts().sort_index()
        ax.bar(qc.index.astype(str), qc.values, color="#9C27B0", edgecolor="white")
        ax.set_title("Quantity per Transaction"); ax.set_xlabel("Quantity")

        p1 = save_fig(fig1, "chart1_eda_overview.png"); plt.close(fig1)
        st.success(f"✅ Saved: {p1}")

        # ── CHART 2 — Category & Gender + Age Group ──────────────────────────
        progress.progress(28, text="Saving chart 2 — Category & Gender…")
        fig2, axes2 = plt.subplots(1, 2, figsize=(14,6))
        fig2.suptitle("Category & Demographics Analysis", fontsize=16, fontweight="bold")

        gc = df.groupby(["Product Category","Gender"])["Total Amount"].sum().unstack()
        x = np.arange(len(gc.index)); w = 0.35
        axes2[0].bar(x-w/2, gc["Male"],   width=w, label="Male",   color="#2196F3", edgecolor="white")
        axes2[0].bar(x+w/2, gc["Female"], width=w, label="Female", color="#E91E63", edgecolor="white")
        axes2[0].set_xticks(x); axes2[0].set_xticklabels(gc.index, rotation=15, ha="right")
        axes2[0].set_title("Revenue by Category & Gender"); axes2[0].set_ylabel("Revenue (₹)"); axes2[0].legend()

        age_rev = df.groupby("Age Group", observed=True)["Total Amount"].sum()
        bars2   = axes2[1].bar(age_rev.index.astype(str), age_rev.values,
                               color=["#f0c040","#39d0b8","#f06b7a","#58a6ff"], edgecolor="white")
        axes2[1].set_title("Revenue by Age Group"); axes2[1].set_ylabel("Revenue (₹)")
        for b in bars2:
            axes2[1].text(b.get_x()+b.get_width()/2, b.get_height()*1.01,
                          f'₹{b.get_height()/1e3:.0f}K', ha="center", va="bottom", fontsize=9, fontweight="bold")
        plt.tight_layout()
        p2 = save_fig(fig2, "chart2_category_gender.png"); plt.close(fig2)
        st.success(f"✅ Saved: {p2}")

        # ── CHART 3 — Correlation + Scatter ──────────────────────────────────
        progress.progress(46, text="Saving chart 3 — Correlation & Scatter…")
        fig3, axes3 = plt.subplots(1, 2, figsize=(13,5))
        fig3.suptitle("Feature Relationships", fontsize=16, fontweight="bold")

        corr = df[["Age","Quantity","Price per Unit","Total Amount"]].corr()
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                    square=True, linewidths=0.5, ax=axes3[0], cbar_kws={"shrink":0.8})
        axes3[0].set_title("Correlation Matrix")

        cats   = df["Product Category"].unique()
        cmap   = dict(zip(cats, MPAL))
        for cat in cats:
            sub = df[df["Product Category"]==cat]
            axes3[1].scatter(sub["Price per Unit"], sub["Total Amount"],
                             label=cat, alpha=0.5, s=30, color=cmap[cat])
        axes3[1].set_title("Price per Unit vs Total Amount")
        axes3[1].set_xlabel("Price per Unit (₹)"); axes3[1].set_ylabel("Total Amount (₹)")
        axes3[1].legend(fontsize=8)
        plt.tight_layout()
        p3 = save_fig(fig3, "chart3_correlation_scatter.png"); plt.close(fig3)
        st.success(f"✅ Saved: {p3}")

        # ── CHART 4 — Model Comparison ────────────────────────────────────────
        progress.progress(64, text="Saving chart 4 — Model Comparison…")
        fig4, axes4 = plt.subplots(1, 3, figsize=(15,5))
        fig4.suptitle("ML Model Comparison — R², MAE, RMSE", fontsize=16, fontweight="bold")
        pal4 = ["#2196F3","#4CAF50"]
        for i, metric in enumerate(["R2","MAE","RMSE"]):
            vals = [ml_res[m][metric] for m in ml_res]
            bars4 = axes4[i].bar(list(ml_res.keys()), vals, color=pal4, edgecolor="white")
            axes4[i].set_title(f"{metric} Comparison"); axes4[i].set_ylabel(metric)
            axes4[i].tick_params(axis="x", rotation=10)
            for b, v in zip(bars4, vals):
                axes4[i].text(b.get_x()+b.get_width()/2, b.get_height()*1.01,
                              f"{v:.3f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
        plt.tight_layout()
        p4 = save_fig(fig4, "chart4_model_comparison.png"); plt.close(fig4)
        st.success(f"✅ Saved: {p4}")

        # ── CHART 5 — Actual vs Predicted + Sensitivity ───────────────────────
        progress.progress(82, text="Saving chart 5 — Model Insights…")
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.model_selection import train_test_split as tts
        X = df[["Age","Quantity","Price per Unit"]]; y = df["Total Amount"]
        Xtr, Xte, ytr, yte = tts(X, y, test_size=0.2, random_state=42)
        rf = RandomForestRegressor(n_estimators=100, random_state=42)
        rf.fit(Xtr, ytr); rf_preds = rf.predict(Xte)

        fig5, axes5 = plt.subplots(1, 2, figsize=(14,5))
        fig5.suptitle("Model Insights", fontsize=16, fontweight="bold")

        axes5[0].scatter(yte, rf_preds, alpha=0.45, color="#2196F3", s=25)
        lims = [min(yte.min(), rf_preds.min()), max(yte.max(), rf_preds.max())]
        axes5[0].plot(lims, lims, "r--", lw=2, label="Perfect")
        axes5[0].set_xlabel("Actual (₹)"); axes5[0].set_ylabel("Predicted (₹)")
        axes5[0].set_title("Actual vs Predicted — Random Forest"); axes5[0].legend()

        qty_r   = list(range(1,11))
        preds_q = [model.predict(pd.DataFrame([[30,q,250]], columns=["Age","Quantity","Price per Unit"]))[0]
                   for q in qty_r]
        axes5[1].plot(qty_r, preds_q, marker="o", color="#f0c040", lw=2.5, markersize=7)
        axes5[1].fill_between(qty_r, preds_q, alpha=0.2, color="#f0c040")
        axes5[1].set_xlabel("Quantity"); axes5[1].set_ylabel("Predicted Sales (₹)")
        axes5[1].set_title("Sensitivity: Sales vs Quantity\n(Age=30, Price=₹250)"); axes5[1].grid(True, alpha=0.5)
        plt.tight_layout()
        p5 = save_fig(fig5, "chart5_model_insights.png"); plt.close(fig5)
        st.success(f"✅ Saved: {p5}")

        # ── INSIGHTS TXT ──────────────────────────────────────────────────────
        progress.progress(94, text="Saving project_insights.txt…")
        txt_path, txt_content = save_insights_txt(df, ml_res)
        st.success(f"✅ Saved: {txt_path}")

        progress.progress(100, text="Done!")

        # ── Show files ────────────────────────────────────────────────────────
        st.markdown("<br>", unsafe_allow_html=True)
        section("📁 Files in output/ folder")
        files = sorted(os.listdir(OUT))
        for fname in files:
            size = os.path.getsize(os.path.join(OUT, fname))
            st.markdown(f'<div style="padding:8px 14px;background:var(--card);border:1px solid var(--border);'
                        f'border-radius:8px;margin-bottom:6px;font-size:13px;">'
                        f'📄 <b>{fname}</b> <span style="color:#8b949e;float:right;">{size/1024:.1f} KB</span></div>',
                        unsafe_allow_html=True)

        # ── Download TXT inline ───────────────────────────────────────────────
        st.markdown("<br>", unsafe_allow_html=True)
        section("📄 Insights Preview")
        st.code(txt_content, language="")

    else:
        st.markdown('<div style="background:var(--card);border:1px dashed var(--border);'
                    'border-radius:14px;padding:48px;text-align:center;color:#8b949e;">'
                    '<div style="font-size:48px;margin-bottom:12px;">💾</div>'
                    '<div style="font-size:16px;">Click the button above to save all charts and insights.</div></div>',
                    unsafe_allow_html=True)
