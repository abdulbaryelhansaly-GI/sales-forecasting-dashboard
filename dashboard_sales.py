"""
📈 Dashboard — Prévision des Ventes
Sales Forecasting avec Prophet
"""

import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import streamlit as st
from prophet import Prophet

# ─────────────────────────────────────────────
# CONFIG PAGE
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Sales Forecasting Dashboard",
    page_icon="📈",
    layout="wide"
)

# ─────────────────────────────────────────────
# KAGGLE CREDENTIALS
# ─────────────────────────────────────────────
os.environ["KAGGLE_USERNAME"] = st.secrets["KAGGLE_USERNAME"]
os.environ["KAGGLE_KEY"]      = st.secrets["KAGGLE_KEY"]

# ─────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    .block-container { padding-top: 1.5rem; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.title("📈 Sales Forecasting Dashboard")
st.markdown("**Prévision des ventes** avec Prophet | Dataset Superstore 2015-2018")
st.markdown("---")

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
st.sidebar.title("⚙️ Paramètres")

forecast_days = st.sidebar.slider(
    "📅 Jours à prévoir",
    min_value=30, max_value=365, value=90, step=30
)

category = st.sidebar.selectbox(
    "📦 Catégorie",
    ["Toutes", "Furniture", "Office Supplies", "Technology"]
)

seasonality_mode = st.sidebar.radio(
    "📊 Mode saisonnalité",
    ["multiplicative", "additive"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("**👨‍💻 Projet par :** Abdo")
st.sidebar.markdown("**🤖 Algorithme :** Prophet (Facebook)")
st.sidebar.markdown("**📅 Dataset :** Superstore Sales")

# ─────────────────────────────────────────────
# CHARGER LES DONNÉES
# ─────────────────────────────────────────────
@st.cache_data
def load_data():
    import kagglehub
    path = kagglehub.dataset_download("rohitsahoo/sales-forecasting")
    csv_path = os.path.join(path, "train.csv")
    df = pd.read_csv(csv_path)
    df["Order Date"] = pd.to_datetime(df["Order Date"], dayfirst=True)
    return df

@st.cache_data
def prepare_series(df, cat):
    if cat != "Toutes":
        df = df[df["Category"] == cat]
    daily = df.groupby("Order Date")["Sales"].sum().reset_index()
    daily.columns = ["ds", "y"]
    daily = daily.sort_values("ds").reset_index(drop=True)
    return daily

@st.cache_data
def run_prophet(daily, days, mode):
    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
        seasonality_mode=mode
    )
    model.fit(daily)
    future   = model.make_future_dataframe(periods=days, freq="D")
    forecast = model.predict(future)
    return forecast, model

# ─────────────────────────────────────────────
# CHARGEMENT
# ─────────────────────────────────────────────
with st.spinner("📥 Chargement des données..."):
    df = load_data()

with st.spinner("🤖 Entraînement Prophet..."):
    daily   = prepare_series(df, category)
    forecast, model = run_prophet(daily, forecast_days, seasonality_mode)

future_only = forecast[forecast["ds"] > daily["ds"].max()].copy()

# ─────────────────────────────────────────────
# KPI CARDS
# ─────────────────────────────────────────────
total_sales    = df["Sales"].sum() if category == "Toutes" else df[df["Category"]==category]["Sales"].sum()
avg_daily      = daily["y"].mean()
forecast_avg   = future_only["yhat"].mean()
forecast_peak  = future_only["yhat"].max()
growth         = ((forecast_avg - avg_daily) / avg_daily) * 100

col1, col2, col3, col4 = st.columns(4)
col1.metric("💰 Ventes totales", f"${total_sales:,.0f}")
col2.metric("📊 Moyenne journalière", f"${avg_daily:,.0f}")
col3.metric("🔮 Prévision moyenne", f"${forecast_avg:,.0f}", f"{growth:+.1f}%")
col4.metric("🚀 Pic prévu", f"${forecast_peak:,.0f}")

st.markdown("---")

# ─────────────────────────────────────────────
# GRAPHIQUE 1 : PRÉVISION COMPLÈTE
# ─────────────────────────────────────────────
st.subheader("📈 Prévision des ventes")

fig1 = go.Figure()
fig1.add_trace(go.Scatter(
    x=daily["ds"], y=daily["y"],
    mode="lines", name="Ventes réelles",
    line=dict(color="#378ADD", width=1.2), opacity=0.8
))
fig1.add_trace(go.Scatter(
    x=forecast["ds"], y=forecast["yhat"],
    mode="lines", name="Prédiction",
    line=dict(color="#D85A30", width=1.5)
))
fig1.add_trace(go.Scatter(
    x=forecast["ds"].tolist() + forecast["ds"].tolist()[::-1],
    y=forecast["yhat_upper"].tolist() + forecast["yhat_lower"].tolist()[::-1],
    fill="toself", fillcolor="rgba(216,90,48,0.15)",
    line=dict(color="rgba(255,255,255,0)"),
    name="Intervalle de confiance"
))
fig1.add_shape(
    type="line",
    x0=str(daily["ds"].max()),
    x1=str(daily["ds"].max()),
    y0=0, y1=1,
    yref="paper",
    line=dict(color="white", dash="dash", width=1.5)
)
fig1.add_annotation(
    x=str(daily["ds"].max()),
    y=1, yref="paper",
    text="Début prévision",
    showarrow=False,
    font=dict(color="white")
)
fig1.update_layout(
    template="plotly_dark", height=400,
    xaxis_title="Date", yaxis_title="Ventes ($)",
    legend=dict(orientation="h", y=1.1)
)
st.plotly_chart(fig1, use_container_width=True)

# ─────────────────────────────────────────────
# GRAPHIQUE 2 : ZOOM FUTUR
# ─────────────────────────────────────────────
st.subheader(f"🔮 Prévision — {forecast_days} prochains jours")

fig2 = go.Figure()
fig2.add_trace(go.Scatter(
    x=future_only["ds"], y=future_only["yhat"],
    mode="lines", name="Prévision",
    line=dict(color="#1D9E75", width=2)
))
fig2.add_trace(go.Scatter(
    x=future_only["ds"].tolist() + future_only["ds"].tolist()[::-1],
    y=future_only["yhat_upper"].tolist() + future_only["yhat_lower"].tolist()[::-1],
    fill="toself", fillcolor="rgba(29,158,117,0.2)",
    line=dict(color="rgba(255,255,255,0)"),
    name="Intervalle de confiance"
))
fig2.update_layout(
    template="plotly_dark", height=350,
    xaxis_title="Date", yaxis_title="Ventes ($)"
)
st.plotly_chart(fig2, use_container_width=True)

# ─────────────────────────────────────────────
# GRAPHIQUE 3 : VENTES PAR CATÉGORIE
# ─────────────────────────────────────────────
st.subheader("📦 Ventes mensuelles par catégorie")

cat_sales = df.groupby([pd.Grouper(key="Order Date", freq="ME"), "Category"])["Sales"].sum().reset_index()

fig3 = px.line(
    cat_sales, x="Order Date", y="Sales", color="Category",
    color_discrete_map={
        "Furniture": "#378ADD",
        "Office Supplies": "#1D9E75",
        "Technology": "#D85A30"
    },
    template="plotly_dark"
)
fig3.update_layout(height=350, xaxis_title="Date", yaxis_title="Ventes ($)")
st.plotly_chart(fig3, use_container_width=True)

# ─────────────────────────────────────────────
# GRAPHIQUE 4 : SAISONNALITÉ
# ─────────────────────────────────────────────
col_l, col_r = st.columns(2)

with col_l:
    st.subheader("📅 Saisonnalité hebdomadaire")
    days_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
    days_fr    = ["Lundi","Mardi","Mercredi","Jeudi","Vendredi","Samedi","Dimanche"]
    weekly = forecast.groupby(forecast["ds"].dt.day_name())["weekly"].mean()
    weekly = weekly.reindex(days_order)
    fig4 = go.Figure(go.Bar(
        x=days_fr, y=weekly.values,
        marker_color=["#D85A30" if v == weekly.max() else "#378ADD" for v in weekly.values]
    ))
    fig4.update_layout(template="plotly_dark", height=300,
                       yaxis_title="Effet saisonnalité")
    st.plotly_chart(fig4, use_container_width=True)

with col_r:
    st.subheader("📆 Saisonnalité annuelle")
    months_fr = ["Jan","Fév","Mar","Avr","Mai","Jun","Jul","Aoû","Sep","Oct","Nov","Déc"]
    yearly = forecast.groupby(forecast["ds"].dt.month)["yearly"].mean()
    fig5 = go.Figure(go.Bar(
        x=months_fr, y=yearly.values,
        marker_color=["#D85A30" if v == yearly.max() else "#1D9E75" for v in yearly.values]
    ))
    fig5.update_layout(template="plotly_dark", height=300,
                       yaxis_title="Effet saisonnalité")
    st.plotly_chart(fig5, use_container_width=True)

# ─────────────────────────────────────────────
# TABLEAU PRÉVISIONS
# ─────────────────────────────────────────────
st.subheader("📋 Prévisions détaillées")

table = future_only[["ds", "yhat", "yhat_lower", "yhat_upper"]].copy()
table.columns = ["Date", "Prévision ($)", "Min ($)", "Max ($)"]
table["Prévision ($)"] = table["Prévision ($)"].round(2)
table["Min ($)"]       = table["Min ($)"].round(2)
table["Max ($)"]       = table["Max ($)"].round(2)

st.dataframe(
    table.style.background_gradient(subset=["Prévision ($)"], cmap="Greens"),
    use_container_width=True, height=300
)

# ─────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────
st.markdown("---")
st.markdown("**📈 Sales Forecasting Dashboard** | Prophet (Facebook) | Superstore Dataset | ENSA Kénitra — Génie Industriel")
