# ============================================================
# PHASE 4 — MLOps Monitoring Dashboard (Streamlit Cloud version)
# Reads from live Render API instead of local SQLite
# ============================================================
# Install: pip install streamlit plotly requests
# Run locally: streamlit run dashboard.py
# Deploy: push to GitHub, connect to Streamlit Cloud

import streamlit as st
import pandas as pd
import plotly.express as px
import requests
from datetime import datetime, timedelta
import time

# ── PAGE CONFIG ──────────────────────────────────────────────
st.set_page_config(
    page_title="Fraud Detection — MLOps Dashboard",
    page_icon="🛡️",
    layout="wide"
)

# ── CONSTANTS ────────────────────────────────────────────────
API_BASE = "https://fraud-detection-api-kq0k.onrender.com"
TRAINING_FRAUD_RATE = 0.0017
DRIFT_THRESHOLD = 0.05


# ── DATA LOADING ─────────────────────────────────────────────
@st.cache_data(ttl=30)
def load_predictions():
    """Fetch predictions from the live Render API."""
    try:
        response = requests.get(f"{API_BASE}/predictions?limit=200", timeout=10)
        response.raise_for_status()
        data = response.json()

        if not data["predictions"]:
            return pd.DataFrame()

        df = pd.DataFrame(data["predictions"])
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df['is_fraud'] = df['prediction'] == 'fraud'
        return df

    except requests.exceptions.Timeout:
        st.warning("API is waking up (Render free tier sleeps after inactivity). Retry in 30 seconds.")
        return pd.DataFrame()
    except Exception as e:
        st.error(f"Could not reach API: {e}")
        return pd.DataFrame()


# ── SIDEBAR ──────────────────────────────────────────────────
st.sidebar.title("Controls")

auto_refresh = st.sidebar.toggle("Auto-refresh (30s)", value=False)
if auto_refresh:
    time.sleep(30)
    st.rerun()

st.sidebar.markdown("---")
st.sidebar.markdown("**Live API**")
st.sidebar.code(API_BASE)

st.sidebar.markdown("---")
st.sidebar.markdown("**Model Info**")
st.sidebar.markdown("""
- **Algorithm:** XGBoost
- **Dataset:** Credit Card Fraud (Kaggle)
- **Training AUC-ROC:** 0.983
- **Recall:** 85%
- **Precision:** 79%
- **Baseline fraud rate:** 0.17%
""")


# ── HEADER ───────────────────────────────────────────────────
st.title("🛡️ Fraud Detection — MLOps Dashboard")
st.caption(
    f"Live monitoring · XGBoost · "
    f"Deployed on Render · "
    f"Baseline fraud rate: {TRAINING_FRAUD_RATE*100:.2f}%"
)

# ── LOAD DATA ────────────────────────────────────────────────
df = load_predictions()

if df.empty:
    st.info(
        "No predictions logged yet — or the API is still waking up. "
        "Send a few requests at the link below, then refresh this page."
    )
    st.markdown(f"[Send test predictions → {API_BASE}/docs]({API_BASE}/docs)")
    st.stop()


# ── METRIC CARDS ─────────────────────────────────────────────
total = len(df)
fraud_count = int(df['is_fraud'].sum())
fraud_rate = fraud_count / total if total > 0 else 0
avg_latency = df['latency_ms'].mean()
avg_confidence = df['confidence'].mean()
drift_detected = fraud_rate > DRIFT_THRESHOLD
drift_delta = fraud_rate - TRAINING_FRAUD_RATE
last_hour = len(df[df['timestamp'] > datetime.utcnow() - timedelta(hours=1)])

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Total Predictions", f"{total:,}", delta=f"+{last_hour} last hour")
with col2:
    st.metric(
        "Fraud Rate",
        f"{fraud_rate*100:.2f}%",
        delta=f"{drift_delta*100:+.2f}% vs baseline",
        delta_color="inverse"
    )
with col3:
    st.metric("Avg Latency", f"{avg_latency:.1f}ms", help="Target: under 100ms")
with col4:
    st.metric("Avg Confidence", f"{avg_confidence*100:.1f}%")

# Drift alert
if drift_detected:
    st.error(
        f"⚠️ DRIFT ALERT: Live fraud rate ({fraud_rate*100:.2f}%) significantly exceeds "
        f"training baseline ({TRAINING_FRAUD_RATE*100:.2f}%). "
        f"Model may need retraining or fraud patterns may have changed."
    )
else:
    st.success(
        f"✓ Model stable. Fraud rate ({fraud_rate*100:.2f}%) within expected range "
        f"of training baseline ({TRAINING_FRAUD_RATE*100:.2f}%)."
    )

st.markdown("---")


# ── CHARTS ROW 1 ─────────────────────────────────────────────
col_left, col_right = st.columns(2)

with col_left:
    st.subheader("Prediction Distribution")
    dist = df['prediction'].value_counts().reset_index()
    dist.columns = ['prediction', 'count']
    fig_pie = px.pie(
        dist, values='count', names='prediction', color='prediction',
        color_discrete_map={'fraud': '#E24B4A', 'not_fraud': '#1D9E75'},
        hole=0.4
    )
    fig_pie.update_layout(margin=dict(t=20, b=20, l=20, r=20))
    st.plotly_chart(fig_pie, use_container_width=True)

with col_right:
    st.subheader("Latency Distribution")
    fig_lat = px.histogram(
        df, x='latency_ms', nbins=30,
        color_discrete_sequence=['#378ADD'],
        labels={'latency_ms': 'Latency (ms)'}
    )
    fig_lat.add_vline(x=100, line_dash="dash", line_color="red", annotation_text="100ms target")
    fig_lat.update_layout(margin=dict(t=20, b=20, l=20, r=20))
    st.plotly_chart(fig_lat, use_container_width=True)


# ── CONFIDENCE DISTRIBUTION ──────────────────────────────────
st.subheader("Confidence Score Distribution")
fig_conf = px.histogram(
    df, x='confidence', nbins=20,
    color='prediction',
    color_discrete_map={'fraud': '#E24B4A', 'not_fraud': '#1D9E75'},
    barmode='overlay', opacity=0.7,
    labels={'confidence': 'Fraud Probability Score'}
)
fig_conf.add_vline(x=0.5, line_dash="dash", line_color="gray", annotation_text="Decision threshold (0.5)")
fig_conf.update_layout(margin=dict(t=20, b=20, l=20, r=20))
st.plotly_chart(fig_conf, use_container_width=True)


# ── AMOUNT ANALYSIS ──────────────────────────────────────────
st.subheader("Transaction Amount — Fraud vs Legitimate")
fig_box = px.box(
    df, x='prediction', y='amount', color='prediction',
    color_discrete_map={'fraud': '#E24B4A', 'not_fraud': '#1D9E75'},
    labels={'prediction': 'Prediction', 'amount': 'Amount (€)'}
)
fig_box.update_layout(margin=dict(t=20, b=20, l=20, r=20), showlegend=False)
st.plotly_chart(fig_box, use_container_width=True)


# ── RECENT PREDICTIONS TABLE ─────────────────────────────────
st.subheader("Recent Predictions")
st.caption("Last 20 predictions")

display_df = df.head(20)[['timestamp', 'amount', 'prediction', 'confidence', 'latency_ms']].copy()
display_df['timestamp'] = display_df['timestamp'].dt.strftime('%Y-%m-%d %H:%M:%S')
display_df['amount'] = display_df['amount'].apply(lambda x: f"€{x:.2f}")
display_df['confidence'] = display_df['confidence'].apply(lambda x: f"{x*100:.1f}%")
display_df['latency_ms'] = display_df['latency_ms'].apply(lambda x: f"{x:.1f}ms")
display_df.columns = ['Time', 'Amount', 'Prediction', 'Confidence', 'Latency']

def colour_prediction(val):
    if val == 'fraud':
        return 'background-color: #FCEBEB; color: #A32D2D'
    return 'background-color: #EAF3DE; color: #3B6D11'

st.dataframe(
    display_df.style.map(colour_prediction, subset=['Prediction']),
    use_container_width=True,
    hide_index=True
)


# ── FOOTER ───────────────────────────────────────────────────
st.markdown("---")
st.caption(
    f"Last updated: {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')} UTC · "
    f"Data source: {API_BASE}/predictions · "
    f"Refresh page or enable auto-refresh to update"
)