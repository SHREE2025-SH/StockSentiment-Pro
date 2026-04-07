"""
HuggingFace Spaces entry point.

This file IS the Streamlit dashboard for HF Spaces deployment.
It connects to the FastAPI backend (same container via localhost)
and displays live composite signals for all tracked tickers.

For local development: streamlit run app.py
For HF Spaces: this file is auto-detected as app_file in README.md
"""
import os
import time
from datetime import datetime

import plotly.graph_objects as go
import requests
import streamlit as st

# ── Config ────────────────────────────────────────────────────────────────────

API_URL = os.getenv("API_URL", "http://localhost:7860")
TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "TSLA", "META"]
REFRESH_INTERVAL = 30  # seconds

BULLISH_COLOR = "#00ff88"
BEARISH_COLOR = "#ff4444"
NEUTRAL_COLOR = "#888888"
BG_COLOR = "#0e1117"

st.set_page_config(
    page_title="StockSentiment-Pro",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────

st.markdown("""
<style>
    .main { background-color: #0e1117; }
    .metric-card {
        background: #1a1d23;
        border: 1px solid #2d3748;
        border-radius: 10px;
        padding: 20px;
        text-align: center;
    }
    .score-bullish { color: #00ff88; font-size: 2.5rem; font-weight: bold; }
    .score-bearish { color: #ff4444; font-size: 2.5rem; font-weight: bold; }
    .score-neutral  { color: #888888; font-size: 2.5rem; font-weight: bold; }
    .badge-bullish { background:#003d1f; color:#00ff88; padding:4px 14px;
                     border-radius:20px; font-weight:bold; font-size:1rem; }
    .badge-bearish { background:#3d0000; color:#ff4444; padding:4px 14px;
                     border-radius:20px; font-weight:bold; font-size:1rem; }
    .badge-neutral { background:#1a1a1a; color:#888888; padding:4px 14px;
                     border-radius:20px; font-weight:bold; font-size:1rem; }
    .alert-box { background:#3d0000; border:1px solid #ff4444;
                 border-radius:8px; padding:10px; color:#ff4444;
                 font-weight:bold; text-align:center; }
    .stMetric label { color: #888 !important; }
</style>
""", unsafe_allow_html=True)


# ── API helpers ───────────────────────────────────────────────────────────────

@st.cache_data(ttl=REFRESH_INTERVAL)
def fetch_signal(ticker: str) -> dict | None:
    try:
        r = requests.get(f"{API_URL}/signal/{ticker}", timeout=5)
        return r.json() if r.status_code == 200 else None
    except Exception:
        return None


@st.cache_data(ttl=REFRESH_INTERVAL)
def fetch_history(ticker: str, hours: int = 24) -> list:
    try:
        r = requests.get(
            f"{API_URL}/signal/{ticker}/history",
            params={"hours": hours, "limit": 200},
            timeout=5,
        )
        if r.status_code == 200:
            return r.json().get("records", [])
        return []
    except Exception:
        return []


@st.cache_data(ttl=60)
def fetch_health() -> dict:
    try:
        r = requests.get(f"{API_URL}/health", timeout=3)
        return r.json() if r.status_code == 200 else {}
    except Exception:
        return {}


def direction_color(direction: str) -> str:
    return {"bullish": BULLISH_COLOR, "bearish": BEARISH_COLOR}.get(direction, NEUTRAL_COLOR)


def score_class(score: float) -> str:
    if score > 0.15:
        return "score-bullish"
    elif score < -0.15:
        return "score-bearish"
    return "score-neutral"


def badge_class(direction: str) -> str:
    return f"badge-{direction}" if direction in ("bullish", "bearish") else "badge-neutral"


def direction_emoji(direction: str) -> str:
    return {"bullish": "🟢", "bearish": "🔴", "neutral": "⚪"}.get(direction, "⚪")


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 📈 StockSentiment-Pro")
    st.markdown("---")

    selected_ticker = st.selectbox("Primary Ticker", TICKERS, index=0)
    time_range = st.selectbox("Time Range", ["1h", "6h", "24h", "7d"], index=2)
    hours_map = {"1h": 1, "6h": 6, "24h": 24, "7d": 168}
    hours = hours_map[time_range]

    auto_refresh = st.toggle("Auto Refresh (30s)", value=True)

    st.markdown("---")

    # Health status
    health = fetch_health()
    if health:
        status = health.get("status", "unknown")
        color = "#00ff88" if status == "healthy" else "#ff9900"
        st.markdown(f"**API Status:** <span style='color:{color}'>● {status.upper()}</span>",
                    unsafe_allow_html=True)
        services = health.get("services", {})
        for svc, ok in services.items():
            icon = "✅" if ok else "❌"
            st.markdown(f"{icon} {svc}")
        uptime = health.get("uptime_seconds", 0)
        st.caption(f"Uptime: {int(uptime//3600)}h {int((uptime%3600)//60)}m")
    else:
        st.markdown("**API Status:** <span style='color:#ff4444'>● OFFLINE</span>",
                    unsafe_allow_html=True)
        st.caption("Start the pipeline to see live data")

    st.markdown("---")
    st.caption(f"Last refresh: {datetime.now().strftime('%H:%M:%S')}")
    st.caption("Built by Spandan Das")


# ── Main content ──────────────────────────────────────────────────────────────

st.markdown(f"# 📊 {selected_ticker} — Live Sentiment Signal")

signal = fetch_signal(selected_ticker)

if signal is None:
    st.info(
        "⏳ **Pipeline not started yet.**\n\n"
        "The data pipeline needs to run first to generate signals. "
        "Start Docker Compose locally or wait for the HF Space to initialise.",
        icon="ℹ️"
    )
    st.stop()

# ── Metric cards ──────────────────────────────────────────────────────────────

score = float(signal.get("composite_score", 0))
direction = signal.get("direction", "neutral")
ci_low = float(signal.get("confidence_lower", 0))
ci_high = float(signal.get("confidence_upper", 0))
is_anomaly = signal.get("is_anomaly", False)
finbert_s = float(signal.get("finbert_score", 0))
lstm_d = float(signal.get("lstm_delta", 0))
xgb_p = float(signal.get("xgb_probability", 0))
w_fb = float(signal.get("attention_weight_finbert", 0.45))
w_lstm = float(signal.get("attention_weight_lstm", 0.35))
w_xgb = float(signal.get("attention_weight_xgb", 0.20))
anomaly_score = float(signal.get("anomaly_score", 0))

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown(f"""
    <div class="metric-card">
        <div style="color:#888;font-size:0.85rem;margin-bottom:8px">COMPOSITE SCORE</div>
        <div class="{score_class(score)}">{score:+.3f}</div>
        <div style="color:#555;font-size:0.75rem">range: [-1.0, +1.0]</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    emoji = direction_emoji(direction)
    st.markdown(f"""
    <div class="metric-card">
        <div style="color:#888;font-size:0.85rem;margin-bottom:8px">DIRECTION</div>
        <div style="font-size:2rem;margin:8px 0">{emoji}</div>
        <span class="{badge_class(direction)}">{direction.upper()}</span>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class="metric-card">
        <div style="color:#888;font-size:0.85rem;margin-bottom:8px">CONFIDENCE BAND</div>
        <div style="color:#fff;font-size:1.4rem;font-weight:bold">{ci_low:+.3f} → {ci_high:+.3f}</div>
        <div style="color:#555;font-size:0.75rem">95% CI</div>
    </div>
    """, unsafe_allow_html=True)

with col4:
    if is_anomaly:
        st.markdown(f"""
        <div class="metric-card">
            <div style="color:#888;font-size:0.85rem;margin-bottom:8px">ANOMALY</div>
            <div class="alert-box">⚠️ DETECTED<br>score: {anomaly_score:.2f}</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="metric-card">
            <div style="color:#888;font-size:0.85rem;margin-bottom:8px">ANOMALY</div>
            <div style="color:#00ff88;font-size:1.6rem">✓ Normal</div>
            <div style="color:#555;font-size:0.75rem">score: {anomaly_score:.2f}</div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Main chart ────────────────────────────────────────────────────────────────

st.markdown("### Composite Score — Historical")
history = fetch_history(selected_ticker, hours=hours)

if history:
    timestamps = [r.get("timestamp", "") for r in history]
    scores = [float(r.get("composite_score", 0)) for r in history]
    directions_hist = [r.get("direction", "neutral") for r in history]

    fig = go.Figure()

    # Bullish zone
    fig.add_hrect(y0=0.15, y1=1.0, fillcolor="#003d1f", opacity=0.15, line_width=0)
    # Bearish zone
    fig.add_hrect(y0=-1.0, y1=-0.15, fillcolor="#3d0000", opacity=0.15, line_width=0)
    # Neutral zero line
    fig.add_hline(y=0, line_dash="dash", line_color="#444", line_width=1)
    fig.add_hline(y=0.15, line_dash="dot", line_color="#003d1f", line_width=1)
    fig.add_hline(y=-0.15, line_dash="dot", line_color="#3d0000", line_width=1)

    # Confidence band if available
    ci_lows = [float(r.get("confidence_lower", score - 0.05)) for r, score in zip(history, scores)]
    ci_highs = [float(r.get("confidence_upper", score + 0.05)) for r, score in zip(history, scores)]

    fig.add_trace(go.Scatter(
        x=timestamps + timestamps[::-1],
        y=ci_highs + ci_lows[::-1],
        fill="toself",
        fillcolor="rgba(100,100,255,0.1)",
        line=dict(color="rgba(0,0,0,0)"),
        name="95% CI",
        showlegend=True,
    ))

    # Score line — color by direction
    colors = [direction_color(d) for d in directions_hist]
    fig.add_trace(go.Scatter(
        x=timestamps,
        y=scores,
        mode="lines+markers",
        line=dict(color="#4488ff", width=2),
        marker=dict(color=colors, size=6),
        name="Composite Score",
    ))

    fig.update_layout(
        paper_bgcolor=BG_COLOR,
        plot_bgcolor=BG_COLOR,
        font=dict(color="#ccc"),
        xaxis=dict(gridcolor="#1a1d23", showgrid=True),
        yaxis=dict(gridcolor="#1a1d23", showgrid=True, range=[-1.1, 1.1]),
        legend=dict(bgcolor="#1a1d23", bordercolor="#2d3748"),
        margin=dict(l=0, r=0, t=10, b=0),
        height=350,
    )
    st.plotly_chart(fig, use_container_width=True)
else:
    st.caption("No historical data yet — signals will appear after the first pipeline cycle.")

# ── Model weights ─────────────────────────────────────────────────────────────

col_left, col_right = st.columns([1, 1])

with col_left:
    st.markdown("### Model Attention Weights")
    fig_weights = go.Figure(go.Bar(
        x=[w_fb, w_lstm, w_xgb],
        y=["FinBERT", "Bi-LSTM", "XGBoost"],
        orientation="h",
        marker=dict(
            color=[
                f"rgba(0,255,136,{w_fb + 0.3})",
                f"rgba(68,136,255,{w_lstm + 0.3})",
                f"rgba(255,170,0,{w_xgb + 0.3})",
            ]
        ),
        text=[f"{w*100:.1f}%" for w in [w_fb, w_lstm, w_xgb]],
        textposition="outside",
    ))
    fig_weights.update_layout(
        paper_bgcolor=BG_COLOR,
        plot_bgcolor=BG_COLOR,
        font=dict(color="#ccc"),
        xaxis=dict(range=[0, 1], showgrid=False),
        yaxis=dict(showgrid=False),
        margin=dict(l=0, r=60, t=10, b=0),
        height=200,
    )
    st.plotly_chart(fig_weights, use_container_width=True)

with col_right:
    st.markdown("### Component Scores")
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        color = "#00ff88" if finbert_s > 0.1 else "#ff4444" if finbert_s < -0.1 else "#888"
        st.markdown(f"<div style='text-align:center'><div style='color:#888;font-size:0.8rem'>FinBERT</div>"
                    f"<div style='color:{color};font-size:1.6rem;font-weight:bold'>{finbert_s:+.3f}</div></div>",
                    unsafe_allow_html=True)
    with col_b:
        color = "#00ff88" if lstm_d > 0 else "#ff4444" if lstm_d < 0 else "#888"
        st.markdown(f"<div style='text-align:center'><div style='color:#888;font-size:0.8rem'>LSTM Δ</div>"
                    f"<div style='color:{color};font-size:1.6rem;font-weight:bold'>{lstm_d:+.3f}</div></div>",
                    unsafe_allow_html=True)
    with col_c:
        color = "#00ff88" if xgb_p > 0.5 else "#ff4444" if xgb_p < 0.4 else "#888"
        st.markdown(f"<div style='text-align:center'><div style='color:#888;font-size:0.8rem'>XGB Prob</div>"
                    f"<div style='color:{color};font-size:1.6rem;font-weight:bold'>{xgb_p:.3f}</div></div>",
                    unsafe_allow_html=True)

st.markdown("---")

# ── Multi-ticker table ────────────────────────────────────────────────────────

st.markdown("### All Tickers — Latest Signals")

table_rows = []
for ticker in TICKERS:
    sig = fetch_signal(ticker)
    if sig:
        d = sig.get("direction", "neutral")
        s = float(sig.get("composite_score", 0))
        a = sig.get("is_anomaly", False)
        ts = sig.get("timestamp", "")[:19].replace("T", " ")
        table_rows.append({
            "Ticker": ticker,
            "Score": f"{s:+.3f}",
            "Direction": f"{direction_emoji(d)} {d.upper()}",
            "Anomaly": "⚠️ YES" if a else "✓ No",
            "Updated": ts,
        })
    else:
        table_rows.append({
            "Ticker": ticker,
            "Score": "—",
            "Direction": "⚪ PENDING",
            "Anomaly": "—",
            "Updated": "—",
        })

if table_rows:
    import pandas as pd
    df = pd.DataFrame(table_rows)
    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Score": st.column_config.TextColumn("Score", width="small"),
            "Direction": st.column_config.TextColumn("Direction", width="medium"),
            "Anomaly": st.column_config.TextColumn("Anomaly", width="small"),
        }
    )

# ── Auto refresh ──────────────────────────────────────────────────────────────

if auto_refresh:
    time.sleep(REFRESH_INTERVAL)
    st.rerun()
