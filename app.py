"""
Fraud Detection Prediction App
Streamlit UI — powered by LightGBM + domain risk rules
"""

import os, sys, pickle, warnings
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import joblib

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.4rem; font-weight: 800;
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .sub-header { color: #6c757d; font-size: 1.05rem; margin-bottom: 1.5rem; }
    .card {
        background: white; border-radius: 14px; padding: 1.5rem;
        box-shadow: 0 2px 12px rgba(0,0,0,0.08); margin-bottom: 1rem;
    }
    .verdict-fraud {
        background: linear-gradient(135deg, #ff4b4b, #c62828);
        color: white; border-radius: 14px; padding: 1.8rem 2rem;
        text-align: center; font-size: 2rem; font-weight: 800;
        letter-spacing: 0.05em;
    }
    .verdict-legit {
        background: linear-gradient(135deg, #00c853, #1b5e20);
        color: white; border-radius: 14px; padding: 1.8rem 2rem;
        text-align: center; font-size: 2rem; font-weight: 800;
        letter-spacing: 0.05em;
    }
    .verdict-medium {
        background: linear-gradient(135deg, #ff9800, #e65100);
        color: white; border-radius: 14px; padding: 1.8rem 2rem;
        text-align: center; font-size: 2rem; font-weight: 800;
        letter-spacing: 0.05em;
    }
    .risk-tag {
        display: inline-block; padding: 0.3rem 0.8rem; border-radius: 20px;
        font-size: 0.82rem; font-weight: 600; margin: 0.2rem;
    }
    .risk-high   { background:#ffebee; color:#c62828; border:1px solid #ef9a9a; }
    .risk-medium { background:#fff3e0; color:#e65100; border:1px solid #ffcc80; }
    .risk-low    { background:#e8f5e9; color:#2e7d32; border:1px solid #a5d6a7; }
    .divider { height:1px; background:#f0f0f0; margin:1rem 0; }
</style>
""", unsafe_allow_html=True)

ARTIFACTS_DIR = os.path.join(os.path.dirname(__file__), "artifacts")


# ── Load / train model ────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Training model on first load (≈30 s)…")
def load_model():
    """Load saved artifacts or train from scratch if missing."""
    model_path = os.path.join(ARTIFACTS_DIR, "lgbm_model.pkl")
    if not os.path.exists(model_path):
        import subprocess
        subprocess.run([sys.executable, "train_model.py"], check=True)

    model    = joblib.load(os.path.join(ARTIFACTS_DIR, "lgbm_model.pkl"))
    scaler   = joblib.load(os.path.join(ARTIFACTS_DIR, "scaler.pkl"))
    with open(os.path.join(ARTIFACTS_DIR, "label_encoders.pkl"), "rb") as f:
        le_dict = pickle.load(f)
    with open(os.path.join(ARTIFACTS_DIR, "meta.pkl"), "rb") as f:
        meta = pickle.load(f)
    return model, scaler, le_dict, meta


model, scaler, le_dict, meta = load_model()
CAT_COLS = meta["cat_cols"]
NUM_COLS = meta["num_cols"]
ALL_COLS = meta["all_cols"]


# ── Feature prep ──────────────────────────────────────────────────────────────
def prepare_input(inputs: dict) -> np.ndarray:
    """Apply the same feature engineering + encoding + scaling as training."""
    hour       = inputs["hour"]
    is_night   = 1 if (hour >= 22 or hour <= 5) else 0
    amount_75  = meta["amount_75"]
    high_value = 1.0 if inputs["amount"] > amount_75 else 0.0
    risk_score = (
        inputs["prev_fraud"] * 0.4
        + inputs["txn_24h"] * 0.1
        + high_value * 0.5
    )

    row = {
        "Transaction_Amount":               inputs["amount"],
        "Time_of_Transaction":              float(hour),
        "Previous_Fraudulent_Transactions": inputs["prev_fraud"],
        "Account_Age":                      inputs["account_age"],
        "Number_of_Transactions_Last_24H":  inputs["txn_24h"],
        "Hour":                             float(hour),
        "Is_Night":                         float(is_night),
        "High_Value":                       high_value,
        "Risk_Score":                       risk_score,
        "Transaction_Type":                 inputs["txn_type"],
        "Device_Used":                      inputs["device"],
        "Location":                         inputs["location"],
        "Payment_Method":                   inputs["payment"],
    }
    df = pd.DataFrame([row])

    # Encode categoricals
    for col in CAT_COLS:
        le  = le_dict[col]
        val = str(df[col].iloc[0])
        if val not in le.classes_:
            val = le.classes_[0]
        df[col] = le.transform([val])

    X = scaler.transform(df[ALL_COLS])
    return X, row


# ── Domain-based risk rules ───────────────────────────────────────────────────
def evaluate_risk_rules(inputs: dict) -> list:
    """Returns list of (label, severity, score) tuples."""
    flags = []
    if inputs["prev_fraud"] >= 3:
        flags.append(("Multiple prior fraudulent transactions", "high", 35))
    elif inputs["prev_fraud"] >= 1:
        flags.append(("Previous fraudulent transaction on record", "medium", 15))

    if inputs["amount"] > 20000:
        flags.append(("Very high transaction amount (>$20,000)", "high", 25))
    elif inputs["amount"] > meta["amount_75"]:
        flags.append(("Transaction above 75th percentile amount", "medium", 10))

    if inputs["txn_24h"] >= 10:
        flags.append(("High transaction velocity (≥10 in 24 h)", "high", 20))
    elif inputs["txn_24h"] >= 5:
        flags.append(("Elevated transaction velocity (5–9 in 24 h)", "medium", 10))

    if inputs["device"] == "Unknown Device":
        flags.append(("Transaction from unknown device", "high", 20))

    if inputs["payment"] == "Invalid Method":
        flags.append(("Invalid payment method used", "high", 30))

    hour = inputs["hour"]
    if hour >= 0 and hour <= 4:
        flags.append(("Transaction at unusual hour (midnight–4 am)", "medium", 10))

    if inputs["account_age"] < 30:
        flags.append(("Very new account (< 30 days old)", "medium", 15))
    elif inputs["account_age"] < 90:
        flags.append(("New account (< 90 days old)", "low", 5))

    if inputs["txn_type"] == "Online Purchase" and inputs["amount"] > 5000:
        flags.append(("High-value online purchase", "medium", 8))

    if not flags:
        flags.append(("No specific risk indicators detected", "low", 0))

    return flags


def compute_final_score(ml_prob: float, risk_flags: list) -> float:
    """Blend ML probability with rule-based score, return 0–100."""
    rule_score = min(sum(s for _, _, s in risk_flags), 100)
    # 40% ML signal, 60% rule-based (ML signal is weak on this dataset)
    blended = 0.40 * (ml_prob * 100) + 0.60 * rule_score
    return min(blended, 100.0)


# ── Gauge chart ───────────────────────────────────────────────────────────────
def make_gauge(score: float) -> go.Figure:
    color = "#00c853" if score < 30 else ("#ff9800" if score < 60 else "#f44336")
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        number={"suffix": "%", "font": {"size": 40, "color": color}},
        title={"text": "Fraud Risk Score", "font": {"size": 16, "color": "#444"}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#ccc"},
            "bar": {"color": color, "thickness": 0.25},
            "bgcolor": "white",
            "borderwidth": 2,
            "bordercolor": "#eee",
            "steps": [
                {"range": [0, 30],   "color": "#e8f5e9"},
                {"range": [30, 60],  "color": "#fff3e0"},
                {"range": [60, 100], "color": "#ffebee"},
            ],
            "threshold": {
                "line": {"color": color, "width": 4},
                "thickness": 0.75,
                "value": score,
            },
        },
    ))
    fig.update_layout(height=280, margin=dict(l=20, r=20, t=40, b=20), paper_bgcolor="rgba(0,0,0,0)")
    return fig


# ── Feature contribution bar ──────────────────────────────────────────────────
def make_contribution_bar(inputs: dict) -> go.Figure:
    features = {
        "Prior Fraud History":    inputs["prev_fraud"] * 12,
        "Transaction Amount":     min((inputs["amount"] / 50000) * 30, 30),
        "Txn Velocity (24h)":     min(inputs["txn_24h"] * 2.5, 25),
        "Account Age (inverse)":  max(0, (365 - inputs["account_age"]) / 365 * 15),
        "Night Transaction":      10 if (inputs["hour"] <= 4 or inputs["hour"] >= 22) else 0,
        "Device Risk":            15 if inputs["device"] == "Unknown Device" else 0,
        "Payment Method Risk":    20 if inputs["payment"] == "Invalid Method" else 2,
    }
    vals  = list(features.values())
    names = list(features.keys())
    colors = ["#f44336" if v > 15 else ("#ff9800" if v > 7 else "#4caf50") for v in vals]

    fig = go.Figure(go.Bar(
        x=vals, y=names, orientation="h",
        marker_color=colors,
        text=[f"{v:.1f}" for v in vals],
        textposition="outside",
    ))
    fig.update_layout(
        title="Risk Factor Contributions",
        xaxis_title="Risk Points",
        height=300,
        margin=dict(l=10, r=50, t=40, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(showgrid=True, gridcolor="#f0f0f0"),
        yaxis=dict(autorange="reversed"),
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
#  APP LAYOUT
# ─────────────────────────────────────────────────────────────────────────────

st.markdown('<p class="main-header">🔍 Fraud Detection System</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Powered by LightGBM + Domain Risk Rules &nbsp;|&nbsp; Real-time transaction risk assessment</p>', unsafe_allow_html=True)

# ── Sidebar — inputs ──────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## Transaction Details")
    st.markdown("Fill in the transaction information below.")

    st.markdown("### 💳 Transaction Info")
    amount = st.number_input(
        "Transaction Amount ($)", min_value=5.0, max_value=50000.0,
        value=1500.0, step=50.0, format="%.2f",
    )
    txn_type = st.selectbox(
        "Transaction Type",
        ["Online Purchase", "Bank Transfer", "ATM Withdrawal", "POS Payment", "Bill Payment"],
    )
    payment = st.selectbox(
        "Payment Method",
        ["Credit Card", "Debit Card", "Net Banking", "UPI", "Invalid Method"],
    )
    hour = st.slider("Hour of Transaction (0–23)", 0, 23, 14)

    st.markdown("### 📱 Device & Location")
    device = st.selectbox(
        "Device Used", ["Mobile", "Desktop", "Tablet", "Unknown Device"]
    )
    location = st.selectbox(
        "Location",
        ["New York", "Los Angeles", "Chicago", "Houston", "Boston",
         "Seattle", "Miami", "San Francisco"],
    )

    st.markdown("### 👤 Account Info")
    account_age = st.number_input(
        "Account Age (days)", min_value=1, max_value=3650, value=365, step=10
    )
    prev_fraud = st.number_input(
        "Previous Fraudulent Transactions", min_value=0, max_value=20, value=0, step=1
    )
    txn_24h = st.number_input(
        "Transactions in Last 24 Hours", min_value=0, max_value=100, value=2, step=1
    )

    st.markdown("---")
    predict_btn = st.button("🔎 Analyze Transaction", use_container_width=True, type="primary")

# ── Main panel ────────────────────────────────────────────────────────────────
inputs = dict(
    amount=amount, txn_type=txn_type, payment=payment, hour=hour,
    device=device, location=location, account_age=account_age,
    prev_fraud=prev_fraud, txn_24h=txn_24h,
)

if predict_btn or True:   # show live results
    X, row = prepare_input(inputs)
    ml_prob    = float(model.predict_proba(X)[0, 1])
    risk_flags = evaluate_risk_rules(inputs)
    score      = compute_final_score(ml_prob, risk_flags)

    verdict = "LOW RISK — LEGITIMATE" if score < 30 else ("MEDIUM RISK — REVIEW" if score < 60 else "HIGH RISK — FRAUD DETECTED")
    verdict_class = "verdict-legit" if score < 30 else ("verdict-medium" if score < 60 else "verdict-fraud")
    emoji = "✅" if score < 30 else ("⚠️" if score < 60 else "🚨")

    # Row 1 — Verdict + Gauge + ML prob
    col1, col2, col3 = st.columns([2, 2, 1])

    with col1:
        st.markdown(f'<div class="{verdict_class}">{emoji}<br>{verdict}</div>', unsafe_allow_html=True)
        st.markdown("")
        c1, c2, c3 = st.columns(3)
        c1.metric("Risk Score",    f"{score:.1f} / 100")
        c2.metric("ML Probability", f"{ml_prob*100:.1f}%")
        c3.metric("Risk Level",    "High" if score >= 60 else ("Medium" if score >= 30 else "Low"))

    with col2:
        st.plotly_chart(make_gauge(score), use_container_width=True)

    with col3:
        st.markdown("#### 📊 Quick Stats")
        st.markdown(f"**Amount:** ${amount:,.2f}")
        st.markdown(f"**Hour:** {hour:02d}:00")
        st.markdown(f"**Device:** {device}")
        st.markdown(f"**Location:** {location}")
        st.markdown(f"**Account age:** {account_age} days")
        st.markdown(f"**Prior fraud:** {prev_fraud}")

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # Row 2 — Risk flags + Feature contributions
    col_a, col_b = st.columns([1, 1.5])

    with col_a:
        st.markdown("### 🚩 Risk Flags")
        for label, sev, pts in risk_flags:
            css  = f"risk-{sev}"
            icon = "🔴" if sev == "high" else ("🟡" if sev == "medium" else "🟢")
            st.markdown(
                f'<span class="risk-tag {css}">{icon} {label} (+{pts} pts)</span>',
                unsafe_allow_html=True,
            )

        st.markdown("")
        st.markdown("### 🤖 Model Details")
        st.markdown(f"**Algorithm:** LightGBM (Gradient Boosting)")
        st.markdown(f"**Raw ML prob:** `{ml_prob:.4f}`")
        st.markdown(f"**Decision threshold:** `0.35`")
        st.markdown(f"**ML verdict:** {'🚨 Fraud' if ml_prob >= 0.35 else '✅ Legitimate'}")
        st.markdown(f"**Final score:** ML × 40% + Rules × 60%")

    with col_b:
        st.plotly_chart(make_contribution_bar(inputs), use_container_width=True)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # Row 3 — Feature values table
    with st.expander("📋 Full Feature Vector (sent to model)", expanded=False):
        display_row = {k: round(v, 4) if isinstance(v, float) else v
                       for k, v in row.items()}
        feat_df = pd.DataFrame(list(display_row.items()), columns=["Feature", "Value"])
        st.dataframe(feat_df, use_container_width=True, hide_index=True)

    # Row 4 — How it works
    with st.expander("ℹ️ How the scoring works", expanded=False):
        st.markdown("""
**Final Risk Score = 40% × ML Score + 60% × Rule Score**

| Component | Description |
|-----------|-------------|
| **ML Score** | LightGBM probability × 100. Trained on 51,000 transactions with SMOTE balancing. |
| **Rule Score** | Domain-based risk points: prior fraud (+35), high amount (+25), velocity (+20), unknown device (+20), invalid payment (+30), night transaction (+10), new account (+15). |
| **Risk Tiers** | Low: 0–29 &nbsp;·&nbsp; Medium: 30–59 &nbsp;·&nbsp; High: ≥60 |

The blended approach ensures the system catches both statistically anomalous transactions (ML) and transactions that violate business rules (Rules).
        """)

else:
    st.info("Fill in the transaction details in the sidebar and click **Analyze Transaction**.")

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<small style='color:#aaa;'>Fraud Detection System · LightGBM + Domain Rules · "
    "Dataset: 51,000 transactions · Model accuracy metric: F2-score</small>",
    unsafe_allow_html=True,
)
