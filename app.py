# =============================================================================
# Run:   streamlit run app.py
# =============================================================================

import streamlit as st
import pandas as pd
import numpy as np
import sqlite3
import bcrypt
import joblib
import os
import re
import warnings
import requests as req_lib
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

# ── Must be the very first Streamlit call ─────────────────────────────────────
st.set_page_config(
    page_title="PaySphere Fraud Detection",
    page_icon="🔐",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =============================================================================
# SECTION 1 — CONSTANTS  (model + risk thresholds)
# =============================================================================

BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
DB_PATH         = os.path.join(BASE_DIR, "users.db")

LOW_THRESHOLD   = 0.24   # = OPTIMAL_THRESHOLD × 0.6  (notebook Section 7)
HIGH_THRESHOLD  = 0.40   # = OPTIMAL_THRESHOLD         (notebook Section 7)
# between         → OTP

PAYMENT_METHODS = ["CARD", "WALLET", "UPI", "NETBANKING"]
AUTH_METHODS    = ["NONE", "PIN", "OTP", "3DS"]
MERCHANT_CATS   = ["Electronics", "Fashion", "Gaming", "Grocery", "Travel", "Utilities"]

PAYMENT_RISK  = {"CARD": 3, "WALLET": 2, "UPI": 1, "NETBANKING": 1}
AUTH_STRENGTH = {"NONE": 1, "PIN": 2, "OTP": 3, "3DS": 4}
MERCHANT_RISK = {"Gaming": 5, "Electronics": 4, "Travel": 4,
                 "Fashion": 3, "Utilities": 2, "Grocery": 1}
PAYMENT_ENC   = {"CARD": 0, "NETBANKING": 1, "UPI": 2, "WALLET": 3}
AUTH_ENC      = {"3DS": 0, "NONE": 1, "OTP": 2, "PIN": 3}
MERCHANT_ENC  = {"Electronics": 0, "Fashion": 1, "Gaming": 2,
                 "Grocery": 3, "Travel": 4, "Utilities": 5}

FEATURE_ORDER = [
    "amount", "is_international", "ip_address_risk_score", "device_trust_score",
    "txn_velocity_24h", "avg_amount_last_24h", "merchant_diversity_last_7d",
    "device_change_flag", "location_change_flag", "otp_success_rate_customer",
    "past_fraud_count_customer", "past_disputes_customer",
    "merchant_historical_fraud_rate", "hour_of_day", "day_of_week", "is_weekend",
    "is_night_hour", "txn_velocity_cumul", "rapid_succession_flag",
    "burst_pattern_flag", "rolling_avg_amount", "amount_deviation_score",
    "amount_deviation", "device_use_count", "is_first_time_device",
    "device_familiarity_score", "merchant_use_count", "is_new_merchant",
    "merchant_familiarity_score", "device_location_anomaly", "device_risk",
    "payment_risk_score", "auth_strength", "weak_auth_high_amount",
    "merchant_risk_tier", "high_velocity_flag", "velocity_deviation_product",
    "intl_location_change", "risky_merchant_new_device", "burst_new_device",
    "night_new_merchant_weak_auth", "high_risk_payment", "combined_risk_index",
    "payment_method_enc", "authentication_method_enc", "merchant_category_enc",
]


# =============================================================================
# SECTION 2 — AUTHENTICATION  (SQLite + bcrypt)
# =============================================================================
# All user records live in users.db → table `users`
#   id | name | email | password_hash | created_at
#
# Passwords are hashed with bcrypt (cost factor 12) before storage.
# Plain-text passwords are NEVER written to disk.
# =============================================================================

def init_db():
    """Create the users table if it does not exist yet."""
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            name          TEXT    NOT NULL,
            email         TEXT    NOT NULL UNIQUE,
            password_hash TEXT    NOT NULL,
            created_at    TEXT    NOT NULL
        )
    """)
    conn.commit()
    conn.close()


def hash_password(plain: str) -> str:
    """Hash a plain-text password with bcrypt. Returns a str (decoded hash)."""
    return bcrypt.hashpw(plain.encode(), bcrypt.gensalt(rounds=12)).decode()


def verify_password(plain: str, hashed: str) -> bool:
    """Return True if plain matches the stored bcrypt hash."""
    return bcrypt.checkpw(plain.encode(), hashed.encode())


def email_exists(email: str) -> bool:
    """Check whether an email is already registered."""
    conn = sqlite3.connect(DB_PATH)
    row  = conn.execute("SELECT 1 FROM users WHERE email=?", (email.lower(),)).fetchone()
    conn.close()
    return row is not None


def signup_user(name: str, email: str, password: str) -> tuple[bool, str]:
    """
    Register a new user.
    Returns (True, "OK") on success or (False, reason) on failure.
    """
    email = email.strip().lower()
    if not re.match(r"^[\w.+\-]+@[\w\-]+\.[a-z]{2,}$", email):
        return False, "Please enter a valid email address."
    if len(password) < 6:
        return False, "Password must be at least 6 characters."
    if email_exists(email):
        return False, "An account with this email already exists."

    pw_hash = hash_password(password)
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.execute(
            "INSERT INTO users (name, email, password_hash, created_at) VALUES (?,?,?,?)",
            (name.strip(), email, pw_hash, datetime.now().isoformat())
        )
        conn.commit()
        conn.close()
        return True, "OK"
    except sqlite3.IntegrityError:
        return False, "Email already registered."


def login_user(email: str, password: str) -> tuple[bool, str, str]:
    """
    Validate credentials.
    Returns (True, name, email) on success or (False, "", reason) on failure.
    """
    email = email.strip().lower()
    conn  = sqlite3.connect(DB_PATH)
    row   = conn.execute(
        "SELECT name, password_hash FROM users WHERE email=?", (email,)
    ).fetchone()
    conn.close()

    if row is None:
        return False, "", "No account found for this email."
    name, pw_hash = row
    if not verify_password(password, pw_hash):
        return False, "", "Incorrect password."
    return True, name, email


# =============================================================================
# SECTION 3 — SESSION STATE HELPERS
# =============================================================================

def init_session():
    """Initialise all session-state keys used across the app."""
    defaults = {
        "logged_in"  : False,
        "user_name"  : "",
        "user_email" : "",
        "page"       : "Home",
        "dataset"    : None,      # uploaded DataFrame
        "ds_name"    : "",        # uploaded filename
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def do_logout():
    """Clear auth-related session state."""
    for k in ["logged_in", "user_name", "user_email"]:
        st.session_state[k] = "" if k != "logged_in" else False
    st.session_state.page = "Home"


# =============================================================================
# SECTION 4 — MODEL LOADING
# =============================================================================

@st.cache_resource(show_spinner="Loading fraud model…")
def load_model_artifacts():
    """Load LightGBM model + supporting pkl files. Cached for the session."""
    model_path = os.path.join(BASE_DIR, "fraud_model.pkl")
    if not os.path.exists(model_path):
        return None, {}, {}

    model   = joblib.load(model_path)
    stats   = joblib.load(os.path.join(BASE_DIR, "training_stats.pkl")) \
              if os.path.exists(os.path.join(BASE_DIR, "training_stats.pkl")) else {
                  "amount_q75": 15000.0, "txn_vel_q90": 10.0,
                  "txn_vel_q75": 8.0,   "avg_amount_global": 7500.0,
              }
    medians = joblib.load(os.path.join(BASE_DIR, "train_medians.pkl")) \
              if os.path.exists(os.path.join(BASE_DIR, "train_medians.pkl")) else {}
    return model, stats, medians


# =============================================================================
# SECTION 5 — FEATURE ENGINEERING  (unchanged from v1)
# =============================================================================

def build_feature_vector(inputs: dict, stats: dict, medians: dict) -> pd.DataFrame:
    """Replicate all 46 training-time feature transformations for one transaction."""
    f = {}
    # Keep inference in-distribution (same bounds as API) so API/local predictions match.
    f["amount"]                   = min(inputs["amount"], 19999.0)
    f["hour_of_day"]               = inputs["hour_of_day"]
    f["payment_method_enc"]        = PAYMENT_ENC[inputs["payment_method"]]
    f["authentication_method_enc"] = AUTH_ENC[inputs["auth_method"]]
    f["merchant_category_enc"]     = MERCHANT_ENC[inputs["merchant_category"]]
    f["is_international"]          = inputs["is_international"]
    f["location_change_flag"]      = inputs["location_change"]
    f["device_change_flag"]        = inputs["is_new_device"]
    f["is_weekend"]                = 1 if inputs["day_of_week"] >= 5 else 0
    f["day_of_week"]               = inputs["day_of_week"]
    f["ip_address_risk_score"]     = max(0.0, min(inputs["ip_risk"], 1.0))
    f["device_trust_score"]        = max(0.0, min(inputs["device_trust"], 1.0))
    f["otp_success_rate_customer"] = max(0.40, min(inputs["otp_success_rate"], 1.0))
    f["past_fraud_count_customer"] = min(inputs["past_fraud_count"], 2)
    f["past_disputes_customer"]    = min(inputs["past_disputes"], 4)
    f["merchant_historical_fraud_rate"] = max(0.0, min(inputs["merchant_fraud_rate"], 0.1499))
    f["txn_velocity_24h"]          = min(inputs["txn_velocity_24h"], 11)
    f["merchant_diversity_last_7d"]= min(inputs["merchant_diversity"], 11)
    f["avg_amount_last_24h"]       = max(100.0, min(inputs["avg_amount_24h"], 14999.0))

    h = f["hour_of_day"]
    f["is_night_hour"]             = 1 if (h >= 23 or h <= 5) else 0
    # txn_velocity_cumul: use training median (6.0) — not the wrong fallback of 12
    f["txn_velocity_cumul"]        = medians.get("txn_velocity_cumul", 6.0)
    f["rapid_succession_flag"]     = inputs["rapid_succession"]
    vel_q75 = stats.get("txn_vel_q75", 8.0)
    # burst_pattern_flag was a constant-0 column in training (model has 'none' splits on it)
    f["burst_pattern_flag"]        = 0
    f["high_velocity_flag"]        = 1 if f["txn_velocity_24h"] > vel_q75 else 0
    # rolling_avg_amount is a SEPARATE raw column in training (30-day rolling mean per customer)
    # Its global mean is stored in training_stats as 'rolling_avg_global' (≈10036)
    # Using avg_amount_last_24h as proxy shifts the distribution — use global mean instead
    f["rolling_avg_amount"]        = stats.get("rolling_avg_global", 10036.35)
    # amount_deviation_score uses rolling_avg_amount (30d baseline), NOT avg_amount_24h
    f["amount_deviation_score"]    = min(
        abs(f["amount"] - f["rolling_avg_amount"]) / (f["rolling_avg_amount"] + 1), 10.0)
    # amount_deviation uses avg_amount_last_24h (24h lookback) — correct per notebook
    f["amount_deviation"]          = (
        abs(f["amount"] - f["avg_amount_last_24h"]) / (f["avg_amount_last_24h"] + 1))
    f["is_first_time_device"]      = inputs["is_new_device"]
    # Training data range: device_use_count ∈ {1, 2}  (new=1, recognised=2)
    f["device_use_count"]          = 1 if inputs["is_new_device"] == 1 else 2
    # Training formula: device_use_count / 3  → new=0.333, recognised=0.667
    f["device_familiarity_score"]  = f["device_use_count"] / 3.0
    f["is_new_merchant"]           = inputs["is_new_merchant"]
    # Training data range: merchant_use_count ∈ {1, 2, 3}  (new=1, seen=2, frequent=3)
    f["merchant_use_count"]        = 1 if inputs["is_new_merchant"] == 1 else 3
    # Training formula: log1p(merchant_use_count) → new=0.693, frequent=1.386
    f["merchant_familiarity_score"]= np.log1p(f["merchant_use_count"])
    f["device_location_anomaly"]   = 1 if (f["device_change_flag"] == 1
                                           and f["location_change_flag"] == 1) else 0
    f["device_risk"]               = 1.0 - f["device_trust_score"]
    f["payment_risk_score"]        = PAYMENT_RISK[inputs["payment_method"]]
    f["auth_strength"]             = AUTH_STRENGTH[inputs["auth_method"]]
    f["merchant_risk_tier"]        = MERCHANT_RISK[inputs["merchant_category"]]
    f["high_risk_payment"]         = 1 if inputs["payment_method"] == "CARD" else 0
    amount_q75 = stats.get("amount_q75", 15000.0)
    f["weak_auth_high_amount"]     = 1 if (inputs["auth_method"] == "NONE"
                                           and f["amount"] > amount_q75) else 0
    f["velocity_deviation_product"]= f["txn_velocity_24h"] * f["amount_deviation_score"]
    f["intl_location_change"]      = 1 if (f["is_international"] == 1
                                           and f["location_change_flag"] == 1) else 0
    f["risky_merchant_new_device"] = 1 if (f["merchant_risk_tier"] >= 4
                                           and f["device_change_flag"] == 1) else 0
    f["burst_new_device"]          = 1 if (f["burst_pattern_flag"] == 1
                                           and f["is_first_time_device"] == 1) else 0
    f["night_new_merchant_weak_auth"] = 1 if (f["is_night_hour"] == 1
                                              and f["is_new_merchant"] == 1
                                              and f["auth_strength"] <= 2) else 0
    # Weights match training notebook Section 3.10 exactly.
    # IMPORTANT: uses amount_deviation (24h), NOT amount_deviation_score (30d).
    f["combined_risk_index"] = (
        0.20 * f["ip_address_risk_score"]
      + 0.20 * f["device_risk"]
      + 0.15 * f["merchant_historical_fraud_rate"]
      + 0.15 * min(f["amount_deviation"], 5) / 5
      + 0.10 * f["device_location_anomaly"]
      + 0.10 * f["high_risk_payment"]
      + 0.10 * f["weak_auth_high_amount"]
    )
    row = {col: f.get(col, medians.get(col, 0.0)) for col in FEATURE_ORDER}
    return pd.DataFrame([row], columns=FEATURE_ORDER)


def predict_fraud(model, feature_df: pd.DataFrame):
    """Return (probability, tier, action, colour) for one feature row."""
    proba = float(model.predict_proba(feature_df)[0][1])
    if proba < LOW_THRESHOLD:
        return proba, "LOW RISK",    "✅  Allow Transaction",      "green"
    elif proba < HIGH_THRESHOLD:
        return proba, "MEDIUM RISK", "⚠️  Trigger OTP Verification", "orange"
    else:
        return proba, "HIGH RISK",   "🚫  Block Transaction",       "red"


# =============================================================================
# SECTION 6 — DATA ANALYSIS HELPERS
# =============================================================================

def get_basic_stats(df: pd.DataFrame) -> dict:
    """Return a dict of dataset-level statistics."""
    num_cols  = df.select_dtypes(include="number").columns.tolist()
    cat_cols  = df.select_dtypes(exclude="number").columns.tolist()
    miss      = df.isnull().sum()
    miss_cols = miss[miss > 0]
    return {
        "rows"       : len(df),
        "cols"       : len(df.columns),
        "num_cols"   : num_cols,
        "cat_cols"   : cat_cols,
        "missing"    : miss_cols,
        "dup_rows"   : int(df.duplicated().sum()),
        "memory_mb"  : round(df.memory_usage(deep=True).sum() / 1_048_576, 2),
    }


def detect_fraud_column(df: pd.DataFrame) -> str | None:
    """
    Try to find the fraud/target column by checking common names.
    Returns column name or None.
    """
    candidates = ["is_fraud", "fraud", "label", "target", "fraud_flag",
                  "is_fraudulent", "class"]
    for c in candidates:
        if c in df.columns:
            return c
    # also check if any binary int column looks like a label
    for c in df.select_dtypes(include="number").columns:
        vals = df[c].dropna().unique()
        if set(vals).issubset({0, 1}) and c not in ["is_weekend", "is_international"]:
            return c
    return None


def auto_insights(df: pd.DataFrame, stats: dict, fraud_col: str | None) -> list[str]:
    """
    Generate plain-English insights about the dataset automatically.
    Returns a list of insight strings.
    """
    insights = []
    insights.append(f"📋 The dataset has **{stats['rows']:,} rows** and **{stats['cols']} columns**.")

    # Missing values
    if len(stats["missing"]) == 0:
        insights.append("✅ **No missing values** detected in the dataset.")
    else:
        bad = ", ".join([f"`{c}` ({v})" for c, v in stats["missing"].items()])
        insights.append(f"⚠️ **Missing values found** in: {bad}")

    # Duplicates
    if stats["dup_rows"] > 0:
        insights.append(f"⚠️ **{stats['dup_rows']:,} duplicate rows** detected — consider removing before modelling.")
    else:
        insights.append("✅ No duplicate rows found.")

    # High-variance numeric columns
    if stats["num_cols"]:
        cv = df[stats["num_cols"]].std() / (df[stats["num_cols"]].mean().abs() + 1e-9)
        high_var = cv[cv > 1.5].index.tolist()
        if high_var:
            insights.append(
                f"📊 Columns with **high variance** (CV > 1.5): {', '.join([f'`{c}`' for c in high_var[:5]])}"
            )

    # Fraud / target analysis
    if fraud_col:
        vc   = df[fraud_col].value_counts(normalize=True)
        frate = vc.get(1, vc.iloc[-1]) * 100
        insights.append(
            f"🎯 **Target column `{fraud_col}` detected.** Fraud rate = **{frate:.2f}%**"
        )
        if frate < 5:
            insights.append(
                "⚠️ **Severe class imbalance** — fraud is <5% of data. "
                "Use SMOTE or class_weight during training."
            )
        elif frate < 20:
            insights.append(
                "📌 **Moderate imbalance** — consider recall-focused metrics (F2-score, PR-AUC)."
            )
        else:
            insights.append("✅ Target distribution is reasonably balanced.")

    # Skewed columns
    if stats["num_cols"]:
        skew = df[stats["num_cols"]].skew().abs()
        skewed = skew[skew > 2].index.tolist()
        if skewed:
            insights.append(
                f"📈 Highly skewed columns (|skew| > 2): {', '.join([f'`{c}`' for c in skewed[:4]])} "
                "— consider log-transform before modelling."
            )

    return insights



def inject_css():
    st.markdown(
        """
        <style>

        .stApp {
            background: #f5f7fb;
            color: #111 !important;
            font-family: -apple-system, BlinkMacSystemFont, sans-serif;
        }

        p, span, div, label {
            color: #111 !important;
        }

        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0f172a, #1e293b);
        }

        [data-testid="stSidebar"] * {
            color: #e5e7eb !important;
        }

        .auth-card {
            background: #ffffff;
            border-radius: 16px;
            padding: 40px;
            max-width: 420px;
            margin: 40px auto;
            box-shadow: 0 10px 40px rgba(0,0,0,0.1);
        }

        .auth-title {
            font-size: 28px;
            font-weight: 800;
            color: #111;
            text-align: center;
        }

        .auth-sub {
            font-size: 14px;
            color: #555;
            text-align: center;
            margin-bottom: 25px;
        }

        input {
            color: #111 !important;
            background: #fff !important;
        }

        .stTabs [data-baseweb="tab-panel"] {
            padding-top: 10px;
        }

        .section-header {
            background: #111827;
            color: white !important;
            padding: 12px 16px;
            border-radius: 8px;
            font-weight: 600;
            margin-bottom: 12px;
        }

        .metric-card {
            background: #ffffff;
            border-radius: 12px;
            padding: 18px;
            text-align: center;
            box-shadow: 0 4px 14px rgba(0,0,0,0.06);
            border: 1px solid #e5e7eb;
        }

        .metric-value {
            font-size: 28px;
            font-weight: 800;
            color: #111;
        }

        .metric-label {
            font-size: 13px;
            color: #666;
        }

        .result-card {
            border-radius: 14px;
            padding: 25px;
            background: white;
            border: 1px solid #e5e7eb;
            box-shadow: 0 6px 20px rgba(0,0,0,0.08);
        }

        .score-number {
            font-size: 48px;
            font-weight: 800;
        }

        .score-green { color: #16a34a; }
        .score-orange { color: #d97706; }
        .score-red { color: #dc2626; }

        .gauge-container {
            background: #e5e7eb;
            border-radius: 8px;
            height: 14px;
            margin-top: 10px;
            overflow: hidden;
        }

        .gauge-green { background: #16a34a; height: 14px; }
        .gauge-orange { background: #f59e0b; height: 14px; }
        .gauge-red { background: #ef4444; height: 14px; }

        .insight-box {
            background: #ffffff;
            border-left: 5px solid #2563eb;
            padding: 12px;
            border-radius: 6px;
            margin-bottom: 8px;
            color: #111;
        }

        .stButton > button {
            background: #2563eb;
            color: white;
            border-radius: 8px;
            border: none;
            padding: 8px 14px;
            font-weight: 600;
        }

        .stButton > button:hover {
            background: #1e40af;
        }

        h1, h2, h3, h4, h5 {
            color: #111 !important;
        }

        </style>
        """,
        unsafe_allow_html=True,
    )


# =============================================================================
# SECTION 8 — REUSABLE UI COMPONENTS
# =============================================================================

def render_result_card(proba: float, tier: str, action: str, color: str):
    """Show the large fraud probability card with gauge bar."""
    pct  = f"{proba * 100:.1f}%"
    w    = f"{proba * 100:.1f}%"
    st.markdown(f"""
    <div class="result-card card-{color}">
        <div style="font-size:12px;color:#777;text-transform:uppercase;letter-spacing:1px;">
            Fraud Probability
        </div>
        <div class="score-number score-{color}">{pct}</div>
        <div class="gauge-container">
            <div class="gauge-{color}" style="width:{w};"></div>
        </div>
        <div class="tier-label">{tier}</div>
        <div class="action-label">{action}</div>
    </div>
    """, unsafe_allow_html=True)


def metric_card(label: str, value, border_color: str = "#2e86ab"):
    """Small stat card for the dashboard."""
    st.markdown(f"""
    <div class="metric-card" style="border-left-color:{border_color};">
        <div class="metric-value">{value}</div>
        <div class="metric-label">{label}</div>
    </div>
    """, unsafe_allow_html=True)


def section_header(title: str):
    st.markdown(f'<div class="section-header">{title}</div>', unsafe_allow_html=True)


# =============================================================================
# SECTION 9 — PAGE: AUTH  (Login / Signup)
# =============================================================================

def page_auth():
    """Render the combined login / signup page (shown before login)."""
    # Centred logo + branding
    st.markdown("""
    <div style="text-align:center; margin-top:30px; margin-bottom:10px;">
        <span style="font-size:52px;">🔐</span>
        <h1 style="color:#1a3a5c; font-size:30px; font-weight:800; margin:6px 0 2px 0;">
            PaySphere Fraud Detection
        </h1>
        <p style="color:#6b7a8d; font-size:15px;">
            Secure · Intelligent · Real-Time
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Tab switcher between Login and Sign Up
    tab_login, tab_signup = st.tabs(["🔑  Log In", "📝  Sign Up"])

    # ── Login tab ─────────────────────────────────────────────────────────────
    with tab_login:
        st.markdown("<br>", unsafe_allow_html=True)
        with st.form("login_form"):
            email    = st.text_input("Email address", placeholder="you@example.com")
            password = st.text_input("Password", type="password", placeholder="••••••••")
            submit   = st.form_submit_button("Log In", use_container_width=True)

        if submit:
            if not email or not password:
                st.error("Please fill in both fields.")
            else:
                ok, name, em = login_user(email, password)
                if ok:
                    st.session_state.logged_in  = True
                    st.session_state.user_name  = name
                    st.session_state.user_email = em
                    st.session_state.page       = "Home"
                    st.success(f"Welcome back, {name}! Redirecting…")
                    st.rerun()
                else:
                    # name holds the error message when ok=False
                    st.error(f"❌  {em}")

    # ── Sign-up tab ────────────────────────────────────────────────────────────
    with tab_signup:
        st.markdown("<br>", unsafe_allow_html=True)
        with st.form("signup_form"):
            name     = st.text_input("Full name", placeholder="Ada Lovelace")
            email    = st.text_input("Email address", placeholder="you@example.com")
            password = st.text_input("Password (min 6 chars)", type="password")
            confirm  = st.text_input("Confirm password", type="password")
            submit   = st.form_submit_button("Create Account", use_container_width=True)

        if submit:
            if not all([name, email, password, confirm]):
                st.error("Please fill in all fields.")
            elif password != confirm:
                st.error("Passwords do not match.")
            else:
                ok, msg = signup_user(name, email, password)
                if ok:
                    st.success("✅  Account created! You can now log in.")
                else:
                    st.error(f"❌  {msg}")


# =============================================================================
# SECTION 10 — PAGE: HOME DASHBOARD
# =============================================================================

def page_home():
    section_header("🏠  Home Dashboard")
    st.markdown(f"### Welcome back, **{st.session_state.user_name}** 👋")
    st.markdown("Use the sidebar to navigate between the app features.")
    st.markdown("---")

    c1, c2, c3, c4 = st.columns(4)
    model, _, _ = load_model_artifacts()
    model_status = "✅ Loaded" if model else "❌ Missing"
    ds_status    = f"{len(st.session_state.dataset):,} rows" \
                   if st.session_state.dataset is not None else "Not uploaded"

    with c1: metric_card("Model Status",    model_status, "#1a7a4a" if model else "#b03030")
    with c2: metric_card("Active Dataset",  ds_status,    "#2e86ab")
    with c3: metric_card("Logged In As",    st.session_state.user_name, "#8e44ad")
    with c4: metric_card("Risk Thresholds", f"< {LOW_THRESHOLD} | {HIGH_THRESHOLD} >", "#c47b00")

    st.markdown("---")
    st.markdown("### 📖 How to use this platform")

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("""
        **Step 1 — Fraud Prediction**
        Navigate to **Fraud Prediction** in the sidebar.
        Enter transaction details and click *Predict Fraud Risk*
        to get an instant risk score and recommended action.

        **Step 2 — Upload Dataset**
        Navigate to **Upload Dataset**.
        Upload any CSV file (your training data, raw transactions, etc.)
        to unlock the Data Dashboard.
        """)
    with col_b:
        st.markdown("""
        **Step 3 — Data Dashboard**
        After uploading, go to **Data Dashboard**.
        Explore automatic stats, charts, and insights
        including fraud rate, correlation heatmap, and more.

        **Step 4 — Logout**
        Click **Logout** in the sidebar when done.
        Your session will be cleared securely.
        """)

    # Risk tier reference
    st.markdown("---")
    st.markdown("### 🚦 Risk Tier Reference")
    t1, t2, t3 = st.columns(3)
    with t1:
        st.markdown("""
        <div style="background:#eafaf1;border:2px solid #1a7a4a;
                    border-radius:8px;padding:14px;text-align:center;">
            <div style="font-size:28px;">✅</div>
            <div style="font-weight:700;color:#1a7a4a;font-size:17px;">LOW RISK</div>
            <div style="color:#555;font-size:13px;">Score &lt; 0.24 → Allow</div>
        </div>""", unsafe_allow_html=True)
    with t2:
        st.markdown("""
        <div style="background:#fff9e6;border:2px solid #c47b00;
                    border-radius:8px;padding:14px;text-align:center;">
            <div style="font-size:28px;">⚠️</div>
            <div style="font-weight:700;color:#c47b00;font-size:17px;">MEDIUM RISK</div>
            <div style="color:#555;font-size:13px;">0.24–0.40 → OTP Challenge</div>
        </div>""", unsafe_allow_html=True)
    with t3:
        st.markdown("""
        <div style="background:#feecec;border:2px solid #b03030;
                    border-radius:8px;padding:14px;text-align:center;">
            <div style="font-size:28px;">🚫</div>
            <div style="font-weight:700;color:#b03030;font-size:17px;">HIGH RISK</div>
            <div style="color:#555;font-size:13px;">Score &gt; 0.40 → Block</div>
        </div>""", unsafe_allow_html=True)


# =============================================================================
# SECTION 11 — PAGE: FRAUD PREDICTION
# =============================================================================

def page_prediction():
    section_header("🔍  Fraud Prediction")

    # ── Prediction mode selector ──────────────────────────────────────────────
    pred_mode = st.radio(
        "Prediction Mode",
        ["🖥️  Local Model", "🌐  FastAPI"],
        horizontal=True,
        help="Local Model uses the loaded .pkl file directly. FastAPI calls your running api.py server.",
    )

    api_url = "http://localhost:8000"
    if pred_mode == "🌐  FastAPI":
        api_url = st.text_input(
            "FastAPI Base URL",
            value="http://localhost:8000",
            help="URL where api.py is running, e.g. http://localhost:8000",
        )

    model, stats, medians = load_model_artifacts()
    if pred_mode == "🖥️  Local Model" and model is None:
        st.error(
            "❌ **fraud_model.pkl not found.**\n\n"
            "Run the training notebook and save:\n"
            "```python\nimport joblib; joblib.dump(lgb_clf, 'fraud_model.pkl')\n```"
        )
        return

    with st.form("prediction_form"):
        section_header("📝 Transaction Details")
        c1, c2, c3 = st.columns(3)
        with c1:
            amount         = st.number_input("Transaction Amount (₹)", 1.0, 200_000.0, 5000.0, 100.0)
            hour           = st.slider("Transaction Hour (24h)", 0, 23, 14)
            day_of_week    = st.selectbox("Day of Week", range(7),
                                format_func=lambda x: ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"][x],
                                index=2)
        with c2:
            payment_method = st.selectbox("Payment Method", PAYMENT_METHODS)
            auth_method    = st.selectbox("Authentication Method", AUTH_METHODS, index=2)
            merchant_cat   = st.selectbox("Merchant Category", MERCHANT_CATS)
        with c3:
            is_new_device  = st.selectbox("New / Unrecognised Device?", ["No", "Yes"])
            location_change= st.selectbox("Location Changed?",           ["No", "Yes"])
            is_intl        = st.selectbox("International Transaction?",   ["No", "Yes"])

        section_header("📊 Customer & Risk Context")
        d1, d2, d3, d4 = st.columns(4)
        with d1:
            ip_risk      = st.slider("IP Risk Score",       0.0, 1.0, 0.3, 0.01)
            device_trust = st.slider("Device Trust Score",  0.0, 1.0, 0.7, 0.01)
        with d2:
            otp_rate     = st.slider("OTP Success Rate",    0.4, 1.0, 0.85, 0.01)
            velocity     = st.number_input("Txns Last 24h", 0,  11,  3)
        with d3:
            avg_amount   = st.number_input("Avg Amount Last 24h (₹)", 100.0, 15000.0, 4000.0, 500.0)
            merch_fr     = st.slider("Merchant Fraud Rate", 0.0, 0.15, 0.05, 0.005)
        with d4:
            past_fraud   = st.number_input("Past Fraud Count",    0, 2, 0)
            past_disputes= st.number_input("Past Disputes",       0, 4, 1)

        with st.expander("⚙️ Advanced Options"):
            adv1, adv2 = st.columns(2)
            with adv1:
                rapid   = st.selectbox("Rapid Succession (<60 min)?", ["No", "Yes"])
                new_merch = st.selectbox("First Time at This Merchant?", ["No", "Yes"])
            with adv2:
                diversity = st.number_input("Merchant Diversity (7 days)", 1, 15, 5)

        submitted = st.form_submit_button("🔍  Predict Fraud Risk", use_container_width=True)

    if submitted:
        # Validation
        errors = []
        if amount <= 0: errors.append("Amount must be > 0")
        for e in errors:
            st.error(f"❌ {e}")
        if errors:
            return

        inputs = {
            "amount": min(amount, 19999.0), "hour_of_day": hour, "day_of_week": day_of_week,
            "payment_method": payment_method, "auth_method": auth_method,
            "merchant_category": merchant_cat,
            "is_new_device":    1 if is_new_device    == "Yes" else 0,
            "location_change":  1 if location_change  == "Yes" else 0,
            "is_international": 1 if is_intl           == "Yes" else 0,
            "ip_risk": ip_risk, "device_trust": device_trust,
            "otp_success_rate": max(0.4, min(otp_rate, 1.0)),
            "txn_velocity_24h": min(int(velocity), 11),
            "avg_amount_24h": max(100.0, min(avg_amount, 14999.0)),
            "merchant_fraud_rate": merch_fr,
            "past_fraud_count": min(int(past_fraud), 2),
            "past_disputes":    min(int(past_disputes), 4),
            "merchant_diversity": min(int(diversity), 11),
            "rapid_succession": 1 if rapid    == "Yes" else 0,
            "is_new_merchant":  1 if new_merch == "Yes" else 0,
        }

        # ── API MODE ──────────────────────────────────────────────────────────
        if pred_mode == "🌐  FastAPI":
            api_payload = {
                "amount":               inputs["amount"],
                "hour_of_day":          inputs["hour_of_day"],
                "day_of_week":          inputs["day_of_week"],
                "payment_method":       inputs["payment_method"],
                "auth_method":          inputs["auth_method"],
                "merchant_category":    inputs["merchant_category"],
                "is_new_device":        inputs["is_new_device"],
                "location_change":      inputs["location_change"],
                "is_international":     inputs["is_international"],
                "ip_risk":              inputs["ip_risk"],
                "device_trust":         inputs["device_trust"],
                "otp_success_rate":     inputs["otp_success_rate"],
                "txn_velocity_24h":     inputs["txn_velocity_24h"],
                "avg_amount_24h":       inputs["avg_amount_24h"],
                "merchant_fraud_rate":  inputs["merchant_fraud_rate"],
                "past_fraud_count":     inputs["past_fraud_count"],
                "past_disputes":        inputs["past_disputes"],
                "merchant_diversity":   inputs["merchant_diversity"],
                "rapid_succession":     inputs["rapid_succession"],
                "is_new_merchant":      inputs["is_new_merchant"],
            }

            try:
                with st.spinner("Calling FastAPI…"):
                    resp = req_lib.post(
                        f"{api_url.rstrip('/')}/predict",
                        json=api_payload,
                        timeout=15,
                    )
                    resp.raise_for_status()
                    api_result = resp.json()

                proba  = float(api_result["fraud_probability"])
                _risk_raw = str(api_result.get("risk_level", api_result.get("risk_label", ""))).strip().upper()
                _risk = _risk_raw.replace(" RISK", "")

                _risk_map = {
                    "LOW":    ("LOW RISK",    "✅  Allow Transaction",         "green"),
                    "MEDIUM": ("MEDIUM RISK", "⚠️  Trigger OTP Verification",  "orange"),
                    "HIGH":   ("HIGH RISK",   "🚫  Block Transaction",          "red"),
                }
                tier, action, color = _risk_map.get(_risk, ("UNKNOWN RISK", "❓ Unknown", "orange"))

                st.markdown("---")
                section_header("🎯 Prediction Result  *(via FastAPI)*")
                res_col, detail_col = st.columns([1, 1])

                with res_col:
                    render_result_card(proba, tier, action, color)
                    st.markdown("<br>", unsafe_allow_html=True)
                    m1, m2 = st.columns(2)
                    m1.metric("Fraud Score",  f"{proba:.4f}")
                    m2.metric("Risk Tier",    tier.split()[0])

                with detail_col:
                    st.markdown("**API Response**")
                    st.json(api_result)
                    st.caption(f"🌐 Endpoint: `{api_url.rstrip('/')}/predict`")

                # Recommendation banner
                if color == "green":
                    st.success("✅ **Transaction Allowed** — No significant fraud indicators detected.")
                elif color == "orange":
                    st.warning("⚠️ **OTP Required** — Send one-time password before processing.")
                else:
                    st.error("🚫 **Transaction Blocked** — High fraud probability. Decline and alert account holder.")

            except req_lib.exceptions.ConnectionError:
                st.error(
                    f"❌ **Could not connect to API** at `{api_url}`.\n\n"
                    "Make sure your FastAPI server is running:\n"
                    "```bash\nuvicorn api:app --reload\n```"
                )
            except req_lib.exceptions.Timeout:
                st.error("❌ **API request timed out** (>15 s). Check if the server is responsive.")
            except req_lib.exceptions.HTTPError as he:
                st.error(f"❌ **API returned an error:** {he}\n\nResponse: `{resp.text}`")
            except Exception as ex:
                st.error(f"❌ Unexpected error calling API: {ex}")

        # ── LOCAL MODEL MODE ──────────────────────────────────────────────────
        else:
            with st.spinner("Analysing transaction…"):
                feature_df = build_feature_vector(inputs, stats, medians)
                proba, tier, action, color = predict_fraud(model, feature_df)

            st.markdown("---")
            section_header("🎯 Prediction Result")
            res_col, detail_col = st.columns([1, 1])

            with res_col:
                render_result_card(proba, tier, action, color)
                st.markdown("<br>", unsafe_allow_html=True)
                m1, m2, m3 = st.columns(3)
                m1.metric("Fraud Score",  f"{proba:.4f}")
                m2.metric("Risk Tier",    tier.split()[0])
                m3.metric("CRI",          f"{feature_df['combined_risk_index'].iloc[0]:.3f}")

            with detail_col:
                st.markdown("**Top Contributing Features**")
                try:
                    fi = pd.Series(dict(zip(FEATURE_ORDER, model.feature_importances_)))
                    top = fi.nlargest(8)
                    fig = px.bar(
                        x=top.values, y=top.index,
                        orientation="h",
                        labels={"x": "Importance", "y": "Feature"},
                        color=top.values,
                        color_continuous_scale="Blues",
                        height=320,
                    )
                    fig.update_layout(
                        margin=dict(l=0, r=0, t=10, b=0),
                        showlegend=False,
                        coloraxis_showscale=False,
                        plot_bgcolor="white",
                        paper_bgcolor="white",
                        yaxis=dict(autorange="reversed"),
                    )
                    st.plotly_chart(fig, use_container_width=True)
                except Exception:
                    st.info("Feature chart unavailable.")

            # Recommendation banner
            if color == "green":
                st.success("✅ **Transaction Allowed** — No significant fraud indicators detected.")
            elif color == "orange":
                st.warning("⚠️ **OTP Required** — Send one-time password before processing.")
            else:
                st.error("🚫 **Transaction Blocked** — High fraud probability. Decline and alert account holder.")

            with st.expander("🔬 Full Feature Vector"):
                st.dataframe(feature_df.T.rename(columns={0: "Value"}).style.format("{:.4f}"),
                             use_container_width=True)


# =============================================================================
# SECTION 12 — PAGE: UPLOAD DATASET
# =============================================================================

def page_upload():
    section_header("📂  Upload Dataset")
    st.markdown("Upload a **CSV file** to analyse it in the Data Dashboard.")
    st.markdown("---")

    uploaded = st.file_uploader(
        "Choose a CSV file",
        type=["csv"],
        help="Only .csv files are accepted. Max size: 200 MB",
    )

    if uploaded is not None:
        # File-type guard (belt-and-suspenders)
        if not uploaded.name.lower().endswith(".csv"):
            st.error("❌ Only CSV files are supported.")
            return

        try:
            df = pd.read_csv(uploaded)
        except Exception as e:
            st.error(f"❌ Could not read file: {e}")
            return

        if df.empty:
            st.warning("⚠️ The uploaded file appears to be empty.")
            return

        # Save to session state
        st.session_state.dataset = df
        st.session_state.ds_name = uploaded.name
        st.success(f"✅ **{uploaded.name}** loaded — {len(df):,} rows × {len(df.columns)} columns")

        # Quick preview
        section_header("👁️ Dataset Preview (first 5 rows)")
        st.dataframe(df.head(), use_container_width=True)

        section_header("📋 Column Info")
        info = pd.DataFrame({
            "Dtype":    df.dtypes.astype(str),
            "Non-Null": df.notnull().sum(),
            "Null":     df.isnull().sum(),
            "Unique":   df.nunique(),
        })
        st.dataframe(info, use_container_width=True)

        st.info("➡️  Go to **Data Dashboard** in the sidebar to explore charts and insights.")

    elif st.session_state.dataset is not None:
        st.info(f"ℹ️  Dataset **{st.session_state.ds_name}** is already loaded. "
                "Upload a new file to replace it.")
        st.dataframe(st.session_state.dataset.head(), use_container_width=True)
    else:
        st.markdown("""
        <div style="background:white;border-radius:10px;padding:30px;text-align:center;
                    border:2px dashed #ccc;">
            <div style="font-size:40px;">📁</div>
            <p style="color:#888;font-size:15px;">Drag and drop a CSV file here,
            or click <b>Browse files</b> above</p>
        </div>
        """, unsafe_allow_html=True)


# =============================================================================
# SECTION 13 — PAGE: DATA DASHBOARD
# =============================================================================

def page_dashboard():
    section_header("📊  Data Analysis Dashboard")

    if st.session_state.dataset is None:
        st.warning("⚠️  No dataset loaded. Go to **Upload Dataset** first.")
        return

    df = st.session_state.dataset

    stats = get_basic_stats(df)
    fraud_col = detect_fraud_column(df)
    insights = auto_insights(df, stats, fraud_col)

    num_cols = stats["num_cols"]
    cat_cols = stats["cat_cols"]

    st.markdown(f"**File:** `{st.session_state.ds_name}`")
    st.markdown("---")

    # ── Overview metrics ──────────────────────────────────────────────────────
    section_header("📋 Overview")
    oc1, oc2, oc3, oc4, oc5 = st.columns(5)

    with oc1:
        metric_card("Rows", f"{stats['rows']:,}")

    with oc2:
        metric_card("Columns", stats["cols"])

    with oc3:
        metric_card(
            "Missing Cells",
            int(stats["missing"].sum()) if len(stats["missing"]) else 0,
            "#b03030" if len(stats["missing"]) > 0 else "#1a7a4a"
        )

    with oc4:
        metric_card(
            "Duplicate Rows",
            stats["dup_rows"],
            "#b03030" if stats["dup_rows"] > 0 else "#1a7a4a"
        )

    with oc5:
        metric_card("Memory", f"{stats['memory_mb']} MB")

    # ── Fraud / Non-Fraud counts (shown only when a target column is present) ─
    if fraud_col is not None:
        fraud_count     = int((df[fraud_col] == 1).sum())
        non_fraud_count = int((df[fraud_col] == 0).sum())
        st.markdown("<br>", unsafe_allow_html=True)
        fc1, fc2, fc3 = st.columns(3)
        with fc1:
            metric_card("🚨 Fraud Transactions",     f"{fraud_count:,}",     "#b03030")
        with fc2:
            metric_card("✅ Non-Fraud Transactions", f"{non_fraud_count:,}", "#1a7a4a")
        with fc3:
            fraud_rate = fraud_count / max(len(df), 1) * 100
            metric_card("📊 Fraud Rate", f"{fraud_rate:.2f}%",
                        "#b03030" if fraud_rate > 10 else "#c47b00")

    # ── Auto insights ─────────────────────────────────────────────────────────
    st.markdown("---")
    section_header("💡 Auto Insights")

    for insight in insights:
        st.markdown(
            f'<div class="insight-box">{insight}</div>',
            unsafe_allow_html=True
        )

    # ── Tabs ───────────────────────────────────────────────────────────────────
    st.markdown("---")
    section_header("📈 Visualisations")

    tab_dist, tab_corr, tab_target, tab_raw, tab_tables = st.tabs([
        "📊 Distributions",
        "🔥 Correlation Heatmap",
        "🎯 Target / Fraud Analysis",
        "🗂️ Raw Statistics",
        "📋 Fraud & Non-Fraud Tables",
    ])

    # ── TAB 1: DISTRIBUTIONS ──────────────────────────────────────────────────
    with tab_dist:
        if not num_cols:
            st.info("No numeric columns found.")
        else:
            selected_col = st.selectbox(
                "Select a column to plot",
                options=num_cols,
                key="dist_col",
            )

            c_left, c_right = st.columns(2)

            # Histogram
            with c_left:
                fig_hist = px.histogram(
                    df,
                    x=selected_col,
                    nbins=40,
                    title=f"Distribution of `{selected_col}`",
                    color_discrete_sequence=["#2e86ab"],
                    marginal="box",
                )

                fig_hist.update_layout(
                    plot_bgcolor="white",
                    paper_bgcolor="white",
                    margin=dict(l=0, r=0, t=40, b=0),
                )

                st.plotly_chart(fig_hist, use_container_width=True)

            # BOX PLOT (FIXED)
            with c_right:
                if fraud_col and fraud_col in df.columns and fraud_col != selected_col:
                    fig_box = px.box(
                        df,
                        x=df[fraud_col].astype(str),
                        y=selected_col,
                        color=df[fraud_col].astype(str),
                        title=f"`{selected_col}` by `{fraud_col}`",
                        color_discrete_map={"0": "#2e86ab", "1": "#e74c3c"},
                    )
                else:
                    fig_box = px.box(
                        df,
                        y=selected_col,
                        title=f"Box plot of `{selected_col}`",
                        color_discrete_sequence=["#2e86ab"],
                    )

                fig_box.update_layout(
                    plot_bgcolor="white",
                    paper_bgcolor="white",
                    margin=dict(l=0, r=0, t=40, b=0),
                    showlegend=False,
                )

                st.plotly_chart(fig_box, use_container_width=True)

            # Multi-column distribution grid
            if len(num_cols) > 1:
                with st.expander("📐 Distribution grid (all numeric columns)"):

                    cols_to_plot = num_cols[:12]
                    n = len(cols_to_plot)

                    grid_cols = min(n, 3)
                    grid_rows = -(-n // grid_cols)

                    fig_grid, axes = plt.subplots(
                        grid_rows,
                        grid_cols,
                        figsize=(5 * grid_cols, 3.5 * grid_rows)
                    )

                    axes = np.array(axes).flatten() if n > 1 else [axes]

                    for ax, col in zip(axes, cols_to_plot):
                        df[col].dropna().plot.hist(
                            ax=ax,
                            bins=30,
                            color="#2e86ab",
                            edgecolor="white"
                        )
                        ax.set_title(col, fontsize=10)
                        ax.set_xlabel("")

                    for ax in axes[n:]:
                        ax.set_visible(False)

                    plt.tight_layout()
                    st.pyplot(fig_grid)
                    plt.close()

    # ── TAB 2: CORRELATION ────────────────────────────────────────────────────
    with tab_corr:
        if len(num_cols) < 2:
            st.info("Need at least 2 numeric columns for correlation heatmap.")
        else:
            max_cols = 20

            if len(num_cols) > max_cols:
                st.info(f"Showing top {max_cols} numeric columns.")

            plot_cols = num_cols[:max_cols]
            corr = df[plot_cols].corr()

            fig_corr, ax = plt.subplots(
                figsize=(max(8, len(plot_cols) * 0.65),
                         max(6, len(plot_cols) * 0.6))
            )

            mask = np.triu(np.ones_like(corr, dtype=bool), k=1)

            sns.heatmap(
                corr,
                mask=mask,
                annot=len(plot_cols) <= 15,
                fmt=".2f",
                cmap="coolwarm",
                center=0,
                linewidths=0.4,
                ax=ax,
                annot_kws={"size": 8},
                vmin=-1,
                vmax=1,
            )

            ax.set_title("Correlation Matrix (lower triangle)", fontsize=13, pad=12)
            plt.xticks(rotation=45, ha="right", fontsize=9)
            plt.yticks(fontsize=9)

            plt.tight_layout()
            st.pyplot(fig_corr)
            plt.close()

            with st.expander("🔍 Strongest correlations"):
                pairs = (
                    corr.where(np.tril(np.ones(corr.shape), k=-1).astype(bool))
                    .stack()
                    .reset_index()
                )

                pairs.columns = ["Feature A", "Feature B", "Correlation"]
                pairs["abs_corr"] = pairs["Correlation"].abs()
                pairs = pairs.sort_values("abs_corr", ascending=False).drop(columns="abs_corr")

                st.dataframe(
                    pairs.head(15).style.format({"Correlation": "{:.3f}"}),
                    use_container_width=True,
                )

    # ── TAB 3: TARGET / FRAUD ────────────────────────────────────────────────
    with tab_target:
        if fraud_col is None:
            st.info("No fraud column detected.")
        else:
            st.markdown(f"**Target column:** `{fraud_col}`")

            vc = df[fraud_col].value_counts().reset_index()
            vc.columns = ["Class", "Count"]
            vc["Percentage"] = (vc["Count"] / len(df) * 100).round(2)

            fa, fb = st.columns(2)

            with fa:
                fig_pie = px.pie(
                    vc,
                    names="Class",
                    values="Count",
                    title="Class Distribution",
                    hole=0.4,
                )
                st.plotly_chart(fig_pie, use_container_width=True)

            with fb:
                fig_bar = px.bar(
                    vc,
                    x="Class",
                    y="Count",
                    text="Percentage",
                    title="Class Counts",
                )
                st.plotly_chart(fig_bar, use_container_width=True)

    # ── TAB 4: RAW STATS ──────────────────────────────────────────────────────
    with tab_raw:
        st.markdown("**Descriptive Statistics**")
        st.dataframe(df.describe().T, use_container_width=True)

        if cat_cols:
            st.markdown("---")
            st.markdown("**Categorical columns**")

            for c in cat_cols[:6]:
                with st.expander(c):
                    st.dataframe(df[c].value_counts().head(10))

    # ── TAB 5: FRAUD & NON-FRAUD TABLES ──────────────────────────────────────
    with tab_tables:
        if fraud_col is None:
            st.info("No fraud/target column detected in this dataset. "
                    "Make sure your CSV contains a column named `is_fraud`, `fraud`, `label`, or `target`.")
        else:
            fraud_df     = df[df[fraud_col] == 1].reset_index(drop=True)
            non_fraud_df = df[df[fraud_col] == 0].reset_index(drop=True)

            # ── Fraud transactions ────────────────────────────────────────────
            st.markdown(
                f"""
                <div style="background:#feecec;border-left:5px solid #b03030;
                            padding:12px 16px;border-radius:6px;margin-bottom:12px;">
                    <span style="font-weight:700;color:#b03030;font-size:16px;">
                        🚨 Fraud Transactions — {len(fraud_df):,} rows
                    </span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if fraud_df.empty:
                st.info("No fraud transactions found (label = 1).")
            else:
                st.dataframe(fraud_df, use_container_width=True, height=350)
                csv_fraud = fraud_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "⬇️  Download Fraud Transactions CSV",
                    data=csv_fraud,
                    file_name="fraud_transactions.csv",
                    mime="text/csv",
                    key="dl_fraud",
                )

            st.markdown("<br>", unsafe_allow_html=True)

            # ── Non-fraud transactions ────────────────────────────────────────
            st.markdown(
                f"""
                <div style="background:#eafaf1;border-left:5px solid #1a7a4a;
                            padding:12px 16px;border-radius:6px;margin-bottom:12px;">
                    <span style="font-weight:700;color:#1a7a4a;font-size:16px;">
                        ✅ Non-Fraud Transactions — {len(non_fraud_df):,} rows
                    </span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if non_fraud_df.empty:
                st.info("No non-fraud transactions found (label = 0).")
            else:
                st.dataframe(non_fraud_df, use_container_width=True, height=350)
                csv_non_fraud = non_fraud_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "⬇️  Download Non-Fraud Transactions CSV",
                    data=csv_non_fraud,
                    file_name="non_fraud_transactions.csv",
                    mime="text/csv",
                    key="dl_non_fraud",
                )
# =============================================================================
# SECTION 14 — SIDEBAR NAVIGATION
# =============================================================================

def render_sidebar():
    """Draw the sidebar with branding + navigation buttons."""
    with st.sidebar:
        # Branding
        st.markdown("""
        <div style="text-align:center;padding:16px 0 10px 0;">
            <span style="font-size:38px;">🔐</span>
            <div style="font-size:17px;font-weight:800;color:#e8f0f7;margin-top:6px;">
                PaySphere
            </div>
            <div style="font-size:12px;color:#7fa8c9;">Fraud Detection Platform</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("---")

        # User info
        st.markdown(
            f"<div style='font-size:13px;color:#a8c4e0;margin-bottom:10px;'>"
            f"👤 {st.session_state.user_name}<br>"
            f"<span style='font-size:11px;color:#7fa8c9;'>{st.session_state.user_email}</span>"
            "</div>",
            unsafe_allow_html=True,
        )
        st.markdown("---")

        # Navigation
        pages = {
            "Home":        "🏠  Home",
            "Prediction":  "🔍  Fraud Prediction",
            "Upload":      "📂  Upload Dataset",
            "Dashboard":   "📊  Data Dashboard",
        }
        for key, label in pages.items():
            if st.button(label, key=f"nav_{key}"):
                st.session_state.page = key

        st.markdown("---")
        if st.button("🚪  Logout"):
            do_logout()
            st.rerun()

        # Dataset badge
        if st.session_state.dataset is not None:
            st.markdown(
                f"<div style='font-size:12px;color:#7fa8c9;margin-top:8px;'>"
                f"📁 {st.session_state.ds_name}<br>"
                f"{len(st.session_state.dataset):,} rows loaded</div>",
                unsafe_allow_html=True,
            )


# =============================================================================
# SECTION 15 — APP ENTRY POINT
# =============================================================================

def main():
    inject_css()
    init_db()
    init_session()

    # ── Unauthenticated: show auth page ───────────────────────────────────────
    if not st.session_state.logged_in:
        page_auth()
        return

    # ── Authenticated: sidebar + routed page ──────────────────────────────────
    render_sidebar()

    page = st.session_state.get("page", "Home")
    if   page == "Home":       page_home()
    elif page == "Prediction": page_prediction()
    elif page == "Upload":     page_upload()
    elif page == "Dashboard":  page_dashboard()
    else:                      page_home()


if __name__ == "__main__":
    main()