# =========================================================
# api.py
# =========================================================

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np
import os
from typing import Any

# ================= LOAD FILES =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model   = joblib.load(os.path.join(BASE_DIR, "fraud_model.pkl"))
stats   = joblib.load(os.path.join(BASE_DIR, "training_stats.pkl"))   \
          if os.path.exists(os.path.join(BASE_DIR, "training_stats.pkl")) \
          else {"amount_q75": 15000.0, "txn_vel_q90": 10.0,
                "txn_vel_q75": 8.0,   "avg_amount_global": 7500.0}
medians = joblib.load(os.path.join(BASE_DIR, "train_medians.pkl"))     \
          if os.path.exists(os.path.join(BASE_DIR, "train_medians.pkl")) \
          else {}

# ================= INIT =================
app = FastAPI(title="Fraud Detection API")

# ================= INPUT =================
class Transaction(BaseModel):
    amount: float
    hour_of_day: int
    day_of_week: int
    payment_method: str
    auth_method: str
    merchant_category: str
    is_new_device: Any
    location_change: Any
    is_international: Any
    ip_risk: float
    device_trust: float
    otp_success_rate: float
    txn_velocity_24h: int
    avg_amount_24h: float
    merchant_fraud_rate: float
    past_fraud_count: int
    past_disputes: int
    merchant_diversity: int
    rapid_succession: Any
    is_new_merchant: Any


def _norm_text(value: Any) -> str:
    return str(value).strip()


def _parse_binary(value: Any, field_name: str) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, np.integer)):
        if value in (0, 1):
            return int(value)
        raise HTTPException(status_code=422, detail=f"{field_name} must be 0 or 1")

    s = _norm_text(value).lower()
    if s in {"1", "true", "yes", "y"}:
        return 1
    if s in {"0", "false", "no", "n"}:
        return 0
    raise HTTPException(status_code=422, detail=f"{field_name} must be a binary value")


def _map_payment(value: Any) -> str:
    s = _norm_text(value).upper().replace(" ", "")
    aliases = {
        "CARD": "CARD",
        "DEBITCARD": "CARD",
        "CREDITCARD": "CARD",
        "UPI": "UPI",
        "WALLET": "WALLET",
        "NETBANKING": "NETBANKING",
        "NETBANK": "NETBANKING",
        "ONLINEBANKING": "NETBANKING",
    }
    if s in aliases:
        return aliases[s]
    raise HTTPException(status_code=422, detail="payment_method is invalid")


def _map_auth(value: Any) -> str:
    s = _norm_text(value).upper().replace(" ", "")
    aliases = {
        "NONE": "NONE",
        "NOAUTH": "NONE",
        "PIN": "PIN",
        "OTP": "OTP",
        "3DS": "3DS",
        "3DSECURE": "3DS",
    }
    if s in aliases:
        return aliases[s]
    raise HTTPException(status_code=422, detail="auth_method is invalid")


def _map_merchant(value: Any) -> str:
    s = _norm_text(value).strip().lower()
    aliases = {
        "electronics": "Electronics",
        "fashion": "Fashion",
        "gaming": "Gaming",
        "grocery": "Grocery",
        "travel": "Travel",
        "utilities": "Utilities",
        "utility": "Utilities",
    }
    if s in aliases:
        return aliases[s]
    raise HTTPException(status_code=422, detail="merchant_category is invalid")

# ================= ENCODINGS =================
PAYMENT_ENC   = {"CARD": 0, "NETBANKING": 1, "UPI": 2, "WALLET": 3}
AUTH_ENC      = {"3DS": 0, "NONE": 1, "OTP": 2, "PIN": 3}
MERCHANT_ENC  = {"Electronics": 0, "Fashion": 1, "Gaming": 2,
                 "Grocery": 3, "Travel": 4, "Utilities": 5}
PAYMENT_RISK  = {"CARD": 3, "WALLET": 2, "UPI": 1, "NETBANKING": 1}
AUTH_STRENGTH = {"NONE": 1, "PIN": 2, "OTP": 3, "3DS": 4}
MERCHANT_RISK = {"Gaming": 5, "Electronics": 4, "Travel": 4,
                 "Fashion": 3, "Utilities": 2, "Grocery": 1}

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

# ================= FULL FEATURE BUILDER (all 46 features) =================
def build_features(txn: Transaction) -> pd.DataFrame:
    f = {}
    payment_method = _map_payment(txn.payment_method)
    auth_method = _map_auth(txn.auth_method)
    merchant_category = _map_merchant(txn.merchant_category)
    is_new_device = _parse_binary(txn.is_new_device, "is_new_device")
    location_change = _parse_binary(txn.location_change, "location_change")
    is_international = _parse_binary(txn.is_international, "is_international")
    rapid_succession = _parse_binary(txn.rapid_succession, "rapid_succession")
    is_new_merchant = _parse_binary(txn.is_new_merchant, "is_new_merchant")

    # ── Raw inputs — clamp everything to training ranges HERE (Pydantic is immutable) ──
    f["amount"]                        = min(txn.amount, 19999.0)
    f["hour_of_day"]                   = txn.hour_of_day
    f["day_of_week"]                   = txn.day_of_week
    f["is_international"]              = is_international
    f["ip_address_risk_score"]         = max(0.0, min(txn.ip_risk, 1.0))
    f["device_trust_score"]            = max(0.0, min(txn.device_trust, 1.0))
    f["otp_success_rate_customer"]     = max(0.40, min(txn.otp_success_rate, 1.0))
    f["txn_velocity_24h"]              = min(txn.txn_velocity_24h, 11)
    f["avg_amount_last_24h"]           = max(100.0, min(txn.avg_amount_24h, 14999.0))
    # merchant_fraud_rate: training max was 0.1499 — clamp so model gets in-distribution value
    f["merchant_historical_fraud_rate"]= max(0.0, min(txn.merchant_fraud_rate, 0.1499))
    f["past_fraud_count_customer"]     = min(txn.past_fraud_count, 2)
    f["past_disputes_customer"]        = min(txn.past_disputes, 4)
    f["merchant_diversity_last_7d"]    = min(txn.merchant_diversity, 11)
    f["device_change_flag"]            = is_new_device
    f["location_change_flag"]          = location_change
    f["rapid_succession_flag"]         = rapid_succession
    f["is_new_merchant"]               = is_new_merchant

    # ── Encodings ─────────────────────────────────────────────────────────────
    f["payment_method_enc"]            = PAYMENT_ENC[payment_method]
    f["authentication_method_enc"]     = AUTH_ENC[auth_method]
    f["merchant_category_enc"]         = MERCHANT_ENC[merchant_category]

    # ── Time features ─────────────────────────────────────────────────────────
    f["is_weekend"]                    = 1 if txn.day_of_week >= 5 else 0
    f["is_night_hour"]                 = 1 if (txn.hour_of_day >= 23 or txn.hour_of_day <= 5) else 0

    # ── Velocity / burst features ─────────────────────────────────────────────
    vel_q75 = stats.get("txn_vel_q75",  8.0)
    # txn_velocity_cumul: training median = 6.0
    f["txn_velocity_cumul"]            = medians.get("txn_velocity_cumul", 6.0)
    # burst_pattern_flag was constant-0 in training data (model has 'none' splits on it)
    f["burst_pattern_flag"]            = 0
    f["high_velocity_flag"]            = 1 if f["txn_velocity_24h"] > vel_q75 else 0

    # ── Amount deviation features ─────────────────────────────────────────────
    # rolling_avg_amount is a separate raw column in training (30-day rolling per customer)
    # Its training global mean (stored in training_stats) is the correct inference proxy
    f["rolling_avg_amount"]            = stats.get("rolling_avg_global", 10036.35)
    # amount_deviation_score uses 30-day rolling baseline — NOT avg_amount_24h
    f["amount_deviation_score"]        = min(
        abs(f["amount"] - f["rolling_avg_amount"]) / (f["rolling_avg_amount"] + 1), 10.0)
    # amount_deviation uses 24h lookback — correct per training notebook
    f["amount_deviation"]              = (
        abs(f["amount"] - f["avg_amount_last_24h"]) / (f["avg_amount_last_24h"] + 1))

    # ── Device features ───────────────────────────────────────────────────────
    f["is_first_time_device"]          = is_new_device
    # Training data range: device_use_count ∈ {1, 2}  (new=1, recognised=2)
    f["device_use_count"]              = 1 if is_new_device == 1 else 2
    # Training formula: device_use_count / 3 → new=0.333, recognised=0.667
    f["device_familiarity_score"]      = f["device_use_count"] / 3.0
    f["device_location_anomaly"]       = 1 if (f["device_change_flag"] == 1
                                               and f["location_change_flag"] == 1) else 0
    f["device_risk"]                   = 1.0 - f["device_trust_score"]

    # ── Merchant features ─────────────────────────────────────────────────────
    # Training data range: merchant_use_count ∈ {1, 2, 3}  (new=1, frequent=3)
    f["merchant_use_count"]            = 1 if is_new_merchant == 1 else 3
    # Training formula: log1p(merchant_use_count) → new=0.693, frequent=1.386
    f["merchant_familiarity_score"]    = np.log1p(f["merchant_use_count"])

    # ── Payment / auth risk ───────────────────────────────────────────────────
    f["payment_risk_score"]            = PAYMENT_RISK[payment_method]
    f["auth_strength"]                 = AUTH_STRENGTH[auth_method]
    f["merchant_risk_tier"]            = MERCHANT_RISK[merchant_category]
    f["high_risk_payment"]             = 1 if payment_method == "CARD" else 0
    amount_q75 = stats.get("amount_q75", 15000.0)
    f["weak_auth_high_amount"]         = 1 if (auth_method == "NONE"
                                               and f["amount"] > amount_q75) else 0

    # ── Interaction features ──────────────────────────────────────────────────
    f["velocity_deviation_product"]    = f["txn_velocity_24h"] * f["amount_deviation_score"]
    f["intl_location_change"]          = 1 if (f["is_international"] == 1
                                               and f["location_change_flag"] == 1) else 0
    f["risky_merchant_new_device"]     = 1 if (f["merchant_risk_tier"] >= 4
                                               and f["device_change_flag"] == 1) else 0
    f["burst_new_device"]              = 1 if (f["burst_pattern_flag"] == 1
                                               and f["is_first_time_device"] == 1) else 0
    f["night_new_merchant_weak_auth"]  = 1 if (f["is_night_hour"] == 1
                                               and f["is_new_merchant"] == 1
                                               and f["auth_strength"] <= 2) else 0

    # ── Combined risk index — weights must match training notebook (Section 3.10) ──
    # ── IMPORTANT: training notebook (Section 3.10) uses amount_deviation (24h),
    #    NOT amount_deviation_score (30d). Must match exactly or CRI is wrong.
    f["combined_risk_index"] = (
        0.20 * f["ip_address_risk_score"]
      + 0.20 * f["device_risk"]
      + 0.15 * f["merchant_historical_fraud_rate"]
      + 0.15 * min(f["amount_deviation"], 5) / 5
      + 0.10 * f["device_location_anomaly"]
      + 0.10 * f["high_risk_payment"]
      + 0.10 * f["weak_auth_high_amount"]
    )

    # ── Build final row in exact FEATURE_ORDER ────────────────────────────────
    row = {col: f.get(col, medians.get(col, 0.0)) for col in FEATURE_ORDER}
    return pd.DataFrame([row], columns=FEATURE_ORDER)

# ================= ROUTES =================

@app.get("/")
def home():
    return {"message": "Fraud API Running 🚀"}

@app.post("/predict")
def predict(txn: Transaction):
    # All input clamping is done inside build_features() — Pydantic models are immutable
    df    = build_features(txn)
    proba = float(model.predict_proba(df)[0][1])

    # Thresholds derived from notebook Section 7:
    # LOW  = OPTIMAL_THRESHOLD × 0.6 = 0.24
    # HIGH = OPTIMAL_THRESHOLD       = 0.40
    if proba < 0.24:
        risk = "LOW"
    elif proba < 0.40:
        risk = "MEDIUM"
    else:
        risk = "HIGH"

    return {
        "fraud_probability": proba,
        "risk_level": risk,
        "risk_label": f"{risk} RISK",
    }