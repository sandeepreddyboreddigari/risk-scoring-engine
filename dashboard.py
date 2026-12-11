"""Streamlit Demo Dashboard, Analytics Charts & Batch CSV Scoring (Pure Python)."""

import os

import pandas as pd
import requests
import streamlit as st

from app import TransactionRequest, ensure_ready, evaluate_single_transaction
from database import get_recent_transactions, get_summary_stats

API_URL = os.getenv("API_URL", "").strip()

SAMPLE_BATCH_CSV = """user_id,amount,hour_of_day,is_new_device,is_international,txns_last_hour,account_age_days
user_201,1200,14,false,false,1,500
user_202,42000,2,true,false,2,120
user_203,95000,3,true,true,6,10
user_204,5500,18,false,false,1,900
user_205,68000,1,false,true,4,25
"""


def score_via_api_or_local(payload: dict) -> dict:
    """Call FastAPI if API_URL is configured; otherwise score directly in-process."""
    if API_URL:
        try:
            res = requests.post(f"{API_URL}/score", json=payload, timeout=2)
            res.raise_for_status()
            return res.json()
        except requests.RequestException:
            pass
    return evaluate_single_transaction(TransactionRequest(**payload)).model_dump()


def score_batch_via_api_or_local(records: list[dict]) -> list[dict]:
    """Call FastAPI batch endpoint if API_URL is configured; otherwise score in-process."""
    if API_URL:
        try:
            res = requests.post(f"{API_URL}/score/batch", json=records, timeout=10)
            res.raise_for_status()
            return res.json()["results"]
        except requests.RequestException:
            pass
    return [evaluate_single_transaction(TransactionRequest(**r)).model_dump() for r in records]


def fetch_stats_and_history() -> tuple[dict, list[dict]]:
    """Fetch stats and history from FastAPI if API_URL is configured; otherwise read SQLite directly."""
    if API_URL:
        try:
            stats = requests.get(f"{API_URL}/stats", timeout=2).json()
            history = requests.get(f"{API_URL}/history?limit=50", timeout=2).json().get("transactions", [])
            return stats, history
        except requests.RequestException:
            pass
    ensure_ready()
    return get_summary_stats(), get_recent_transactions(limit=50)


st.set_page_config(page_title="Risk Scoring Engine", layout="wide")
st.title("Real-Time Fraud & Risk Scoring Engine")
st.caption("Hybrid Rule Engine + Scikit-learn ML Model + SQLite Audit Log")

# Sidebar: Single Transaction Simulator
st.sidebar.header("Simulate Transaction")
user_id = st.sidebar.text_input("User ID", value="user_104")
amount = st.sidebar.number_input("Amount (INR)", min_value=1.0, max_value=500000.0, value=15000.0, step=500.0)
hour_of_day = st.sidebar.slider("Hour of Day (0-23)", min_value=0, max_value=23, value=14)
txns_last_hour = st.sidebar.slider("Transactions in Last Hour", min_value=1, max_value=15, value=1)
account_age_days = st.sidebar.number_input("Account Age (Days)", min_value=0, max_value=2000, value=365)
is_new_device = st.sidebar.checkbox("New Device Detected", value=False)
is_international = st.sidebar.checkbox("International Transaction", value=False)

if st.sidebar.button("Evaluate Risk Score", type="primary"):
    payload = {
        "user_id": user_id,
        "amount": amount,
        "hour_of_day": hour_of_day,
        "is_new_device": is_new_device,
        "is_international": is_international,
        "txns_last_hour": txns_last_hour,
        "account_age_days": account_age_days,
    }
    data = score_via_api_or_local(payload)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Decision", data["decision"])
    col2.metric("Final Risk Score", f"{data['final_risk_score']} / 100")
    col3.metric("Rule / ML Split", f"{data['rule_score']} / {data['ml_score']}")
    col4.metric("API Latency", f"{data['latency_ms']} ms")

    if data["reason_codes"]:
        st.warning(f"Triggered Reason Codes: {', '.join(data['reason_codes'])}")
    else:
        st.success("No risk flags triggered.")

st.divider()

tab1, tab2 = st.tabs(["Live Analytics & Audit Log", "Batch CSV Scoring"])

with tab1:
    stats, history = fetch_stats_and_history()
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Total Scored", stats.get("total_transactions") or 0)
    m2.metric("Approved", stats.get("approved_count") or 0)
    m3.metric("Review", stats.get("review_count") or 0)
    m4.metric("Blocked", stats.get("blocked_count") or 0)
    m5.metric("Avg Latency", f"{stats.get('avg_latency_ms') or 0} ms")

    if history:
        df = pd.DataFrame(history)

        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Decision Breakdown")
            decision_counts = df["decision"].value_counts()
            st.bar_chart(decision_counts)

        with c2:
            st.subheader("Recent Risk Scores (0-100)")
            score_series = df.sort_values("id").set_index("id")["final_risk_score"]
            st.bar_chart(score_series)

        st.subheader("Recent SQL Audit Log")
        st.dataframe(
            df[["id", "user_id", "amount", "final_risk_score", "decision", "reason_codes", "latency_ms", "created_at"]],
            use_container_width=True,
        )
    else:
        st.info("No transactions logged yet. Use the sidebar or Batch CSV Scoring tab!")

with tab2:
    st.subheader("Score Multiple Transactions via CSV")
    st.download_button(
        label="Download Sample CSV",
        data=SAMPLE_BATCH_CSV,
        file_name="sample_transactions.csv",
        mime="text/csv",
    )

    uploaded_file = st.file_uploader("Upload Transaction CSV", type=["csv"])
    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        st.write("Preview of uploaded transactions:", batch_df.head())

        if st.button("Run Batch Scoring", type="primary"):
            records = batch_df.to_dict(orient="records")
            batch_results = score_batch_via_api_or_local(records)
            result_df = pd.DataFrame(batch_results)

            st.success(f"Scored and logged {len(result_df)} transactions!")
            st.dataframe(result_df, use_container_width=True)
