"""FastAPI Risk Scoring Engine API."""

import time
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from database import get_recent_transactions, get_summary_stats, init_db, log_transaction
from rules import evaluate_rules
from train_model import FEATURE_COLUMNS, MODEL_PATH, train

ml_model = None


def ensure_ready() -> None:
    """Initialize SQLite and load (or re-train) the ML model if needed."""
    global ml_model
    init_db()
    if ml_model is None:
        if Path(MODEL_PATH).exists():
            try:
                ml_model = joblib.load(MODEL_PATH)
                return
            except Exception:
                pass
        train()
        ml_model = joblib.load(MODEL_PATH)


@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_ready()
    yield


app = FastAPI(
    title="Real-Time Fraud & Risk Scoring Engine",
    description="Hybrid rule-engine + ML risk scoring microservice with SQL audit logging.",
    version="1.0.0",
    lifespan=lifespan,
)


class TransactionRequest(BaseModel):
    user_id: str = Field(..., example="user_104")
    amount: float = Field(..., gt=0, example=45000.0)
    hour_of_day: int = Field(..., ge=0, le=23, example=2)
    is_new_device: bool = Field(default=False, example=True)
    is_international: bool = Field(default=False, example=False)
    txns_last_hour: int = Field(default=1, ge=1, example=4)
    account_age_days: int = Field(default=365, ge=0, example=20)


class ScoringResponse(BaseModel):
    transaction_id: int
    user_id: str
    final_risk_score: int
    rule_score: int
    ml_score: int
    decision: str
    reason_codes: list[str]
    latency_ms: float


@app.get("/health")
def health_check():
    return {"status": "ok", "model_loaded": ml_model is not None}


def evaluate_single_transaction(payload: TransactionRequest) -> ScoringResponse:
    """Score one transaction using rules + ML, log to SQLite, and return the result."""
    ensure_ready()

    start_time = time.perf_counter()

    # 1. Deterministic Rule Engine
    rule_score, reason_codes = evaluate_rules(
        amount=payload.amount,
        hour_of_day=payload.hour_of_day,
        is_new_device=payload.is_new_device,
        is_international=payload.is_international,
        txns_last_hour=payload.txns_last_hour,
        account_age_days=payload.account_age_days,
    )

    # 2. Machine Learning Risk Probability (0 to 100)
    features = pd.DataFrame(
        [
            {
                "amount": payload.amount,
                "hour_of_day": payload.hour_of_day,
                "is_new_device": int(payload.is_new_device),
                "is_international": int(payload.is_international),
                "txns_last_hour": payload.txns_last_hour,
                "account_age_days": payload.account_age_days,
            }
        ]
    )[FEATURE_COLUMNS]

    fraud_prob = float(ml_model.predict_proba(features)[0][1])
    ml_score = int(round(fraud_prob * 100))

    if ml_score >= 60:
        reason_codes.append("ML_HIGH_RISK_PROBABILITY")

    # 3. Hybrid Score (50% Rules + 50% ML)
    final_risk_score = int(round(0.5 * rule_score + 0.5 * ml_score))

    if final_risk_score >= 70:
        decision = "BLOCK"
    elif final_risk_score >= 40:
        decision = "REVIEW"
    else:
        decision = "APPROVE"

    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

    # 4. Persist to SQLite Audit Log
    tx_id = log_transaction(
        {
            "user_id": payload.user_id,
            "amount": payload.amount,
            "hour_of_day": payload.hour_of_day,
            "is_new_device": payload.is_new_device,
            "is_international": payload.is_international,
            "txns_last_hour": payload.txns_last_hour,
            "account_age_days": payload.account_age_days,
            "rule_score": rule_score,
            "ml_score": ml_score,
            "final_risk_score": final_risk_score,
            "decision": decision,
            "reason_codes": reason_codes,
            "latency_ms": latency_ms,
        }
    )

    return ScoringResponse(
        transaction_id=tx_id,
        user_id=payload.user_id,
        final_risk_score=final_risk_score,
        rule_score=rule_score,
        ml_score=ml_score,
        decision=decision,
        reason_codes=reason_codes,
        latency_ms=latency_ms,
    )


@app.post("/score", response_model=ScoringResponse)
def score_transaction(payload: TransactionRequest):
    return evaluate_single_transaction(payload)


@app.post("/score/batch")
def score_batch(transactions: list[TransactionRequest]):
    if len(transactions) > 500:
        raise HTTPException(status_code=400, detail="Batch limit is 500 transactions.")
    results = [evaluate_single_transaction(tx) for tx in transactions]
    return {"count": len(results), "results": results}


@app.get("/history")
def transaction_history(limit: int = 50):
    return {"transactions": get_recent_transactions(limit=limit)}


@app.get("/stats")
def risk_statistics():
    return get_summary_stats()
