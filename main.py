# ============================================================
# PHASE 2 — FastAPI Serving Layer
# Real-Time Fraud Detection Project
# ============================================================
# Before running: pip install fastapi uvicorn pydantic joblib
# (sqlite3 is built into Python — no install needed)
#
# To start the server: uvicorn main:app --reload
# Then open: http://localhost:8000/docs


# ── STEP 1: IMPORTS ─────────────────────────────────────────

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field    # for input validation
import joblib                            # to load our saved model
import numpy as np
import time                              # to measure latency
import sqlite3                           # to log every prediction
import os
from datetime import datetime


# ── STEP 2: LOAD THE MODEL ───────────────────────────────────
# We load the model ONCE when the server starts.
# WHY: loading a model takes ~100ms. If we loaded it on every
# request, a busy API would be 100ms slower per call — unacceptable.
# Loading once at startup means every request reuses the same
# model object in memory. This is called model caching.

MODEL_PATH = "fraud_model.pkl"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model file '{MODEL_PATH}' not found. "
        "Run phase1.py first to train and save the model."
    )

model = joblib.load(MODEL_PATH)
print(f"Model loaded successfully: {type(model).__name__}")


# ── STEP 3: DATABASE SETUP ───────────────────────────────────
# We log every prediction to SQLite.
# WHY: this is the foundation of your MLOps layer.
# In Phase 4, your Streamlit dashboard will read from this DB
# to show fraud rates, latency trends, and model drift.
# In production, this would be Postgres or BigQuery — but
# SQLite is perfect for a local/demo MLOps setup.

DB_PATH = "predictions.db"

def init_db():
    """Create the predictions table if it doesn't exist."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp   TEXT NOT NULL,
            amount      REAL NOT NULL,
            prediction  TEXT NOT NULL,
            confidence  REAL NOT NULL,
            latency_ms  REAL NOT NULL
        )
    """)
    conn.commit()
    conn.close()

init_db()
print("Database initialised: predictions.db")


# ── STEP 4: DEFINE THE INPUT SCHEMA ─────────────────────────
# Pydantic BaseModel defines exactly what your API expects.
# If someone sends the wrong types or missing fields,
# FastAPI automatically returns a 422 error with a clear message.
# This is input validation — critical for production APIs.

class TransactionRequest(BaseModel):
    Time:   float = Field(..., description="Seconds elapsed since first transaction")
    V1:     float = Field(..., description="PCA feature 1")
    V2:     float = Field(..., description="PCA feature 2")
    V3:     float = Field(..., description="PCA feature 3")
    V4:     float = Field(..., description="PCA feature 4")
    V5:     float = Field(..., description="PCA feature 5")
    V6:     float = Field(..., description="PCA feature 6")
    V7:     float = Field(..., description="PCA feature 7")
    V8:     float = Field(..., description="PCA feature 8")
    V9:     float = Field(..., description="PCA feature 9")
    V10:    float = Field(..., description="PCA feature 10")
    V11:    float = Field(..., description="PCA feature 11")
    V12:    float = Field(..., description="PCA feature 12")
    V13:    float = Field(..., description="PCA feature 13")
    V14:    float = Field(..., description="PCA feature 14 — highest importance")
    V15:    float = Field(..., description="PCA feature 15")
    V16:    float = Field(..., description="PCA feature 16")
    V17:    float = Field(..., description="PCA feature 17")
    V18:    float = Field(..., description="PCA feature 18")
    V19:    float = Field(..., description="PCA feature 19")
    V20:    float = Field(..., description="PCA feature 20")
    V21:    float = Field(..., description="PCA feature 21")
    V22:    float = Field(..., description="PCA feature 22")
    V23:    float = Field(..., description="PCA feature 23")
    V24:    float = Field(..., description="PCA feature 24")
    V25:    float = Field(..., description="PCA feature 25")
    V26:    float = Field(..., description="PCA feature 26")
    V27:    float = Field(..., description="PCA feature 27")
    V28:    float = Field(..., description="PCA feature 28")
    Amount: float = Field(..., description="Transaction amount in euros", ge=0)


# ── STEP 5: DEFINE THE OUTPUT SCHEMA ────────────────────────

class PredictionResponse(BaseModel):
    prediction:  str   # 'fraud' or 'not_fraud'
    confidence:  float # probability that this is fraud (0-1)
    latency_ms:  float # how long the prediction took in ms
    flagged:     bool  # simple boolean — is this fraud?


# ── STEP 6: CREATE THE FASTAPI APP ──────────────────────────

app = FastAPI(
    title="Fraud Detection API",
    description="Real-time transaction fraud detection using XGBoost. "
                "Built as an ML portfolio project targeting MLOps and "
                "production ML engineering roles.",
    version="1.0.0"
)


# ── STEP 7: ENDPOINTS ───────────────────────────────────────

@app.get("/")
def root():
    """Basic info — confirms the API is running."""
    return {
        "name": "Fraud Detection API",
        "version": "1.0.0",
        "model": type(model).__name__,
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health")
def health():
    """
    Health check endpoint.
    WHY THIS EXISTS: in production, load balancers and monitoring
    systems ping /health every few seconds. If it stops returning 200,
    the system knows the API is down and can restart it automatically.
    Standard MLOps practice — every production API has this.
    """
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "timestamp": datetime.utcnow().isoformat()
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(transaction: TransactionRequest):
    """
    Main prediction endpoint.
    Send a transaction, get back fraud prediction + confidence score.

    HOW IT WORKS:
    1. Pydantic validates the input automatically
    2. We convert input to numpy array in the same column order as training
    3. model.predict_proba() gives us the fraud probability
    4. We apply a threshold to decide fraud vs not_fraud
    5. We log everything to SQLite
    6. We return the result with latency measurement
    """

    start_time = time.time()

    try:
        # Convert to numpy array — ORDER must match training column order
        features = np.array([[
            transaction.Time,
            transaction.V1,  transaction.V2,  transaction.V3,
            transaction.V4,  transaction.V5,  transaction.V6,
            transaction.V7,  transaction.V8,  transaction.V9,
            transaction.V10, transaction.V11, transaction.V12,
            transaction.V13, transaction.V14, transaction.V15,
            transaction.V16, transaction.V17, transaction.V18,
            transaction.V19, transaction.V20, transaction.V21,
            transaction.V22, transaction.V23, transaction.V24,
            transaction.V25, transaction.V26, transaction.V27,
            transaction.V28, transaction.Amount
        ]])

        # predict_proba returns [[prob_not_fraud, prob_fraud]]
        # [0][1] = probability of fraud for this transaction
        fraud_probability = float(model.predict_proba(features)[0][1])

        # Threshold decision
        # WHY 0.5: standard default. In production you tune this based
        # on the business cost of false negatives vs false positives.
        # Lower threshold = catch more fraud = block more innocent customers.
        # This is a business decision, not just a technical one.
        THRESHOLD = 0.5
        is_fraud = fraud_probability >= THRESHOLD
        prediction_label = "fraud" if is_fraud else "not_fraud"

        # Measure latency
        latency_ms = round((time.time() - start_time) * 1000, 2)

        # Log to SQLite
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO predictions (timestamp, amount, prediction, confidence, latency_ms)
            VALUES (?, ?, ?, ?, ?)
        """, (
            datetime.utcnow().isoformat(),
            transaction.Amount,
            prediction_label,
            round(fraud_probability, 4),
            latency_ms
        ))
        conn.commit()
        conn.close()

        return PredictionResponse(
            prediction=prediction_label,
            confidence=round(fraud_probability, 4),
            latency_ms=latency_ms,
            flagged=is_fraud
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stats")
def stats():
    """
    Live stats from the prediction log.
    Preview of what the Streamlit dashboard will show in Phase 4.
    """
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("SELECT COUNT(*) FROM predictions")
    total = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM predictions WHERE prediction = 'fraud'")
    fraud_count = cursor.fetchone()[0]

    cursor.execute("SELECT AVG(latency_ms) FROM predictions")
    avg_latency = cursor.fetchone()[0]

    conn.close()

    return {
        "total_predictions": total,
        "fraud_count": fraud_count,
        "fraud_rate": round(fraud_count / total, 4) if total > 0 else 0,
        "avg_latency_ms": round(avg_latency, 2) if avg_latency else 0
    }
@app.get("/predictions")
def get_predictions(limit: int = 100):
    """Return recent predictions as JSON for the dashboard."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        SELECT timestamp, amount, prediction, confidence, latency_ms
        FROM predictions
        ORDER BY id DESC
        LIMIT ?
    """, (limit,))
    rows = cursor.fetchall()
    conn.close()
    return {
        "predictions": [
            {
                "timestamp": r[0],
                "amount": r[1],
                "prediction": r[2],
                "confidence": r[3],
                "latency_ms": r[4]
            }
            for r in rows
        ]
    }