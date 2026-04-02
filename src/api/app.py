"""
FastAPI inference endpoint for real-time fraud scoring.
"""

import logging
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

ARTIFACTS_DIR = Path(__file__).parent.parent.parent / "artifacts"

app = FastAPI(
    title="Fraud Detection API",
    description="Real-time transaction fraud scoring using XGBoost.",
    version="1.0.0",
)


class Transaction(BaseModel):
    amount: float = Field(..., gt=0, description="Transaction amount in USD")
    hour_of_day: int = Field(..., ge=0, le=23)
    day_of_week: int = Field(..., ge=0, le=6)
    merchant_category: str = Field(..., description="e.g. grocery, online, travel")
    distance_from_home_km: float = Field(..., ge=0)
    is_foreign_transaction: int = Field(..., ge=0, le=1)
    transaction_count_last_1h: int = Field(..., ge=0)
    account_age_days: int = Field(..., ge=0)

    model_config = {
        "json_schema_extra": {
            "example": {
                "amount": 1250.00,
                "hour_of_day": 2,
                "day_of_week": 6,
                "merchant_category": "online",
                "distance_from_home_km": 340.5,
                "is_foreign_transaction": 1,
                "transaction_count_last_1h": 5,
                "account_age_days": 120,
            }
        }
    }


class FraudScore(BaseModel):
    fraud_probability: float
    is_fraud: bool
    risk_level: str


def _load_artifacts():
    model_path = ARTIFACTS_DIR / "fraud_model.joblib"
    fe_path = ARTIFACTS_DIR / "feature_engineer.joblib"
    if not model_path.exists() or not fe_path.exists():
        raise RuntimeError("Model artifacts not found. Run `python main.py` to train the model first.")
    model_data = joblib.load(model_path)
    fe = joblib.load(fe_path)
    return model_data, fe


_model_data = None
_feature_engineer = None


@app.on_event("startup")
def load_model():
    global _model_data, _feature_engineer
    try:
        _model_data, _feature_engineer = _load_artifacts()
        logger.info("Model loaded successfully.")
    except RuntimeError as e:
        logger.warning("Could not load model on startup: %s", e)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _model_data is not None}


@app.post("/predict", response_model=FraudScore)
def predict(transaction: Transaction):
    if _model_data is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Train the model first.")

    df = pd.DataFrame([transaction.model_dump()])
    df_features = _feature_engineer.transform(df)
    feature_cols = [c for c in df_features.columns if c not in ("transaction_id", "is_fraud")]

    model = _model_data["model"]
    feature_names = _model_data["feature_names"]

    # Align columns
    for col in feature_names:
        if col not in df_features.columns:
            df_features[col] = 0
    X = df_features[feature_names]

    prob = float(model.predict_proba(X)[0, 1])
    is_fraud = prob >= 0.5
    risk_level = "HIGH" if prob >= 0.7 else "MEDIUM" if prob >= 0.4 else "LOW"

    return FraudScore(fraud_probability=round(prob, 4), is_fraud=is_fraud, risk_level=risk_level)
