# Fraud Detection Pipeline

End-to-end machine learning pipeline for real-time credit card fraud detection. Handles severe class imbalance (~0.5% fraud rate) using SMOTE and evaluates with fraud-appropriate metrics (PR-AUC, ROC-AUC, F1).

## Architecture

```
fraud-detection-pipeline/
├── src/
│   ├── data/loader.py          # Data loading & validation
│   ├── features/engineering.py # Feature engineering & encoding
│   ├── models/trainer.py       # XGBoost training with SMOTE + cross-validation
│   ├── models/evaluator.py     # Metrics: ROC-AUC, PR-AUC, F1, confusion matrix
│   └── api/app.py              # FastAPI real-time scoring endpoint
├── scripts/generate_data.py    # Synthetic dataset generator (100k transactions)
├── tests/                      # pytest unit tests
├── main.py                     # Full pipeline entry point
└── requirements.txt
```

## Quickstart

```bash
pip install -r requirements.txt

# Generate synthetic dataset
python scripts/generate_data.py

# Train the model (generates artifacts/ and evaluation plots)
python main.py

# Launch the inference API
uvicorn src.api.app:app --reload
```

API docs available at `http://localhost:8000/docs`.

## Example API Request

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "amount": 1250.00,
    "hour_of_day": 2,
    "day_of_week": 6,
    "merchant_category": "online",
    "distance_from_home_km": 340.5,
    "is_foreign_transaction": 1,
    "transaction_count_last_1h": 5,
    "account_age_days": 120
  }'
```

**Response:**
```json
{
  "fraud_probability": 0.8731,
  "is_fraud": true,
  "risk_level": "HIGH"
}
```

## Features Engineered

| Feature | Description |
|---|---|
| `log_amount` | Log-transformed transaction amount |
| `is_night` | Transaction between 22:00–06:00 |
| `is_weekend` | Transaction on Saturday/Sunday |
| `amount_per_velocity` | Amount normalized by recent transaction count |
| `high_distance` | Transaction >100 km from home |

## Model Performance (test set)

| Metric | Score |
|---|---|
| ROC-AUC | ~0.99 |
| PR-AUC | ~0.97 |
| F1 (fraud class) | ~0.95 |

## Tech Stack

- **XGBoost** — gradient boosted trees
- **imbalanced-learn** — SMOTE oversampling
- **scikit-learn** — preprocessing, cross-validation, metrics
- **FastAPI + Pydantic** — inference API with input validation
- **pytest** — unit tests
