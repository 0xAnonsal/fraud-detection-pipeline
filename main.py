"""
End-to-end fraud detection training pipeline.

Usage:
    python main.py
"""

import logging
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

from src.data.loader import DataLoader
from src.features.engineering import FeatureEngineer
from src.models.evaluator import ModelEvaluator
from src.models.trainer import FraudDetectionTrainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

DATA_PATH = Path("data/transactions.csv")
ARTIFACTS_DIR = Path("artifacts")
TEST_SIZE = 0.2
RANDOM_STATE = 42


def run():
    logger.info("=== Fraud Detection Pipeline ===")

    # 1. Load data
    loader = DataLoader(DATA_PATH)
    df = loader.load()

    # 2. Split before any fitting to prevent data leakage
    train_df, test_df = train_test_split(
        df, test_size=TEST_SIZE, stratify=df["is_fraud"], random_state=RANDOM_STATE
    )
    logger.info("Train: %d rows | Test: %d rows", len(train_df), len(test_df))

    # 3. Feature engineering
    fe = FeatureEngineer()
    train_features = fe.fit_transform(train_df.drop(columns=["transaction_id"]))
    test_features = fe.transform(test_df.drop(columns=["transaction_id"]))

    feature_cols = fe.get_feature_names(train_features)
    X_train = train_features[feature_cols]
    y_train = train_features["is_fraud"]
    X_test = test_features[feature_cols]
    y_test = test_features["is_fraud"]

    # Save feature engineer for inference
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    joblib.dump(fe, ARTIFACTS_DIR / "feature_engineer.joblib")
    logger.info("Feature engineer saved.")

    # 4. Train
    trainer = FraudDetectionTrainer(random_state=RANDOM_STATE)
    trainer.train(X_train, y_train)
    trainer.save()

    # 5. Evaluate
    y_proba = trainer.predict_proba(X_test)
    y_pred = trainer.predict(X_test)

    evaluator = ModelEvaluator()
    report = evaluator.evaluate(y_test, y_pred, y_proba)
    print(report)

    evaluator.plot_roc_curve(y_test, y_proba, save_path=str(ARTIFACTS_DIR / "roc_curve.png"))
    evaluator.plot_precision_recall(y_test, y_proba, save_path=str(ARTIFACTS_DIR / "pr_curve.png"))
    evaluator.plot_confusion_matrix(y_test, y_pred, save_path=str(ARTIFACTS_DIR / "confusion_matrix.png"))

    logger.info("Pipeline complete. Artifacts saved to %s/", ARTIFACTS_DIR)
    logger.info("Start the API with: uvicorn src.api.app:app --reload")


if __name__ == "__main__":
    run()
