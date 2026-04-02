"""
Model training with XGBoost and SMOTE for class imbalance handling.
"""

import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import StratifiedKFold, cross_val_score
from xgboost import XGBClassifier

logger = logging.getLogger(__name__)

ARTIFACTS_DIR = Path(__file__).parent.parent.parent / "artifacts"


class FraudDetectionTrainer:
    """
    Trains an XGBoost classifier for fraud detection.
    Uses SMOTE to handle class imbalance and stratified K-fold cross-validation.
    """

    def __init__(self, n_splits: int = 5, random_state: int = 42):
        self.n_splits = n_splits
        self.random_state = random_state
        self.model = XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=1,
            use_label_encoder=False,
            eval_metric="aucpr",
            random_state=random_state,
            n_jobs=-1,
        )
        self.feature_names_: list[str] = []

    def train(self, X: pd.DataFrame, y: pd.Series) -> "FraudDetectionTrainer":
        self.feature_names_ = X.columns.tolist()
        logger.info("Applying SMOTE to balance classes (%d fraud / %d legit)...", y.sum(), (y == 0).sum())
        smote = SMOTE(random_state=self.random_state)
        X_resampled, y_resampled = smote.fit_resample(X, y)
        logger.info("After SMOTE: %d samples", len(y_resampled))

        logger.info("Running %d-fold cross-validation...", self.n_splits)
        cv = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        cv_scores = cross_val_score(self.model, X_resampled, y_resampled, cv=cv, scoring="roc_auc", n_jobs=-1)
        logger.info("CV ROC-AUC: %.4f ± %.4f", cv_scores.mean(), cv_scores.std())

        logger.info("Fitting final model on full resampled data...")
        self.model.fit(X_resampled, y_resampled)
        logger.info("Training complete.")
        return self

    def save(self, filename: str = "fraud_model.joblib") -> Path:
        ARTIFACTS_DIR.mkdir(exist_ok=True)
        path = ARTIFACTS_DIR / filename
        joblib.dump({"model": self.model, "feature_names": self.feature_names_}, path)
        logger.info("Model saved to %s", path)
        return path

    @classmethod
    def load(cls, filename: str = "fraud_model.joblib") -> "FraudDetectionTrainer":
        path = ARTIFACTS_DIR / filename
        if not path.exists():
            raise FileNotFoundError(f"No saved model found at {path}. Run the training pipeline first.")
        data = joblib.load(path)
        instance = cls()
        instance.model = data["model"]
        instance.feature_names_ = data["feature_names"]
        logger.info("Model loaded from %s", path)
        return instance

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(X[self.feature_names_])[:, 1]

    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int)
