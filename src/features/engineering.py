"""
Feature engineering for fraud detection.
Transforms raw transaction data into model-ready features.
"""

import logging

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

CATEGORICAL_COLS = ["merchant_category"]
NUMERIC_COLS = [
    "amount",
    "distance_from_home_km",
    "transaction_count_last_1h",
    "account_age_days",
]


class FeatureEngineer:
    """
    Builds features from raw transactions.
    Handles encoding, scaling, and derived feature creation.
    """

    def __init__(self):
        self.scaler = StandardScaler()
        self.merchant_categories_: list[str] = []
        self._fitted = False

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df = self._add_derived_features(df)
        self.merchant_categories_ = sorted(df["merchant_category"].unique().tolist())
        df = self._encode_categoricals(df)
        df[NUMERIC_COLS + ["log_amount", "amount_per_velocity"]] = self.scaler.fit_transform(
            df[NUMERIC_COLS + ["log_amount", "amount_per_velocity"]]
        )
        self._fitted = True
        logger.info("Feature engineering fit+transform complete. Shape: %s", df.shape)
        return df

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self._fitted:
            raise RuntimeError("FeatureEngineer must be fitted before calling transform().")
        df = df.copy()
        df = self._add_derived_features(df)
        df = self._encode_categoricals(df)
        df[NUMERIC_COLS + ["log_amount", "amount_per_velocity"]] = self.scaler.transform(
            df[NUMERIC_COLS + ["log_amount", "amount_per_velocity"]]
        )
        return df

    def _add_derived_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df["log_amount"] = np.log1p(df["amount"])
        df["is_night"] = df["hour_of_day"].apply(lambda h: 1 if h < 6 or h >= 22 else 0)
        df["is_weekend"] = df["day_of_week"].apply(lambda d: 1 if d >= 5 else 0)
        df["amount_per_velocity"] = df["amount"] / (df["transaction_count_last_1h"] + 1)
        df["high_distance"] = (df["distance_from_home_km"] > 100).astype(int)
        return df

    def _encode_categoricals(self, df: pd.DataFrame) -> pd.DataFrame:
        for col in CATEGORICAL_COLS:
            dummies = pd.get_dummies(df[col], prefix=col, drop_first=False)
            # Align to fitted categories
            for cat in self.merchant_categories_:
                col_name = f"{col}_{cat}"
                if col_name not in dummies.columns:
                    dummies[col_name] = 0
            expected_cols = [f"{col}_{cat}" for cat in self.merchant_categories_]
            df = pd.concat([df.drop(columns=[col]), dummies[expected_cols]], axis=1)
        return df

    def get_feature_names(self, df: pd.DataFrame) -> list[str]:
        return [c for c in df.columns if c not in ("transaction_id", "is_fraud")]
