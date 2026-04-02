import numpy as np
import pandas as pd
import pytest

from src.features.engineering import FeatureEngineer


def make_df(n=100):
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "amount": rng.exponential(100, n),
        "hour_of_day": rng.integers(0, 24, n),
        "day_of_week": rng.integers(0, 7, n),
        "merchant_category": rng.choice(["grocery", "online", "travel"], n),
        "distance_from_home_km": rng.exponential(30, n),
        "is_foreign_transaction": rng.integers(0, 2, n),
        "transaction_count_last_1h": rng.integers(1, 10, n),
        "account_age_days": rng.integers(30, 3650, n),
        "is_fraud": rng.integers(0, 2, n),
    })


def test_fit_transform_adds_derived_features():
    df = make_df()
    fe = FeatureEngineer()
    result = fe.fit_transform(df)
    assert "log_amount" in result.columns
    assert "is_night" in result.columns
    assert "is_weekend" in result.columns
    assert "amount_per_velocity" in result.columns
    assert "high_distance" in result.columns


def test_transform_requires_fit():
    fe = FeatureEngineer()
    with pytest.raises(RuntimeError, match="fitted"):
        fe.transform(make_df())


def test_no_nulls_after_transform():
    df = make_df()
    fe = FeatureEngineer()
    result = fe.fit_transform(df)
    assert not result.isnull().any().any()


def test_transform_aligns_categories():
    train_df = make_df(200)
    fe = FeatureEngineer()
    fe.fit_transform(train_df)

    test_df = make_df(10)
    test_df["merchant_category"] = "grocery"
    result = fe.transform(test_df)
    assert not result.isnull().any().any()
