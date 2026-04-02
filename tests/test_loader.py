import pandas as pd
import pytest

from src.data.loader import DataLoader


def make_valid_df():
    return pd.DataFrame({
        "transaction_id": ["TXN0000001"],
        "amount": [150.0],
        "hour_of_day": [14],
        "day_of_week": [2],
        "merchant_category": ["grocery"],
        "distance_from_home_km": [5.0],
        "is_foreign_transaction": [0],
        "transaction_count_last_1h": [1],
        "account_age_days": [365],
        "is_fraud": [0],
    })


def test_validate_passes_on_valid_data(tmp_path):
    df = make_valid_df()
    path = tmp_path / "transactions.csv"
    df.to_csv(path, index=False)
    loader = DataLoader(path)
    result = loader.load()
    assert len(result) == 1


def test_validate_raises_on_missing_column(tmp_path):
    df = make_valid_df().drop(columns=["amount"])
    path = tmp_path / "transactions.csv"
    df.to_csv(path, index=False)
    loader = DataLoader(path)
    with pytest.raises(ValueError, match="missing required columns"):
        loader.load()


def test_validate_raises_on_single_class(tmp_path):
    df = make_valid_df()
    df = pd.concat([df] * 5, ignore_index=True)
    path = tmp_path / "transactions.csv"
    df.to_csv(path, index=False)
    loader = DataLoader(path)
    with pytest.raises(ValueError, match="both classes"):
        loader.load()


def test_file_not_found():
    loader = DataLoader("/nonexistent/path.csv")
    with pytest.raises(FileNotFoundError):
        loader.load()
