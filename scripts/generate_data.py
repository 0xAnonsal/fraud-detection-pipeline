"""
Synthetic fraud transaction dataset generator.
Produces a realistic, imbalanced dataset (~0.5% fraud rate).
"""

import numpy as np
import pandas as pd
from pathlib import Path

RANDOM_SEED = 42


def generate_transactions(n_samples: int = 100_000, fraud_rate: float = 0.005) -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_SEED)
    n_fraud = int(n_samples * fraud_rate)
    n_legit = n_samples - n_fraud

    merchant_categories = ["grocery", "electronics", "restaurant", "gas", "online", "travel", "pharmacy"]

    def make_transactions(n: int, is_fraud: bool) -> pd.DataFrame:
        if is_fraud:
            amount = rng.exponential(scale=400, size=n).clip(10, 5000)
            hour = rng.choice(np.concatenate([np.arange(0, 6), np.arange(22, 24)]), size=n)
            distance_from_home = rng.exponential(scale=150, size=n).clip(0, 2000)
            is_foreign = rng.choice([0, 1], size=n, p=[0.3, 0.7])
            tx_count_1h = rng.integers(3, 15, size=n)
            merchant_cat = rng.choice(["online", "electronics", "travel"], size=n)
        else:
            amount = rng.exponential(scale=80, size=n).clip(1, 2000)
            hour = rng.integers(7, 22, size=n)
            distance_from_home = rng.exponential(scale=20, size=n).clip(0, 500)
            is_foreign = rng.choice([0, 1], size=n, p=[0.95, 0.05])
            tx_count_1h = rng.integers(1, 4, size=n)
            merchant_cat = rng.choice(merchant_categories, size=n)

        return pd.DataFrame({
            "amount": np.round(amount, 2),
            "hour_of_day": hour,
            "day_of_week": rng.integers(0, 7, size=n),
            "merchant_category": merchant_cat,
            "distance_from_home_km": np.round(distance_from_home, 2),
            "is_foreign_transaction": is_foreign,
            "transaction_count_last_1h": tx_count_1h,
            "account_age_days": rng.integers(30, 3650, size=n),
            "is_fraud": int(is_fraud),
        })

    df = pd.concat([make_transactions(n_legit, False), make_transactions(n_fraud, True)], ignore_index=True)
    df = df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
    df.insert(0, "transaction_id", [f"TXN{str(i).zfill(7)}" for i in range(len(df))])
    return df


if __name__ == "__main__":
    output_path = Path(__file__).parent.parent / "data" / "transactions.csv"
    output_path.parent.mkdir(exist_ok=True)
    df = generate_transactions()
    df.to_csv(output_path, index=False)
    fraud_count = df["is_fraud"].sum()
    print(f"Generated {len(df):,} transactions — {fraud_count} fraud ({fraud_count/len(df)*100:.2f}%)")
    print(f"Saved to {output_path}")
