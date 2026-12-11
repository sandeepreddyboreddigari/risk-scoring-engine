"""Train a lightweight fraud/risk classification model and save it to disk."""

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

MODEL_PATH = "model.joblib"
FEATURE_COLUMNS = [
    "amount",
    "hour_of_day",
    "is_new_device",
    "is_international",
    "txns_last_hour",
    "account_age_days",
]


def generate_synthetic_data(n_samples: int = 3000, seed: int = 42) -> pd.DataFrame:
    """Create realistic synthetic transaction data for training."""
    rng = np.random.default_rng(seed)

    amount = rng.exponential(scale=8000, size=n_samples).clip(50, 250000)
    hour_of_day = rng.integers(0, 24, size=n_samples)
    is_new_device = rng.binomial(1, 0.15, size=n_samples)
    is_international = rng.binomial(1, 0.10, size=n_samples)
    txns_last_hour = rng.poisson(lam=1.5, size=n_samples).clip(1, 15)
    account_age_days = rng.integers(1, 1500, size=n_samples)

    # Risk probability driven by realistic fraud signals
    risk_logit = (
        -3.5
        + 0.00003 * amount
        + 1.4 * is_new_device
        + 1.6 * is_international
        + 0.35 * np.maximum(0, txns_last_hour - 3)
        + 1.1 * ((hour_of_day >= 0) & (hour_of_day <= 5)).astype(int)
        - 0.0012 * account_age_days
    )
    prob = 1 / (1 + np.exp(-risk_logit))
    is_fraud = rng.binomial(1, prob)

    return pd.DataFrame(
        {
            "amount": np.round(amount, 2),
            "hour_of_day": hour_of_day,
            "is_new_device": is_new_device,
            "is_international": is_international,
            "txns_last_hour": txns_last_hour,
            "account_age_days": account_age_days,
            "is_fraud": is_fraud,
        }
    )


def train() -> None:
    df = generate_synthetic_data()
    X = df[FEATURE_COLUMNS]
    y = df["is_fraud"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=100, max_depth=8, random_state=42, class_weight="balanced"
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print("Model Evaluation:\n")
    print(classification_report(y_test, y_pred))

    joblib.dump(model, MODEL_PATH)
    print(f"Saved trained model to {MODEL_PATH}")


if __name__ == "__main__":
    train()
