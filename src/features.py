"""Feature engineering for PaySim payment fraud detection."""

# ==============================================================================
# Imports
# ==============================================================================
from pathlib import Path

import numpy as np
import pandas as pd

# ==============================================================================
# Config
# ==============================================================================
RANDOM_SEED: int = 42
DATA_PATH: Path = Path("data/raw/paysim.csv")

# EDA shows 100% of fraud occurs in TRANSFER and CASH_OUT; drop other types.
ALLOWED_TYPES: tuple[str, ...] = ("TRANSFER", "CASH_OUT")

# Never include nameOrig, nameDest (high-cardinality IDs that do not generalize),
# isFlaggedFraud (leaky rule-based flag), or raw step (would shift across time splits).
FEATURE_COLUMNS: list[str] = [
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "errorBalanceOrig",
    "errorBalanceDest",
    "origEmptied",
    "destWasEmpty",
    "amtToBalance",
    "hour",
    "type_TRANSFER",
]


# ==============================================================================
# Functions
# ==============================================================================
def filter_relevant_types(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only TRANSFER and CASH_OUT rows where fraud can occur."""
    return df[df["type"].isin(ALLOWED_TYPES)].copy()


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Filter to TRANSFER/CASH_OUT and add fraud-domain engineered features."""
    featured = filter_relevant_types(df)

    # Discrepancy between expected and actual origin balance after debit;
    # non-zero values capture PaySim balance-update anomalies common in fraud.
    featured["errorBalanceOrig"] = (
        featured["newbalanceOrig"] + featured["amount"] - featured["oldbalanceOrg"]
    )

    # Discrepancy between expected and actual destination balance after credit;
    # mule/cash-out targets in PaySim frequently fail to increment as expected.
    featured["errorBalanceDest"] = (
        featured["oldbalanceDest"] + featured["amount"] - featured["newbalanceDest"]
    )

    # Flag accounts that held funds before the transaction and ended at zero balance,
    # capturing classic account-draining behavior.
    featured["origEmptied"] = (
        (featured["oldbalanceOrg"] > 0) & (featured["newbalanceOrig"] == 0)
    ).astype(np.int8)

    # Flag destination accounts with zero prior balance, common for newly created mule accounts.
    featured["destWasEmpty"] = (featured["oldbalanceDest"] == 0).astype(np.int8)

    # Ratio of transaction amount to available origin balance (+1 avoids division by zero);
    # values around 1.0 or higher signal full-balance sweeps or overdraft-like anomalies.
    featured["amtToBalance"] = featured["amount"] / (featured["oldbalanceOrg"] + 1.0)

    # Hour of day (0-23) extracted from simulation step; overnight hours show higher fraud rates.
    featured["hour"] = (featured["step"] % 24).astype(np.int8)

    # Binary encoding for TRANSFER vs CASH_OUT after filtering to those two types.
    featured["type_TRANSFER"] = (featured["type"] == "TRANSFER").astype(np.int8)

    return featured


# ==============================================================================
# Main
# ==============================================================================
def main() -> None:
    """Smoke-test feature engineering on the raw PaySim dataset."""
    np.random.seed(RANDOM_SEED)
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")

    use_cols = [
        "step",
        "type",
        "amount",
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest",
        "isFraud",
    ]
    raw_df = pd.read_csv(DATA_PATH, usecols=use_cols)
    featured_df = engineer_features(raw_df)

    print(f"Raw rows: {len(raw_df):,}")
    print(f"Filtered TRANSFER/CASH_OUT rows: {len(featured_df):,}")
    print(f"Fraud rows retained: {int(featured_df['isFraud'].sum()):,}")
    print(f"Model features ({len(FEATURE_COLUMNS)}): {FEATURE_COLUMNS}")


if __name__ == "__main__":
    main()
