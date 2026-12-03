"""Build a 20,000-row sample batch from the test period for scoring demos."""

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
RAW_DATA_PATH: Path = Path("data/raw/paysim.csv")
OUT_PATH: Path = Path("data/incoming/incoming_transactions.csv")
TEST_START_STEP: int = 601
SAMPLE_SIZE: int = 20_000


# ==============================================================================
# Functions
# ==============================================================================
def build_incoming_batch(
    raw_path: Path,
    out_path: Path,
    test_start_step: int,
    sample_size: int,
    seed: int,
) -> pd.DataFrame:
    """Sample transactions from the test period (steps 601+) and save to CSV."""
    if not raw_path.exists():
        raise FileNotFoundError(f"Dataset not found at {raw_path}")

    df = pd.read_csv(raw_path)
    test_period = df[df["step"] >= test_start_step]
    n_rows = min(sample_size, len(test_period))

    batch = test_period.sample(n=n_rows, random_state=seed).sort_values("step")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    batch.to_csv(out_path, index=False)
    return batch


# ==============================================================================
# Main
# ==============================================================================
def main() -> None:
    """Create the incoming demo batch and print a short summary."""
    np.random.seed(RANDOM_SEED)
    batch = build_incoming_batch(
        RAW_DATA_PATH, OUT_PATH, TEST_START_STEP, SAMPLE_SIZE, RANDOM_SEED
    )

    fraud_count = int(batch["isFraud"].sum()) if "isFraud" in batch.columns else 0
    print(f"Wrote {len(batch):,} rows to {OUT_PATH}")
    print(f"Fraud rows in batch: {fraud_count:,} ({fraud_count / len(batch):.4%})")
    print("Transaction types in batch:")
    print(batch["type"].value_counts().to_string())


if __name__ == "__main__":
    main()
