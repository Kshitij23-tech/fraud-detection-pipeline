"""Exploratory data analysis for the PaySim payment fraud dataset."""

# ==============================================================================
# Imports
# ==============================================================================
from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ==============================================================================
# Config
# ==============================================================================
RANDOM_SEED: int = 42
DATA_PATH: Path = Path("data/raw/paysim.csv")
REPORTS_DIR: Path = Path("reports")

# Read only required columns with compact dtypes to keep memory usage low on 6.3M rows.
CSV_DTYPES: Dict[str, str] = {
    "step": "int32",
    "type": "category",
    "amount": "float64",
    "oldbalanceOrg": "float64",
    "newbalanceOrig": "float64",
    "oldbalanceDest": "float64",
    "newbalanceDest": "float64",
    "isFraud": "int8",
    "isFlaggedFraud": "int8",
}


# ==============================================================================
# Functions
# ==============================================================================
def load_dataset(path: Path) -> pd.DataFrame:
    """Load the PaySim CSV using compact column dtypes."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")
    return pd.read_csv(path, usecols=list(CSV_DTYPES.keys()), dtype=CSV_DTYPES)


def summarize_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Print dataset size, fraud rate, type breakdown, and amount statistics."""
    total_rows = len(df)
    fraud_count = int(df["isFraud"].sum())
    fraud_rate = fraud_count / total_rows

    print(f"Total rows: {total_rows:,}")
    print(f"Step range: {int(df['step'].min())} to {int(df['step'].max())} hours")
    print(f"Fraud rows: {fraud_count:,} ({fraud_rate:.4%})")

    # Group by transaction type to confirm which channels actually carry fraud.
    type_summary = (
        df.groupby("type", observed=False)["isFraud"]
        .agg(total_txns="count", fraud_count="sum", fraud_rate="mean")
        .sort_values("fraud_count", ascending=False)
    )
    print("\nFraud by transaction type (fraud only occurs in TRANSFER and CASH_OUT):")
    print(type_summary.to_string())

    # Compare transaction amounts for legitimate vs fraudulent activity.
    amount_stats = df.groupby("isFraud")["amount"].describe()
    amount_stats.index = ["Normal (0)", "Fraud (1)"]
    print("\nAmount statistics (Normal vs Fraud):")
    print(amount_stats.to_string())

    # Inspect step buckets so time-based train/val/test splits have enough fraud rows.
    print("\nTime-split fraud distribution:")
    for label, mask in [
        ("Steps 1-500 (train fit)", df["step"] <= 500),
        ("Steps 501-600 (val)", (df["step"] > 500) & (df["step"] <= 600)),
        ("Steps 601+ (test)", df["step"] > 600),
    ]:
        subset = df.loc[mask, "isFraud"]
        print(f"  {label}: {len(subset):,} rows, {int(subset.sum()):,} fraud ({subset.mean():.4%})")

    return type_summary, amount_stats


def plot_fraud_by_type(type_summary: pd.DataFrame, output_path: Path) -> None:
    """Save a bar chart of fraud counts across transaction types."""
    fig, ax = plt.subplots(figsize=(8, 4.8))
    colors = ["#d62728" if c > 0 else "#7f7f7f" for c in type_summary["fraud_count"]]
    bars = ax.bar(type_summary.index.astype(str), type_summary["fraud_count"], color=colors)

    ax.set_title("PaySim Fraud Count by Transaction Type", fontsize=13, fontweight="bold")
    ax.set_xlabel("Transaction Type")
    ax.set_ylabel("Fraud Transaction Count")
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for bar, count, rate in zip(bars, type_summary["fraud_count"], type_summary["fraud_rate"]):
        label = f"{int(count):,}\n({rate:.2%})" if count > 0 else "0"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            label,
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax.set_ylim(0, type_summary["fraud_count"].max() * 1.18)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_fraud_by_hour(df: pd.DataFrame, output_path: Path) -> None:
    """Save a chart of fraud counts and fraud rate by hour of day (step % 24)."""
    hours = df["step"] % 24
    hourly = (
        pd.DataFrame({"hour": hours, "isFraud": df["isFraud"]})
        .groupby("hour")["isFraud"]
        .agg(total_txns="count", fraud_count="sum", fraud_rate="mean")
        .reindex(range(24), fill_value=0)
    )

    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax1.bar(hourly.index, hourly["fraud_count"], color="#1f77b4", alpha=0.75, label="Fraud Count")
    ax1.set_xlabel("Hour of Day (step % 24)")
    ax1.set_ylabel("Fraud Count", color="#1f77b4")
    ax1.tick_params(axis="y", labelcolor="#1f77b4")
    ax1.set_xticks(range(24))
    ax1.grid(axis="y", linestyle="--", alpha=0.3)

    # Overlay fraud rate because transaction volume drops overnight while fraud persists.
    ax2 = ax1.twinx()
    ax2.plot(
        hourly.index,
        hourly["fraud_rate"] * 100,
        color="#d62728",
        marker="o",
        linewidth=2,
        label="Fraud Rate (%)",
    )
    ax2.set_ylabel("Fraud Rate (%)", color="#d62728")
    ax2.tick_params(axis="y", labelcolor="#d62728")

    ax1.set_title("PaySim Fraud Count and Fraud Rate by Hour of Day", fontsize=13, fontweight="bold")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


# ==============================================================================
# Main
# ==============================================================================
def main() -> None:
    """Run exploratory data analysis and save plots to reports/."""
    np.random.seed(RANDOM_SEED)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_dataset(DATA_PATH)
    type_summary, _ = summarize_dataset(df)

    plot_fraud_by_type(type_summary, REPORTS_DIR / "eda_fraud_by_type.png")
    plot_fraud_by_hour(df, REPORTS_DIR / "eda_fraud_by_hour.png")
    print(f"\nSaved EDA charts to {REPORTS_DIR}/")


if __name__ == "__main__":
    main()
