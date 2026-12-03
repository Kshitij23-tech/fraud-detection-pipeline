"""Score new transaction batches and generate a daily fraud report."""

# ==============================================================================
# Imports
# ==============================================================================
import argparse
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.features import ALLOWED_TYPES, engineer_features

# ==============================================================================
# Config
# ==============================================================================
RANDOM_SEED: int = 42
DEFAULT_INPUT_PATH: Path = Path("data/incoming/incoming_transactions.csv")
DEFAULT_MODEL_PATH: Path = Path("models/fraud_model.joblib")
DEFAULT_OUTPUT_DIR: Path = Path("reports")


# ==============================================================================
# Functions
# ==============================================================================
def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for batch scoring."""
    parser = argparse.ArgumentParser(
        description="Score a CSV of transactions and write a daily fraud report."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help="Path to the incoming transactions CSV file.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Path to the saved joblib model bundle.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where scored CSV, chart, and Markdown summary are written.",
    )
    return parser.parse_args()


def score_transactions(
    raw_df: pd.DataFrame,
    bundle: dict[str, Any],
) -> pd.DataFrame:
    """Add risk_score and is_flagged columns to incoming transactions."""
    model = bundle["model"]
    features: list[str] = bundle["features"]
    threshold: float = float(bundle["threshold"])

    scored = raw_df.copy()
    scored["risk_score"] = 0.0

    # Score only TRANSFER and CASH_OUT rows; other channels carry 0% PaySim fraud.
    eligible_mask = scored["type"].isin(ALLOWED_TYPES)
    if eligible_mask.any():
        featured = engineer_features(scored.loc[eligible_mask])
        probs = model.predict_proba(featured[features])[:, 1]
        scored.loc[eligible_mask, "risk_score"] = probs

    scored["is_flagged"] = (scored["risk_score"] >= threshold).astype(np.int8)
    return scored


def plot_flagged_by_type(scored_df: pd.DataFrame, output_path: Path) -> None:
    """Save a bar chart showing flagged transaction counts by transaction type."""
    flagged = scored_df[scored_df["is_flagged"] == 1]
    type_counts = (
        flagged["type"].value_counts().reindex(scored_df["type"].unique(), fill_value=0)
    )
    type_counts = type_counts.sort_values(ascending=False)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(type_counts.index.astype(str), type_counts.values, color="#d62728")
    ax.set_title("Flagged Transactions by Type", fontsize=13, fontweight="bold")
    ax.set_xlabel("Transaction Type")
    ax.set_ylabel("Flagged Count")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    max_val = int(type_counts.max()) if len(type_counts) > 0 else 0
    for bar, val in zip(bars, type_counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{int(val):,}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax.set_ylim(0, max(max_val * 1.18, 1))
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def write_daily_summary(
    scored_df: pd.DataFrame,
    input_path: Path,
    bundle: dict[str, Any],
    elapsed_seconds: float,
    output_path: Path,
) -> None:
    """Write a concise Markdown daily report summarizing flagged transactions."""
    rows_scored = len(scored_df)
    flagged_df = scored_df[scored_df["is_flagged"] == 1]
    rows_flagged = len(flagged_df)
    total_amount_flagged = float(flagged_df["amount"].sum()) if rows_flagged > 0 else 0.0
    threshold = float(bundle["threshold"])
    model_name = bundle.get("model_name", "unknown")

    lines = [
        "# Daily Fraud Scoring Report",
        "",
        f"- **Input file:** `{input_path}`",
        f"- **Model:** `{model_name}`",
        f"- **Decision threshold:** `{threshold:.4f}`",
        f"- **Scoring runtime:** `{elapsed_seconds:.3f}s`",
        f"- **Rows scored:** {rows_scored:,}",
        f"- **Rows flagged:** {rows_flagged:,} ({(rows_flagged / rows_scored):.2%})",
        f"- **Total amount flagged:** {total_amount_flagged:,.2f}",
    ]

    if "isFraud" in scored_df.columns:
        y_true = scored_df["isFraud"].astype(int)
        y_pred = scored_df["is_flagged"].astype(int)
        total_fraud = int(y_true.sum())
        caught = int(((y_true == 1) & (y_pred == 1)).sum())
        missed = int(((y_true == 1) & (y_pred == 0)).sum())
        false_positives = int(((y_true == 0) & (y_pred == 1)).sum())
        batch_precision = caught / rows_flagged if rows_flagged > 0 else 0.0
        batch_recall = caught / total_fraud if total_fraud > 0 else 0.0

        lines.extend(
            [
                "",
                "## Ground-Truth Check (`isFraud` present)",
                "",
                f"- **Real frauds in batch:** {total_fraud:,}",
                f"- **Real frauds caught (TP):** {caught:,}",
                f"- **Missed frauds (FN):** {missed:,}",
                f"- **False alerts (FP):** {false_positives:,}",
                f"- **Batch precision:** {batch_precision:.4f}",
                f"- **Batch recall:** {batch_recall:.4f}",
            ]
        )

    top_10 = scored_df.sort_values("risk_score", ascending=False).head(10)
    display_cols = [
        col
        for col in [
            "step",
            "type",
            "amount",
            "nameOrig",
            "nameDest",
            "risk_score",
            "is_flagged",
            "isFraud",
        ]
        if col in top_10.columns
    ]

    lines.extend(["", "## Top 10 Riskiest Transactions", ""])
    lines.append("| " + " | ".join(display_cols) + " |")
    lines.append("| " + " | ".join("---" for _ in display_cols) + " |")
    for _, row in top_10[display_cols].iterrows():
        formatted = []
        for col in display_cols:
            val = row[col]
            if col == "amount":
                formatted.append(f"{float(val):,.2f}")
            elif col == "risk_score":
                formatted.append(f"{float(val):.4f}")
            else:
                formatted.append(str(val))
        lines.append("| " + " | ".join(formatted) + " |")

    lines.append("")
    output_path.write_text("\n".join(lines), encoding="utf-8")


# ==============================================================================
# Main
# ==============================================================================
def main() -> None:
    """Load the trained model, score incoming transactions, and write reports."""
    np.random.seed(RANDOM_SEED)
    args = parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Input CSV not found at {args.input}")
    if not args.model.exists():
        raise FileNotFoundError(f"Model bundle not found at {args.model}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    bundle = joblib.load(args.model)
    raw_df = pd.read_csv(args.input)

    start_time = time.perf_counter()
    scored_df = score_transactions(raw_df, bundle)
    elapsed_seconds = time.perf_counter() - start_time

    scored_csv_path = args.output_dir / "scored_transactions.csv"
    chart_path = args.output_dir / "flagged_by_type.png"
    summary_path = args.output_dir / "daily_report.md"

    scored_df.to_csv(scored_csv_path, index=False)
    plot_flagged_by_type(scored_df, chart_path)
    write_daily_summary(scored_df, args.input, bundle, elapsed_seconds, summary_path)

    rows_flagged = int(scored_df["is_flagged"].sum())
    print(f"Scored {len(scored_df):,} rows in {elapsed_seconds:.3f}s")
    print(f"Flagged {rows_flagged:,} transactions (amount={scored_df.loc[scored_df['is_flagged'] == 1, 'amount'].sum():,.2f})")
    print(f"Wrote {scored_csv_path}, {chart_path}, and {summary_path}")


if __name__ == "__main__":
    main()
