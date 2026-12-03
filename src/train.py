"""Train and evaluate fraud detection models with time-based splits."""

# ==============================================================================
# Imports
# ==============================================================================
import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.features import FEATURE_COLUMNS, engineer_features

# ==============================================================================
# Config
# ==============================================================================
RANDOM_SEED: int = 42
DATA_PATH: Path = Path("data/raw/paysim.csv")
MODEL_PATH: Path = Path("models/fraud_model.joblib")
REPORTS_DIR: Path = Path("reports")
METRICS_PATH: Path = REPORTS_DIR / "metrics.json"
PR_CURVES_PATH: Path = REPORTS_DIR / "pr_curves.png"
IMPORTANCE_PATH: Path = REPORTS_DIR / "feature_importance.png"

# Time-based split boundaries (in 1-hour steps):
# Steps 1-500 fit models, 501-600 tune decision thresholds, 601+ evaluate future performance.
VAL_START_STEP: int = 501
TEST_START_STEP: int = 601

# Logistic Regression and Random Forest train on all fraud rows plus a fixed-size
# sample of normal rows to keep training fast without discarding rare positives.
NORMAL_SAMPLE_SIZE: int = 200_000
TARGET_PRECISION: float = 0.90

MODEL_LABELS: dict[str, str] = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
}


# ==============================================================================
# Functions
# ==============================================================================
def load_and_prepare_data(path: Path) -> pd.DataFrame:
    """Load PaySim columns needed for modeling and apply feature engineering."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")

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
    dtypes = {
        "step": "int32",
        "type": "category",
        "amount": "float64",
        "oldbalanceOrg": "float64",
        "newbalanceOrig": "float64",
        "oldbalanceDest": "float64",
        "newbalanceDest": "float64",
        "isFraud": "int8",
    }
    raw_df = pd.read_csv(path, usecols=use_cols, dtype=dtypes)
    return engineer_features(raw_df)


def split_by_time(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split data chronologically into train-fit, validation, and future test sets.

    A time-based split prevents future leakage and mirrors production deployment,
    where a model trained on past transactions must score unseen future periods.
    """
    train_fit = df[df["step"] < VAL_START_STEP].copy()
    val = df[(df["step"] >= VAL_START_STEP) & (df["step"] < TEST_START_STEP)].copy()
    test = df[df["step"] >= TEST_START_STEP].copy()
    return train_fit, val, test


def sample_for_baseline_models(
    train_fit: pd.DataFrame,
    normal_sample_size: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.Series]:
    """Keep all fraud rows and downsample normal rows for LR and Random Forest."""
    fraud_rows = train_fit[train_fit["isFraud"] == 1]
    normal_rows = train_fit[train_fit["isFraud"] == 0]
    n_normal = min(normal_sample_size, len(normal_rows))
    sampled_normal = normal_rows.sample(n=n_normal, random_state=seed)

    combined = pd.concat([fraud_rows, sampled_normal], axis=0).sample(
        frac=1.0, random_state=seed
    )
    return combined[FEATURE_COLUMNS], combined["isFraud"]


def select_threshold(
    y_true: pd.Series,
    y_prob: np.ndarray,
    min_precision: float,
) -> tuple[float, float, float, bool]:
    """Pick the threshold on validation giving highest recall with precision >= min_precision."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    # precision_recall_curve returns one extra (precision=1, recall=0) sentinel at the end.
    p = precision[:-1]
    r = recall[:-1]

    valid_mask = p >= min_precision
    if np.any(valid_mask):
        valid_indices = np.where(valid_mask)[0]
        # Maximize recall; break ties in favor of higher precision.
        best_idx = valid_indices[np.lexsort((p[valid_indices], r[valid_indices]))[-1]]
        return float(thresholds[best_idx]), float(p[best_idx]), float(r[best_idx]), True

    # Fallback if a model never reaches the target precision: maximize F1 on validation.
    denom = p + r
    f1 = np.where(denom > 0, 2 * p * r / denom, 0.0)
    best_idx = int(np.argmax(f1))
    return float(thresholds[best_idx]), float(p[best_idx]), float(r[best_idx]), False


def evaluate_at_threshold(
    y_true: pd.Series,
    y_prob: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Compute PR-AUC, precision, recall, and confusion matrix without accuracy."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0

    return {
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "precision": precision,
        "recall": recall,
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def extract_feature_importance(model: Any, feature_names: list[str]) -> pd.Series:
    """Extract feature importance scores from tree-based or linear models."""
    if hasattr(model, "feature_importances_"):
        scores = model.feature_importances_
    elif hasattr(model, "named_steps") and "clf" in model.named_steps:
        scores = np.abs(model.named_steps["clf"].coef_[0])
    else:
        raise ValueError("Model does not expose feature importances or coefficients.")
    return pd.Series(scores, index=feature_names).sort_values(ascending=True)


def plot_pr_curves(
    y_test: pd.Series,
    test_probs: dict[str, np.ndarray],
    test_metrics: dict[str, dict[str, Any]],
    output_path: Path,
) -> None:
    """Plot test-set Precision-Recall curves for all three models."""
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    styles = {
        "logistic_regression": {"color": "#7f7f7f", "linestyle": "-", "linewidth": 2.2},
        "xgboost": {"color": "#d62728", "linestyle": "-", "linewidth": 2.4},
        "random_forest": {"color": "#1f77b4", "linestyle": "--", "linewidth": 2.2},
    }

    for key in ["logistic_regression", "xgboost", "random_forest"]:
        prob = test_probs[key]
        precision, recall, _ = precision_recall_curve(y_test, prob)
        pr_auc = test_metrics[key]["pr_auc"]
        ax.plot(
            recall,
            precision,
            label=f"{MODEL_LABELS[key]} (PR-AUC = {pr_auc:.4f})",
            **styles[key],
        )

    baseline = float(y_test.mean())
    ax.axhline(
        baseline,
        linestyle="--",
        color="#444444",
        linewidth=1.2,
        label=f"No-skill baseline ({baseline:.4f})",
    )
    ax.set_title("Test-Set Precision-Recall Curves (Steps 601+)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, 1.02)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower left")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_feature_importance(
    importances: pd.Series,
    best_model_name: str,
    output_path: Path,
) -> None:
    """Plot a horizontal bar chart of the best model's feature importances."""
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    bars = ax.barh(importances.index, importances.values, color="#1f77b4")

    ax.set_title(
        f"Feature Importance — {MODEL_LABELS[best_model_name]}",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xlabel("Importance Score")
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    max_val = float(importances.max()) if len(importances) > 0 else 1.0
    for bar, val in zip(bars, importances.values):
        ax.text(
            val + max_val * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}",
            va="center",
            fontsize=8.5,
        )

    ax.set_xlim(0, max_val * 1.16)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


# ==============================================================================
# Main
# ==============================================================================
def main() -> None:
    """Run feature prep, time-split training, threshold tuning, and evaluation."""
    np.random.seed(RANDOM_SEED)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading and engineering features...")
    df = load_and_prepare_data(DATA_PATH)
    train_fit, val_df, test_df = split_by_time(df)

    print(
        f"Split sizes (TRANSFER + CASH_OUT only):\n"
        f"  Train fit (steps < {VAL_START_STEP}): {len(train_fit):,} rows, "
        f"{int(train_fit['isFraud'].sum()):,} fraud\n"
        f"  Val       (steps {VAL_START_STEP}-{TEST_START_STEP - 1}): {len(val_df):,} rows, "
        f"{int(val_df['isFraud'].sum()):,} fraud\n"
        f"  Test      (steps {TEST_START_STEP}+): {len(test_df):,} rows, "
        f"{int(test_df['isFraud'].sum()):,} fraud"
    )

    X_train_full = train_fit[FEATURE_COLUMNS]
    y_train_full = train_fit["isFraud"]
    X_train_sampled, y_train_sampled = sample_for_baseline_models(
        train_fit, NORMAL_SAMPLE_SIZE, RANDOM_SEED
    )

    X_val = val_df[FEATURE_COLUMNS]
    y_val = val_df["isFraud"]
    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df["isFraud"]

    # Class imbalance weight for XGBoost on the full train-fit split.
    n_pos = int(y_train_full.sum())
    n_neg = len(y_train_full) - n_pos
    scale_pos_weight = n_neg / n_pos

    models: dict[str, tuple[Any, pd.DataFrame, pd.Series]] = {
        "logistic_regression": (
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        LogisticRegression(
                            class_weight="balanced",
                            max_iter=1000,
                            random_state=RANDOM_SEED,
                        ),
                    ),
                ]
            ),
            X_train_sampled,
            y_train_sampled,
        ),
        "random_forest": (
            RandomForestClassifier(
                n_estimators=200,
                max_depth=16,
                min_samples_leaf=5,
                class_weight="balanced",
                n_jobs=-1,
                random_state=RANDOM_SEED,
            ),
            X_train_sampled,
            y_train_sampled,
        ),
        "xgboost": (
            XGBClassifier(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.08,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=scale_pos_weight,
                eval_metric="aucpr",
                tree_method="hist",
                n_jobs=-1,
                random_state=RANDOM_SEED,
            ),
            X_train_full,
            y_train_full,
        ),
    }

    trained_models: dict[str, Any] = {}
    val_metrics: dict[str, dict[str, Any]] = {}
    test_metrics: dict[str, dict[str, Any]] = {}
    test_probs: dict[str, np.ndarray] = {}

    for name, (model, X_tr, y_tr) in models.items():
        print(f"\nTraining {MODEL_LABELS[name]} on {len(X_tr):,} rows ({int(y_tr.sum()):,} fraud)...")
        model.fit(X_tr, y_tr)
        trained_models[name] = model

        val_prob = model.predict_proba(X_val)[:, 1]
        val_pr_auc = float(average_precision_score(y_val, val_prob))
        threshold, val_prec, val_rec, met_target = select_threshold(
            y_val, val_prob, TARGET_PRECISION
        )

        test_prob = model.predict_proba(X_test)[:, 1]
        test_eval = evaluate_at_threshold(y_test, test_prob, threshold)

        val_metrics[name] = {
            "pr_auc": val_pr_auc,
            "threshold": threshold,
            "precision_at_threshold": val_prec,
            "recall_at_threshold": val_rec,
            "met_precision_target": met_target,
        }
        test_metrics[name] = test_eval
        test_probs[name] = test_prob

        cm = test_eval["confusion_matrix"]
        print(
            f"  Val PR-AUC: {val_pr_auc:.4f} | Chosen threshold: {threshold:.4f} "
            f"(val prec={val_prec:.4f}, val rec={val_rec:.4f}, target_met={met_target})"
        )
        print(
            f"  Test PR-AUC: {test_eval['pr_auc']:.4f} | Test Precision: {test_eval['precision']:.4f} | "
            f"Test Recall: {test_eval['recall']:.4f}"
        )
        print(f"  Test Confusion Matrix: TN={cm['tn']:,}, FP={cm['fp']:,}, FN={cm['fn']:,}, TP={cm['tp']:,}")

    # Select best model strictly using validation PR-AUC so test data stays untouched during selection.
    best_name = max(val_metrics, key=lambda k: val_metrics[k]["pr_auc"])
    best_model = trained_models[best_name]
    best_threshold = val_metrics[best_name]["threshold"]

    print(f"\nBest model (by validation PR-AUC): {MODEL_LABELS[best_name]}")
    print(f"Saved threshold: {best_threshold:.4f}")

    joblib.dump(
        {
            "model": best_model,
            "features": FEATURE_COLUMNS,
            "threshold": best_threshold,
            "model_name": best_name,
        },
        MODEL_PATH,
    )

    plot_pr_curves(y_test, test_probs, test_metrics, PR_CURVES_PATH)
    importances = extract_feature_importance(best_model, FEATURE_COLUMNS)
    plot_feature_importance(importances, best_name, IMPORTANCE_PATH)

    metrics_payload = {
        "dataset": {
            "total_filtered_rows": int(len(df)),
            "train_fit_rows": int(len(train_fit)),
            "train_fit_fraud": int(train_fit["isFraud"].sum()),
            "baseline_sample_rows": int(len(X_train_sampled)),
            "val_rows": int(len(val_df)),
            "val_fraud": int(val_df["isFraud"].sum()),
            "test_rows": int(len(test_df)),
            "test_fraud": int(test_df["isFraud"].sum()),
        },
        "target_precision": TARGET_PRECISION,
        "best_model": best_name,
        "best_threshold": best_threshold,
        "models": {
            name: {
                "validation": val_metrics[name],
                "test": test_metrics[name],
            }
            for name in models
        },
        "best_model_feature_importance": {
            feat: float(score) for feat, score in importances.sort_values(ascending=False).items()
        },
    }
    METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    print(f"Saved model bundle to {MODEL_PATH}")
    print(f"Saved metrics to {METRICS_PATH} and plots to {REPORTS_DIR}/")


if __name__ == "__main__":
    main()
