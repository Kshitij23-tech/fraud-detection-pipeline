# Payment Fraud Detection Pipeline

An end-to-end tabular machine learning pipeline for detecting fraudulent mobile-money transactions using time-based validation, domain-engineered balance features, imbalanced classification, and batch scoring.

## Problem

Payment fraud is rare (~0.13% of all transactions), which makes naive metrics like accuracy misleading and makes random train/test splits leak future transaction patterns. This project frames fraud detection as a precision-constrained ranking and thresholding problem:

1. Identify which transaction channels carry fraud risk.
2. Engineer domain features from account balances without leaking future data or unique account IDs.
3. Train imbalance-aware models on past time steps, tune a decision threshold on a chronological validation window to maintain at least **0.90 precision**, and evaluate on unseen future transactions.
4. Score incoming transaction batches from the command line and output a daily audit report.

## Dataset

- **Source:** [PaySim (Kaggle: `ealaxi/paysim1`)](https://www.kaggle.com/datasets/ealaxi/paysim1)
- **Nature:** **Synthetic** mobile-money transaction simulator dataset (not real banking records).
- **Size:** `6,362,620` rows across `743` hourly simulation steps (~31 days), with `8,213` fraudulent transactions (`0.1291%`).
- **Key finding from EDA:** 100% of fraud occurs in **`TRANSFER`** (`4,097` frauds / `532,909` txns, `0.77%`) and **`CASH_OUT`** (`4,116` frauds / `2,237,500` txns, `0.18%`). `PAYMENT`, `CASH_IN`, and `DEBIT` contain zero frauds.

![Fraud by Transaction Type](docs/eda_fraud_by_type.png)
![Fraud by Hour of Day](docs/eda_fraud_by_hour.png)

## Approach

### 1. Filtering & Feature Engineering (`src/features.py`)
- Retain only `TRANSFER` and `CASH_OUT` rows (`2,770,409` rows; all `8,213` frauds preserved).
- Drop `nameOrig` and `nameDest` (unique account IDs that do not generalize), `isFlaggedFraud` (leaky rule-based flag), and raw `step` as a model input (prevents distribution shift across future time windows).
- Engineer 7 domain features alongside the 5 numeric balance/amount columns (`12` total features):
  - `errorBalanceOrig`: `newbalanceOrig + amount - oldbalanceOrg`
  - `errorBalanceDest`: `oldbalanceDest + amount - newbalanceDest`
  - `origEmptied`: `1` when `oldbalanceOrg > 0` and `newbalanceOrig == 0`
  - `destWasEmpty`: `1` when `oldbalanceDest == 0`
  - `amtToBalance`: `amount / (oldbalanceOrg + 1)`
  - `hour`: `step % 24`
  - `type_TRANSFER`: `1` for `TRANSFER`, `0` for `CASH_OUT`

### 2. Chronological Split & Training (`src/train.py`)
- **Train fit (`steps 1–500`):** `2,645,779` rows (`5,561` fraud)
- **Validation (`steps 501–600`):** `81,080` rows (`1,052` fraud) — used to select the best model and tune the decision threshold for highest recall with **precision ≥ 0.90**
- **Test (`steps 601–743`):** `43,550` rows (`1,600` fraud) — held out strictly for final evaluation
- **Class imbalance handling:**
  - Logistic Regression (`StandardScaler` + `class_weight="balanced"`) and Random Forest (`class_weight="balanced"`) trained on all `5,561` fraud rows + `200,000` sampled normal rows (`205,561` rows total).
  - XGBoost (`scale_pos_weight = 474.77`) trained on all `2,645,779` train-fit rows.

## Results (Test Set: Steps 601+)

| Model | Val PR-AUC | Tuned Threshold | Test PR-AUC | Test Precision | Test Recall | Confusion Matrix (TN / FP / FN / TP) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Logistic Regression | 0.8962 | 0.9401 | 0.9298 | 0.9496 | 0.7544 | 41,886 / 64 / 393 / 1,207 |
| **Random Forest (Selected)** | **1.0000** | **0.4630** | **1.0000** | **0.9994** | **1.0000** | **41,949 / 1 / 0 / 1,600** |
| XGBoost | 0.9999 | 0.0007 | 1.0000 | 0.9715 | 1.0000 | 41,903 / 47 / 0 / 1,600 |

- **Best model:** **Random Forest** (highest validation PR-AUC `0.999998`, test PR-AUC `1.0000` (`0.9999996`), **test precision `0.9994`**, **test recall `1.0000`**, catching all `1,600` test frauds with `1` false positive).
- **Batch scoring demo (`20,000` rows from steps 601+):** scored in **`0.056s`**, flagging `311` transactions (`412,618,349.55` total amount) and catching `311/311` real frauds (`1.0000` precision, `1.0000` recall).

![Test-Set Precision-Recall Curves](docs/pr_curves.png)
![Random Forest Feature Importance](docs/feature_importance.png)
![Flagged Transactions by Type](docs/flagged_by_type.png)

## Setup & Run Commands (`fish` shell)

```fish
# 1. Create Python 3.12 environment and install dependencies
uv venv --python 3.12
source .venv/bin/activate.fish
uv pip install pandas numpy scikit-learn xgboost matplotlib joblib pyarrow kaggle six

# 2. Configure Kaggle credentials (never commit tokens) and download PaySim
#    Save your Kaggle API token to ~/.kaggle/access_token (chmod 600), or place ~/.kaggle/kaggle.json
kaggle datasets download -d ealaxi/paysim1 -p data/raw --unzip
mv data/raw/PS_*.csv data/raw/paysim.csv

# 3. Run the full pipeline from the project root
python -m src.eda
python -m src.features
python -m src.train
python -m src.make_incoming
python -m src.score --input data/incoming/incoming_transactions.csv
```

## Project Structure

```text
fraud-detection-pipeline/
├── data/
│   ├── raw/                  # Local PaySim CSV (gitignored)
│   ├── processed/            # Placeholder (gitignored)
│   └── incoming/             # Generated 20,000-row demo batch (gitignored)
├── docs/                     # Embedded plots for README
├── models/
│   └── fraud_model.joblib    # Saved Random Forest model, feature list, threshold
├── reports/
│   ├── metrics.json          # Validation and test metrics
│   ├── daily_report.md       # Batch scoring summary
│   ├── scored_transactions.csv
│   └── *.png                 # EDA, PR curve, feature importance, and batch charts
├── src/
│   ├── __init__.py
│   ├── eda.py                # Exploratory analysis and EDA charts
│   ├── features.py           # Type filtering and domain feature engineering
│   ├── train.py              # Time-split training, threshold tuning, evaluation
│   ├── make_incoming.py      # 20,000-row test-period sample generator
│   └── score.py              # CLI batch scorer and daily report generator
├── .gitignore
└── README.md
```

## Limitations

- **Synthetic simulation artifact:** PaySim is synthetic and encodes strong deterministic balance rules (e.g., fraudulent transfers/cash-outs nearly always drain the full origin balance and leave `errorBalanceOrig` near zero), which explains why tree models achieve near-1.000 PR-AUC. Real-world payment fraud is much noisier and constantly evolves.
- **Temporal drift in simulation volume:** In PaySim's final steps (`601+`), legitimate volume drops sharply while fraud continues, raising the test-set fraud prevalence to `1.54%` (in filtered channels, `3.67%`) compared to `0.09%` (`0.21%` filtered) in steps `1–500`.
- **Single-transaction scope:** Features describe each transaction independently without rolling customer velocity or graph-network aggregates across accounts.
