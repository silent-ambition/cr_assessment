# Lightweight Credit Risk Assessment & Loan Eligibility Prediction System

Dual-dataset credit risk pipeline comparing LightGBM and Random Forest: real-world cross-sectional evidence from LendingClub, plus temporal panel evidence from the synthetic Creforge bureau data with rolling features and month-by-month eligibility monitoring.

## 1. Project Overview

| Branch | Dataset | Character | Purpose |
|---|---|---|---|
| LendingClub | `accepted_2007_to_2018Q4.csv` | Real-world, cross-sectional | Discriminative power (ROC-AUC, PR-AUC) |
| Creforge | Synthetic bureau parquet (`account_month`) | Synthetic, temporal panel | Rolling feature engineering, eligibility monitoring |

## 2. Setup & Execution

```bash
pip install -r requirements.txt
python -m src.models.train_model
python -m src.temporal.customer_monitoring
```

Training takes ~20 minutes on optimal machine and writes models to `models/` and figures to `reports/figures/`. Paths are configured in `config.yaml` and resolved relative to the project root.

## 3. Model Results (Test Set)

### LendingClub (real-world data)

| Model | ROC-AUC | PR-AUC |
|---|---|---|
| LightGBM | 0.7305 | 0.4083 |
| Random Forest | 0.7359 | 0.4206 |

Policy threshold: **0.3252** (derived from the validation set to cap False Approval Rate at 5%).

### Creforge (synthetic temporal data)

| Model | ROC-AUC | PR-AUC |
|---|---|---|
| LightGBM | 0.9520 | 0.9092 |
| Random Forest | 0.9520 | 0.9087 |

Policy threshold: **0.8120** (validation set).

## 4. Key Findings & Limitations

- **Leakage prevention.** LendingClub features exclude all post-origination fields. Creforge rolling features use `shift(1)` so only strictly-past months inform each prediction.
- **Synthetic data assumptions.** Creforge data is generated with benign macro paths and explicit state transitions. Near-perfect scores reflect separability of synthetic behavioural rules, not real-world calibration.
- **Temporal monitoring.** `CustomerMonitor` handles `insufficient-history` (< 3 months) and produces a month-by-month eligibility timeline, with strict rule-based overrides for severe delinquency.

## 5. Directory Structure

```
credit_risk_assessment/
├── config.yaml                  # Dataset paths, seed, drop columns
├── requirements.txt
├── data/                        # Raw / processed / synthetic inputs
├── models/                      # Trained model artifacts (.txt, .joblib)
├── reports/figures/             # ROC, PR, confusion matrix, feature importance plots
├── tests/
└── src/
    ├── data/
    │   └── preprocessing.py     # DataLayer: LendingClub + Creforge loading/features
    ├── evaluation/
    │   └── visualizations.py    # ROC/PR curves, confusion matrix, feature importance
    ├── models/
    │   └── train_model.py       # LightGBM vs Random Forest training & evaluation
    ├── risk/
    │   └── risk_scoring.py      # CreditRiskScorer: thresholds, risk scores, eligibility
    └── temporal/
        └── customer_monitoring.py  # CustomerMonitor: eligibility timelines
```
