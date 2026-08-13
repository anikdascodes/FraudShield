# FraudShield — Payment Fraud Risk Prediction

FraudShield is a small end-to-end machine-learning project for scoring the fraud risk of a payment transaction. It uses a public PaySim transaction dataset, compares two supervised models, saves the selected pipeline, and provides a Streamlit interface for trying a transaction manually.

> **Scope:** This is an educational project for fraud-risk triage. It is not a live payment authorization service and it should not be used to make decisions about real customers.

| Area | What is included |
|---|---|
| Data work | Reproducible sampling, quality checks, and exploratory analysis |
| Modelling | Logistic Regression and Random Forest baselines with class-imbalance handling |
| Evaluation | Precision, recall, F1-score, ROC-AUC, threshold comparison, and confusion matrices |
| Deployment | One saved `joblib` bundle containing feature engineering, preprocessing, model, and selected threshold |
| Interface | Streamlit form with probability, low/medium/high risk labels, and practical review cues |

## Dataset

The project uses the public **PaySim Synthetic Financial Datasets For Fraud Detection** dataset from Kaggle.[1] PaySim was created for fraud-control research in settings where access to real payment records is limited by privacy and security requirements.[2]

The original file contains 6,362,620 transactions. To keep the project practical to run on a normal laptop, the code creates a deterministic 8% uniform subset using random state 42. The resulting working sample has **509,010 rows**. The source CSV and generated sample are deliberately excluded from Git because they are large; the commands below recreate them.

The dataset is **synthetic**. It is not Juspay customer data, and the model's performance should not be treated as evidence of production fraud-detection performance.

## Exploratory analysis

The sampled data contains 11 columns, no missing values, and no duplicate rows. Although this particular subset has no nulls, the training pipeline includes median imputation for numeric inputs and most-frequent-value imputation for categorical inputs so the saved pipeline can handle incomplete input safely.

Fraud is heavily imbalanced: **688 of 509,010 transactions (0.135%)** are labelled as fraud. Because of this, accuracy is not used to select the final model. A model that marks every transaction as safe could look accurate while finding no fraud at all.

| Check | Result |
|---|---:|
| Rows in the sample | 509,010 |
| Columns | 11 |
| Missing values | 0 |
| Duplicate rows | 0 |
| Fraud transactions | 688 |
| Non-fraud transactions | 508,322 |
| Fraud rate | 0.135% |
| Median transaction amount | 74,779.82 |
| 99th-percentile transaction amount | 1,623,823.82 |

In this sample, fraud labels occur only in `TRANSFER` and `CASH_OUT` transactions. That pattern is specific to PaySim and should not be generalized to real payment systems.

| Transaction type | Transactions | Fraud transactions | Fraud rate |
|---|---:|---:|---:|
| TRANSFER | 42,497 | 333 | 0.784% |
| CASH_OUT | 179,082 | 355 | 0.198% |
| CASH_IN | 111,883 | 0 | 0.000% |
| DEBIT | 3,186 | 0 | 0.000% |
| PAYMENT | 172,362 | 0 | 0.000% |

![Fraud versus non-fraud count](outputs/figures/fraud_class_counts.png)

![Transaction amount distribution](outputs/figures/transaction_amount_distribution.png)

![Fraud rate by transaction type](outputs/figures/fraud_rate_by_type.png)

## Modelling approach

The model does not use account identifiers (`nameOrig` and `nameDest`), because unique IDs can make a model memorize records instead of learning useful transaction patterns. It also drops `isFlaggedFraud`, a source rule flag that would leak an existing decision signal into training.

The training flow uses a stratified 80/20 train-test split:

```python
train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
```

Both baselines use `class_weight="balanced"`. The project does not oversample before the split, which avoids leaking repeated minority examples into the holdout data.

The final Random Forest adds a small set of transaction features: log amount, amount bucket, origin and destination balance deltas, hour and day derived from `step`, and an indicator for `CASH_OUT` or `TRANSFER`. A small three-setting tuning pass changes `n_estimators`, `max_depth`, and `min_samples_split`. The selected configuration uses 140 trees, maximum depth 20, and a minimum split size of 8.

## Results

All figures below come from the same untouched 101,802-row stratified holdout set. The final model was chosen for the balance it strikes between catching fraud and avoiding unnecessary manual-review alerts.

| Model | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|
| Logistic Regression baseline | 0.025 | 0.971 | 0.049 | 0.991 |
| Random Forest baseline | 0.673 | 0.804 | 0.733 | 0.995 |
| **Tuned Random Forest (final)** | **0.872** | **0.790** | **0.829** | **0.992** |

The decision threshold was selected on the validation partition only. Of the tested thresholds, 0.50 had the highest validation F1-score. The final holdout result at that threshold contains 101,648 true negatives, 16 false positives, 29 false negatives, and 109 true positives.

| Validation threshold | Precision | Recall | F1-score |
|---:|---:|---:|---:|
| 0.30 | 0.705 | 0.827 | 0.762 |
| 0.40 | 0.787 | 0.773 | 0.780 |
| **0.50 (selected)** | **0.920** | 0.736 | **0.818** |

![Threshold comparison](outputs/figures/threshold_precision_recall_f1.png)

![Final holdout confusion matrix](outputs/figures/final_confusion_matrix.png)

## Streamlit dashboard

The dashboard takes the same transaction fields used by the model and shows a fraud probability with one of three outcomes:

| Probability band | Dashboard result |
|---|---|
| Below 20% | Low risk |
| 20% to below 50% | Medium risk — manual review recommended |
| 50% or higher | High risk — potential fraud |

The dashboard also displays input-based review cues, such as transaction type, a large amount, or an origin account being fully depleted. These cues are deliberately described as context rather than as a causal explanation of the model.

![FraudShield high-risk dashboard example](outputs/screenshots/dashboard_high_risk.webp)

## Repository structure

```text
fraudshield/
├── app.py                         # Streamlit dashboard
├── preprocess.py                  # Compatibility import used when loading the saved model
├── requirements.txt
├── README.md
├── data/
│   ├── raw/                       # Downloaded PaySim CSV (ignored by Git)
│   └── processed/                 # Deterministic sample (ignored by Git)
├── models/
│   └── fraud_model.pkl            # Saved final model bundle
├── notebooks/
│   └── 01_eda_and_model.ipynb     # Executed EDA, training, and evaluation walkthrough
├── src/
│   ├── preprocess.py              # Sampling, transformations, and preprocessing pipelines
│   ├── analyze.py                 # EDA profile and chart generation
│   ├── train.py                   # Baseline model comparison
│   ├── finalize_model.py          # Tuning, threshold selection, and model export
│   └── smoke_test.py              # Model-loading and prediction checks
└── outputs/
    ├── audit/                     # Executed-notebook and verification evidence
    ├── figures/                   # EDA and evaluation graphics
    ├── metrics/                   # Reproducible JSON and Markdown results
    └── screenshots/               # Dashboard evidence
```

## Run the project

The project was validated on Linux with Python 3.11 or later. From the repository root, create an environment and install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Download the source data and run the pipeline:

```bash
mkdir -p data/raw
curl -L --fail -o /tmp/paysim1.zip \
  https://www.kaggle.com/api/v1/datasets/download/ealaxi/paysim1
unzip -o /tmp/paysim1.zip -d data/raw

python3 src/analyze.py
python3 src/train.py
python3 src/finalize_model.py
python3 src/smoke_test.py
streamlit run app.py
```

The last command opens **FraudShield: Payment Fraud Risk Predictor**. If `models/fraud_model.pkl` is already present, you can launch the dashboard directly with `streamlit run app.py`.

The notebook at `notebooks/01_eda_and_model.ipynb` runs the same analysis, training, and evaluation flow. It is included with completed outputs so the key results can also be reviewed without re-running the full workflow.

## Limitations

PaySim is synthetic and has patterns that are simpler than real fraud behaviour. The work is based on one offline dataset snapshot and does not cover probability calibration, time-based validation, model drift, alert capacity, security controls, or human-review workflow design. A production system would need those components before affecting a real payment decision.

## References

[1] [Kaggle — Synthetic Financial Datasets For Fraud Detection](https://www.kaggle.com/datasets/ealaxi/paysim1)

[2] [E. A. López-Rojas and S. Axelsson — Analysis of fraud controls using the PaySim financial simulator](https://www.inderscienceonline.com/doi/abs/10.1504/IJSPM.2018.093756)
