# FraudShield exploratory data analysis

The analysis uses a deterministic 8% uniform subset of the public PaySim source file, sampled with random state 42. The sample preserves the source distribution without oversampling and contains **509,010 rows** and **11 columns**.

## Data quality

| Check | Result |
|---|---:|
| Rows | 509,010 |
| Columns | 11 |
| Duplicate rows | 0 |
| Fraud transactions | 688 |
| Non-fraud transactions | 508,322 |
| Fraud prevalence | 0.135% |

The target is severely imbalanced. Accuracy alone would therefore be misleading; later model selection emphasizes precision, recall, F1-score, and ROC-AUC.

### Missing values

| Column | Missing values |
|---|---:|
| step | 0 |
| type | 0 |
| amount | 0 |
| nameOrig | 0 |
| oldbalanceOrg | 0 |
| newbalanceOrig | 0 |
| nameDest | 0 |
| oldbalanceDest | 0 |
| newbalanceDest | 0 |
| isFraud | 0 |
| isFlaggedFraud | 0 |

### Amount distribution

| Statistic | Amount |
|---|---:|
| Mean | 180,189.93 |
| Median | 74,779.82 |
| 90th percentile | 364,622.07 |
| 99th percentile | 1,623,823.82 |
| Maximum | 64,234,448.19 |

### Fraud rate by transaction type

| Type | Transactions | Fraud | Fraud rate |
|---|---:|---:|---:|
| TRANSFER | 42,497 | 333 | 0.784% |
| CASH_OUT | 179,082 | 355 | 0.198% |
| CASH_IN | 111,883 | 0 | 0.000% |
| DEBIT | 3,186 | 0 | 0.000% |
| PAYMENT | 172,362 | 0 | 0.000% |

## Visual outputs

The figure directory contains `fraud_class_counts.png`, `transaction_amount_distribution.png`, and `fraud_rate_by_type.png`.
