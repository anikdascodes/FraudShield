# FraudShield submission audit log

## Notebook execution

All eight code cells in `notebooks/01_eda_and_model.ipynb` executed end to end using Jupyter. The executed evidence is stored in `outputs/audit/01_eda_and_model.executed.ipynb`. No notebook error outputs were detected, and the EDA, baseline metrics, final metrics, and figures were regenerated during execution.

## Dashboard startup

The Streamlit application started successfully on the local test server. The initial browser check confirmed that the model bundle loaded, the sidebar showed the tuned Random Forest and a 0.50 high-risk threshold, and all seven transaction inputs plus the **Check Transaction** button rendered correctly. Risk-band interaction tests follow in this log.
The transaction-type selector opened successfully and exposed all five categories. A direct click on the ARIA `CASH_OUT` option did not persist the selection, so the audit will use the selector's supported option-selection interaction instead. This is a browser-automation interaction issue, not an application error; the options rendered correctly.
Entering `CASH_OUT` directly into the editable transaction-type combobox and pressing Enter persisted the intended selection. This confirms the application accepts and retains the valid transaction category despite the automated option-click limitation.
### Low-risk path

A real sampled `CASH_OUT` transaction with a previously verified model probability of 0.0% was submitted. The dashboard displayed **0.0%**, the **Low risk** banner, standard-controls guidance, the progress indicator, and context notes without errors. The low-risk path is verified.
### Medium-risk path

A real sampled `CASH_OUT` transaction with a previously verified model probability of 46.7% was submitted. The dashboard displayed **46.7%**, the **Medium risk — manual review recommended** banner, the manual-review recommendation, the progress indicator, and all applicable contextual notes without errors. The medium-risk path is verified.
### High-risk path

A real sampled fraudulent `CASH_OUT` transaction with a previously verified model probability of 99.6% was submitted. The dashboard displayed **99.6%**, the **High risk — potential fraud** banner, the manual-review recommendation, the progress indicator, and all applicable contextual notes without errors. The high-risk path is verified.

All three dashboard risk bands—low, medium, and high—have now been exercised through the rendered Streamlit form using real PaySim sample records.
## Saved artifact and environment checks

The rebuilt `models/fraud_model.pkl` loaded successfully in the independent smoke test. Its deployed threshold was 0.50; the low-risk test probability was 0.0285 and the high-risk test probability was 0.99995, with all assertions passing. Python compilation of `app.py`, the compatibility module, and `src/` completed without syntax errors. Dependency validation (`pip check`) reported that all installed packages are compatible.

## Final packaging review

The final holdout confusion matrix was checked visually. Its title, 0.50 threshold, axis labels, and all four counts are legible and consistent with the stored metrics. The dashboard screenshot was also checked visually: the form, selected model information, high-risk result, probability, recommendation, and review context are readable and presentable for a GitHub README.
