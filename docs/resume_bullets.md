# Resume-ready project entry

**Financial Fraud Detection & Risk Analytics** | Python, scikit-learn, pandas, SQL

- Built an end-to-end machine learning workflow for 120,000 synthetic payment transactions, incorporating data validation, feature engineering, chronological train/validation/test splits, and batch inference.
- Compared logistic regression and gradient boosting using average precision; achieved ROC-AUC of 0.776 and average precision of 0.252 on an unseen temporal holdout versus a 0.059 prevalence baseline.
- Implemented validation-based review threshold selection, SQL-based fraud monitoring, and automated integration tests; quantified precision–recall tradeoffs and fictional review costs.

Use two or three bullets. Review the code and reproduce the run before listing this as your own portfolio work. Add the public GitHub URL after publishing. These metrics are synthetic, not a bank's fraud outcomes.

## Interview prep
- Why not accuracy? The positives are rare; average precision and recall show ranking and detection quality.
- Why split by time? Future information must not influence training or model selection.
- Why tune a threshold? A review queue has a tradeoff between missed positives and false alerts.
- Why are metrics not proof of real-world readiness? The data-generating process is fictional, and no actual financial or operational validation was done.
