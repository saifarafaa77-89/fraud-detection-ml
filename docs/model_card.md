# Model card — synthetic transaction classification

Purpose: demonstrate an end-to-end machine learning workflow for prioritizing fictional payment events for human review. Not designed or validated for actual financial decisions.

Data: 120,000 seeded, fictional transactions over 180 days; no real accounts or personal information. Labels are sampled from an intentionally constructed risk distribution with noise and a late-period shift. All input features represent fictional information available at event time; customer profile snapshots and recent transaction counts are simulated rather than calculated from a separate event history.

Evaluation: fit both logistic regression and histogram gradient boosting on the first 108 days; choose model using average precision on days 109–144; select an alert threshold on that same validation window; freeze both and evaluate once on days 145–180. No holdout labels enter fitting or threshold selection. The feature preprocessing is fit only on training data.

Threshold: minimizes a fictional review-cost proxy (one unit for a false alert; ten for a missed positive) over 201 validation-score quantiles plus boundary thresholds. It is not a bank's actual cost model, and scores are not calibrated probabilities for real transactions.

Risks: synthetic data cannot establish effectiveness on actual fraud, fairness, calibration, adversarial robustness, latency, or real economic benefit. No protected demographic attributes are modeled, and absence of them does not establish fairness. A legitimate deployment would need authorized real-world data, privacy and compliance review, temporal backtesting, calibration, shadow monitoring, reviewer feedback, human appeal procedures, and a governed release. Do not automatically block payments from this prototype.

Persistence: joblib artifact is for trusted local use; never load an untrusted joblib/pickle file. No live API, cloud deployment, or transaction processing system has been deployed.
