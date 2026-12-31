# Financial Fraud Detection & Risk Analytics

A GitHub-ready machine learning portfolio project demonstrating how to train, validate, score and analyze simulated payment risk. Built with Python, pandas, scikit-learn, SQL (SQLite), and matplotlib.

**Local execution tested; synthetic dataset only.** This is not a banking deployment, investment tool, or fraud prevention guarantee.

## Pipeline

```mermaid
flowchart LR
    A[120k synthetic events] --> B[Validate data]
    B --> C[Chronological split]
    C --> D[Fit on training data]
    D --> E[Compare on validation]
    E --> F[Choose review threshold]
    F --> G[Freeze and test]
    G --> H[Persist model and batch scores]
    H --> I[SQL risk analytics]
```

## Results

The later-date holdout contains 23,913 transactions, including 1,400 positive labels. Gradient boosting was selected by validation average precision.

| Holdout metric | Tested result |
|---|---:|
| Average precision (PR-AUC summary) | 0.252 |
| Random-ranking average precision baseline | 0.059 |
| ROC AUC | 0.776 |
| Review precision | 25.6% |
| Fraud recall | 36.1% |
| Transactions sent for review | 8.25% |
| True positives / false positives | 505 / 1,467 |
| False negatives / true negatives | 895 / 21,046 |
| Fictional cost proxy (FP + 10 × FN) | 10,417 |
| Never-review cost proxy | 14,000 |

The selected threshold improves average review prioritization and lowers this **illustrative** cost proxy by 25.6% versus never reviewing. It misses 895 of 1,400 positive labels: this is not sufficient on its own for real financial decisions. Precision and recall represent the selected operating point, not the quality of a deployed fraud solution. The test period has shifted prevalence, which helps demonstrate temporal evaluation.

![Model evaluation on synthetic holdout](evidence/evaluation.png)

## Run locally

Python 3.12 recommended. Tested on Python 3.12.16 with the pinned package versions.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m src.generate
python -m src.train
python -m tests.verify
python -m src.score --input data/transactions.csv --output data/scored.csv
```

The last command demonstrates batch inference only; input rows can omit the label. It scores the entire supplied file (including training rows if the generated file is used), so do not use that output as holdout evidence. The test scores and metrics in evidence are strictly out-of-time.

The archive includes the actual generated dataset, trained model, and tested scores for inspection. Git ignores large generated data, SQLite database and model binary so the public repo can regenerate them. The evaluation chart, metrics, test summary, and aggregate query results are Git-ready.

## SQL analytics

- `01_review_performance.sql`: review volume and fraud recall by customer channel.
- `02_daily_review_queue.sql`: daily review workload and missed synthetic fraud amount.
- `03_merchant_category.sql`: category prevalence and review rate.

Queries run against a SQLite database created by the training script. Exported results are in evidence.

## Repo layout

```
src/generate.py            Synthetic transaction generator
src/model.py               Schema checks, feature extraction, batch inference
src/train.py               Model training, validation, holdout scoring, SQL exports
src/score.py               Offline inference CLI
tests/verify.py            Reproducibility, input validation, leakage and result checks
sql/                       Three SQL analysis queries
docs/model_card.md         Model limitations and governance
docs/data_dictionary.md    Dataset and feature definitions
docs/resume_bullets.md     Resume and interview guidance
evidence/                  Model metrics, charts, scores, test results
.github/workflows/ci.yml   GitHub Actions workflow (not yet run on GitHub)
```

## Upload to GitHub

Create a new empty repository named `fraud-detection-ml`. Extract this archive, open the project folder in a terminal, then:

```bash
git init
git add .
git commit -m "Build and validate fraud detection ML pipeline"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/fraud-detection-ml.git
git push -u origin main
```

Replace YOUR-USERNAME. Review the workflow outcome after enabling GitHub Actions.

## Limitations and future work

See the [model card](docs/model_card.md). Labels are generated from a fictional statistical process. Real validation, calibrated probabilities, customer-history features derived from event streams, fairness review, monitoring, API deployment and production integration are future work. No real money was saved or transactions prevented. Do not use the model in actual payment decisions.
