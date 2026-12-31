# Data dictionary

Each row is one synthetic payment event.

| Field | Meaning | Model use |
|---|---|---|
| transaction_id | Unique invented event key | Join and audit only |
| event_time | Fictional event timestamp | Split; derives hour |
| amount_usd | Fictional payment amount | Numeric |
| customer_typical_amount_usd | Simulated prior profile amount | Numeric |
| account_age_days | Simulated account age | Numeric |
| recent_transaction_count | Simulated prior activity count | Numeric |
| new_device | Fictional binary device change indicator | Numeric |
| international | Fictional binary cross-border indicator | Numeric |
| channel | web, mobile, in_store | One-hot encoded |
| merchant_category | Fictional merchant grouping | One-hot encoded |
| is_fraud | Synthetic stochastic outcome | Label only |
| amount_ratio | log(1 + amount / typical amount) | Derived numeric |
| hour | Hour of event | Derived numeric |

Scored holdout adds a model risk score and binary review flag. Event timestamps, identifiers and labels are not themselves predictors. No data are sourced from a real financial organization.
