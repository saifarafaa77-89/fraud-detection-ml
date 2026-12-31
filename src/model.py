"""Reusable feature schema, validation, and offline fraud scoring."""
import numpy as np
import pandas as pd

NUMERIC=["amount_usd","customer_typical_amount_usd","account_age_days",
         "recent_transaction_count","new_device","international","amount_ratio","hour"]
CATEGORICAL=["channel","merchant_category"]
RAW=["transaction_id","event_time",*NUMERIC[:6],*CATEGORICAL]
FEATURES=NUMERIC+CATEGORICAL

def validate(df, require_label=False):
    missing=set(RAW+["is_fraud"]*require_label)-set(df.columns)
    if missing: raise ValueError(f"Missing columns: {sorted(missing)}")
    if df.empty or df[RAW].isna().any().any(): raise ValueError("Empty input or missing values")
    if df.transaction_id.duplicated().any(): raise ValueError("Duplicate transaction IDs")
    if pd.to_datetime(df.event_time,errors="coerce").isna().any(): raise ValueError("Invalid event time")
    nums=df[NUMERIC[:6]].apply(pd.to_numeric,errors="coerce")
    if not np.isfinite(nums.to_numpy()).all(): raise ValueError("Invalid numeric fields")
    if (nums[["amount_usd","customer_typical_amount_usd"]]<=0).any().any(): raise ValueError("Amounts must be positive")
    if (nums[["account_age_days","recent_transaction_count"]]<0).any().any(): raise ValueError("Negative counts")
    if not nums[["new_device","international"]].isin([0,1]).all().all(): raise ValueError("Invalid binary flags")
    if require_label and not df.is_fraud.isin([0,1]).all(): raise ValueError("Invalid labels")

def feature_frame(df):
    validate(df)
    x=df.copy()
    for c in NUMERIC[:6]: x[c]=pd.to_numeric(x[c])
    x["amount_ratio"]=np.log1p(x.amount_usd/x.customer_typical_amount_usd)
    x["hour"]=pd.to_datetime(x.event_time).dt.hour
    return x[FEATURES]

def predict(bundle, df):
    p=bundle["model"].predict_proba(feature_frame(df))[:,1]
    return pd.DataFrame({"transaction_id":df.transaction_id.to_numpy(),"risk_score":p,
                         "review_flag":(p>=bundle["threshold"]).astype(int)})
