"""Generate synthetic payment events; never uses personal or payment details."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

def generate(n=120_000, seed=42):
    if n < 5000:
        raise ValueError("Use at least 5,000 records")
    rng = np.random.default_rng(seed)
    t = np.sort(rng.integers(0, 180*86400, n))
    day = t // 86400
    amount = np.round(np.clip(rng.lognormal(4.35, 1.05, n), 1, 5000),2)
    typical = np.round(np.clip(rng.lognormal(4.2,.6,n),5,1000),2)
    age = rng.integers(1,2500,n)
    recent = rng.poisson(1.6,n)
    new_device = rng.binomial(1,.12,n)
    channel = rng.choice(["web","mobile","in_store"],n,p=[.32,.45,.23])
    category = rng.choice(["retail","travel","grocery","services","digital"],n)
    international = rng.binomial(1,.12,n)
    # Fictional stochastic labels, with a late-period distribution shift.
    ratio = np.log1p(amount/typical)
    logit = (-5.5 + .85*ratio + .42*np.minimum(recent,10) + 1.2*new_device
             + .65*international + .8*(age<90) + .4*(channel=="web")
             + 1.15*((new_device==1)&(recent>=4)) + .45*(day>=145))
    prob = 1/(1+np.exp(-logit))
    fraud = rng.binomial(1,prob,n)
    return pd.DataFrame({"transaction_id":[f"T{i:08}" for i in range(n)],
        "event_time":pd.Timestamp("2025-01-01")+pd.to_timedelta(t,unit="s"),
        "amount_usd":amount,"customer_typical_amount_usd":typical,
        "account_age_days":age,"recent_transaction_count":recent,
        "new_device":new_device,"international":international,
        "channel":channel,"merchant_category":category,"is_fraud":fraud})

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--rows",type=int,default=120_000)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--output",default="data/transactions.csv")
    a=p.parse_args()
    path=Path(a.output); path.parent.mkdir(parents=True,exist_ok=True)
    df=generate(a.rows,a.seed); df.to_csv(path,index=False)
    print(f"Wrote {len(df):,} synthetic transactions; positive rate {df.is_fraud.mean():.2%}")

if __name__=="__main__":main()
