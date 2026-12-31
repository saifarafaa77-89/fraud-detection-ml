"""Offline batch inference from a trusted locally trained model artifact."""
import argparse
from pathlib import Path
import joblib,pandas as pd
from src.model import predict

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--input",required=True);p.add_argument("--model",default="evidence/model.joblib")
    p.add_argument("--output",default="data/scored.csv");a=p.parse_args()
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    predict(joblib.load(a.model),pd.read_csv(a.input)).to_csv(out,index=False)
    print(out)
