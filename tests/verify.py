"""Verify output against persisted model and independent count arithmetic."""
import json
import sqlite3
import unittest
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from src.generate import generate
from src.model import validate,feature_frame,predict
from src.train import split

class FraudProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw=pd.read_csv("data/transactions.csv")
        cls.metrics=json.loads(Path("evidence/metrics.json").read_text())
        cls.scores=pd.read_csv("evidence/test_scores.csv")
    def test_reproducibility(self):
        pd.testing.assert_frame_equal(generate(5000),generate(5000))
    def test_invalid_data(self):
        d=self.raw.iloc[:10].copy()
        d.loc[d.index[0],"amount_usd"]=-1
        with self.assertRaises(ValueError):validate(d)
        d=self.raw.iloc[:10].copy()
        d.loc[d.index[1],"transaction_id"]=d.iloc[0].transaction_id
        with self.assertRaises(ValueError):validate(d)
    def test_no_leakage(self):
        tr,va,te=split(self.raw)
        self.assertLess(tr.event_time.max(),va.event_time.min())
        self.assertLess(va.event_time.max(),te.event_time.min())
        self.assertEqual(len(set(tr.transaction_id)&set(te.transaction_id)),0)
        self.assertNotIn("is_fraud",feature_frame(te))
        self.assertEqual(set(te.transaction_id),set(self.scores.transaction_id))
        self.assertEqual(len(tr)+len(va)+len(te),len(self.raw))
    def test_inference_reconciliation(self):
        bundle=joblib.load("evidence/model.joblib")
        _,_,te=split(self.raw)
        raw=te.drop(columns=["is_fraud"])
        actual=predict(bundle,raw).set_index("transaction_id").sort_index()
        expected=self.scores.set_index("transaction_id").sort_index()
        np.testing.assert_allclose(actual.risk_score,expected.risk_score,rtol=1e-10,atol=1e-12)
        np.testing.assert_array_equal(actual.review_flag,expected.review_flag)
    def test_metric_counts(self):
        y=self.scores.is_fraud; p=self.scores.review_flag
        actual={"tp":int(((p==1)&(y==1)).sum()),"fp":int(((p==1)&(y==0)).sum()),
                "tn":int(((p==0)&(y==0)).sum()),"fn":int(((p==0)&(y==1)).sum())}
        self.assertEqual(sum(actual.values()),len(self.scores))
        for k,v in actual.items():self.assertEqual(v,self.metrics["test"][k])
        self.assertEqual(actual["fp"]+10*actual["fn"],self.metrics["test"]["review_cost_proxy"])
    def test_sql_reconciliation(self):
        with sqlite3.connect("evidence/analytics.sqlite") as db:
            df=pd.read_sql_query(Path("sql/01_review_performance.sql").read_text(),db)
        self.assertEqual(df.transactions.sum(),len(self.scores))
        self.assertEqual(df.fraud_detected.sum(),self.metrics["test"]["tp"])
        self.assertEqual(df.reviews.sum(),self.metrics["test"]["tp"]+self.metrics["test"]["fp"])

if __name__=="__main__":unittest.main(verbosity=2)
