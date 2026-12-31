"""Chronological split; compare models, tune threshold on validation only."""
import argparse,json,sqlite3
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (average_precision_score,roc_auc_score,precision_score,recall_score,
    f1_score,confusion_matrix,precision_recall_curve)
from src.model import NUMERIC,CATEGORICAL,validate,feature_frame,predict

def split(df):
    df=df.assign(event_time=pd.to_datetime(df.event_time)).sort_values("event_time")
    start=df.event_time.min().normalize()
    train=df[df.event_time<start+pd.Timedelta(days=108)]
    val=df[(df.event_time>=start+pd.Timedelta(days=108))&(df.event_time<start+pd.Timedelta(days=144))]
    test=df[df.event_time>=start+pd.Timedelta(days=144)]
    if any(x.empty or x.is_fraud.nunique()!=2 for x in [train,val,test]): raise ValueError("Each split needs both classes")
    assert train.event_time.max()<val.event_time.min() and val.event_time.max()<test.event_time.min()
    return train,val,test

def pipeline(estimator):
    preprocess=ColumnTransformer([("num",StandardScaler(),NUMERIC),
       ("cat",OneHotEncoder(handle_unknown="ignore",sparse_output=False),CATEGORICAL)])
    return Pipeline([("preprocess",preprocess),("classifier",estimator)])

def measure(y,p,threshold):
    pred=p>=threshold
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(average_precision=float(average_precision_score(y,p)),roc_auc=float(roc_auc_score(y,p)),
        precision=float(precision_score(y,pred,zero_division=0)),recall=float(recall_score(y,pred,zero_division=0)),
        f1=float(f1_score(y,pred,zero_division=0)),tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp),
        review_rate=float(pred.mean()),review_cost_proxy=int(fp+10*fn))

def choose_threshold(y,p):
    # Fictional equal-unit proxy: missed fraud costs 10x a false review.
    candidates=np.unique(np.r_[0,1,np.quantile(p,np.linspace(0,1,201))])
    scores=[(int(((p>=t)&(y==0)).sum()+10*((p<t)&(y==1)).sum()),-float(t)) for t in candidates]
    return -min(scores)[1]

def run(source,output):
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(source);validate(df,True)
    tr,va,te=split(df)
    models={"logistic_regression":pipeline(LogisticRegression(max_iter=300,random_state=42)),
            "gradient_boosting":pipeline(HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,random_state=42))}
    vx=feature_frame(va); tx=feature_frame(te)
    val_results={}; curves={}
    for name,m in models.items():
        m.fit(feature_frame(tr),tr.is_fraud)
        p=m.predict_proba(vx)[:,1]
        val_results[name]=float(average_precision_score(va.is_fraud,p))
    selected=max(val_results,key=val_results.get)
    m=models[selected]; threshold=choose_threshold(va.is_fraud.to_numpy(),m.predict_proba(vx)[:,1])
    bundle={"model":m,"threshold":threshold,"name":selected}
    joblib.dump(bundle,out/"model.joblib")
    p=m.predict_proba(tx)[:,1]; result=measure(te.is_fraud.to_numpy(),p,threshold)
    base=float(te.is_fraud.mean())
    metrics={"dataset_rows":len(df),"split_rows":{"train":len(tr),"validation":len(va),"test":len(te)},
        "split_positive_rate":{k:float(v.is_fraud.mean()) for k,v in [("train",tr),("validation",va),("test",te)]},
        "validation_average_precision":val_results,"selected_model":selected,"validation_selected_threshold":threshold,
        "test_baseline_average_precision":base,"test":result,
        "test_default_threshold":measure(te.is_fraud.to_numpy(),p,.5),
        "test_never_review_cost_proxy":int(10*te.is_fraud.sum())}
    (out/"metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")
    scores=te[["transaction_id","event_time","channel","merchant_category","amount_usd","is_fraud"]].reset_index(drop=True)
    pred=predict(bundle,te)
    scores=scores.merge(pred,on="transaction_id",validate="one_to_one")
    scores.to_csv(out/"test_scores.csv",index=False)
    with sqlite3.connect(out/"analytics.sqlite") as db:
        scores.to_sql("test_scores",db,if_exists="replace",index=False)
        for file in sorted(Path("sql").glob("*.sql")):
            pd.read_sql_query(file.read_text(),db).to_csv(out/(file.stem+".csv"),index=False)
    precision,recall,_=precision_recall_curve(te.is_fraud,p)
    fig,axs=plt.subplots(1,2,figsize=(12,5),layout="constrained")
    fig.patch.set_facecolor("#f8fafc")
    axs[0].plot(recall,precision,c="#087f8c",lw=2,label=f"Selected model AP {result['average_precision']:.3f}")
    axs[0].axhline(base,ls="--",c="#64748b",label=f"Baseline {base:.3f}")
    axs[0].scatter([result["recall"]],[result["precision"]],c="#d97706",label="Validation-selected threshold",zorder=4)
    axs[0].set(xlabel="Recall",ylabel="Precision",title="Holdout precision–recall",xlim=(0,1),ylim=(0,1));axs[0].legend(fontsize=9)
    matrix=np.array([[result["tn"],result["fp"]],[result["fn"],result["tp"]]])
    axs[1].imshow(np.log1p(matrix),cmap="Blues")
    for i in range(2):
        for j in range(2): axs[1].text(j,i,f"{matrix[i,j]:,}",ha="center",va="center",fontsize=16,color="white" if matrix[i,j]==matrix.max() else "#0f172a")
    axs[1].set(xticks=[0,1],yticks=[0,1],xticklabels=["No review","Review"],yticklabels=["Legitimate","Fraud"],xlabel="Model decision",ylabel="Actual label",title="Holdout confusion matrix")
    fig.suptitle("Synthetic fraud detection | chronological holdout",fontsize=16,fontweight="bold")
    fig.savefig(out/"evaluation.png",dpi=150);plt.close(fig)
    print(json.dumps(metrics,indent=2))
    return metrics

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--source",default="data/transactions.csv");p.add_argument("--output",default="evidence")
    a=p.parse_args();run(a.source,a.output)
