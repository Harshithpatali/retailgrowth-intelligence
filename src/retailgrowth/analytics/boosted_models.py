"""LightGBM/XGBoost temporal benchmark and SHAP explanations."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyClassifier
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from retailgrowth.features.customer import MODEL_FEATURE_EXCLUSIONS

EXCLUDED = MODEL_FEATURE_EXCLUSIONS

def run_boosted_benchmarks(snapshot: pd.DataFrame, out: Path) -> dict:
    out.mkdir(parents=True,exist_ok=True)
    data=snapshot.copy()
    data["cutoff_date"]=pd.to_datetime(data.cutoff_date)
    data["horizon_end"]=pd.to_datetime(data.horizon_end)
    features=[c for c in data.select_dtypes(include=[np.number]).columns if c not in EXCLUDED]
    folds=[]
    for cutoff in sorted(data.cutoff_date.unique())[1:]:
        train=data[data.horizon_end<=cutoff]
        test=data[data.cutoff_date==cutoff]
        if len(train)<50 or len(test)<30 or train.repeat_purchase_90d.nunique()<2:
            folds.append({"cutoff":str(cutoff),"status":"skipped_insufficient_matured_data"})
            continue
        Xtr,Xte=train[features],test[features]
        ytr,yte=train.repeat_purchase_90d.astype(int),test.repeat_purchase_90d.astype(int)
        models={}
        try:
            from lightgbm import LGBMClassifier
            models["lightgbm"]=LGBMClassifier(n_estimators=250,learning_rate=.04,num_leaves=15,
                max_depth=-1,subsample=.85,subsample_freq=1,colsample_bytree=.85,reg_lambda=2,
                verbosity=-1,random_state=42)
        except Exception as e:
            models["lightgbm_unavailable"]=str(e)
        try:
            from xgboost import XGBClassifier
            models["xgboost"]=XGBClassifier(n_estimators=250,max_depth=3,learning_rate=.04,
                subsample=.85,colsample_bytree=.85,reg_lambda=2,
                eval_metric="logloss",n_jobs=2,random_state=42)
        except Exception as e:
            models["xgboost_unavailable"]=str(e)
        fold={"cutoff":str(cutoff),"train_rows":len(train),"test_rows":len(test),"models":{}}
        fitted={}
        for name,model in models.items():
            if name.endswith("_unavailable"):
                fold["models"][name]={"reason":model}; continue
            pipe=make_pipeline(SimpleImputer(strategy="median"),model)
            pipe.fit(Xtr,ytr); p=pipe.predict_proba(Xte)[:,1]
            from retailgrowth.analytics.advanced import _probability_diagnostics
            fold["models"][name]=_probability_diagnostics(yte,p,float(ytr.mean()))
            fitted[name]=(pipe,model)
        from retailgrowth.analytics.advanced import _probability_diagnostics
        prior = DummyClassifier(strategy="prior").fit(Xtr, ytr)
        fold["models"]["prevalence_dummy"] = _probability_diagnostics(
            yte, prior.predict_proba(Xte)[:, 1], float(ytr.mean()))
        recency_score = -pd.to_numeric(Xte["recency_days"], errors="coerce").fillna(
            pd.to_numeric(Xtr["recency_days"], errors="coerce").median()).to_numpy()
        recency_ap = float(average_precision_score(yte, recency_score))
        fold["models"]["recency_only_ranking"] = {
            "average_precision": recency_ap,
            "roc_auc": float(roc_auc_score(yte, recency_score)) if yte.nunique() > 1 else None,
            "calibration_status": "not_a_probability_model", "test_prevalence": float(yte.mean()),
            "average_precision_lift_vs_prevalence": recency_ap / float(yte.mean()) if yte.mean() > 0 else None}
        # Explain the best available tree model using a bounded, reproducible test sample.
        try:
            import shap
            choice=next((v for k,v in fitted.items() if k=="lightgbm"),None) or next(iter(fitted.values()))
            pipe,estimator=choice
            shap_sample = Xte.sample(n=min(200, len(Xte)), random_state=42)
            transformed=pipe.named_steps["simpleimputer"].transform(shap_sample)
            explainer=shap.TreeExplainer(estimator)
            values=explainer.shap_values(transformed)
            if isinstance(values,list): values=values[-1]
            importance=np.abs(np.asarray(values)).mean(axis=0)
            pd.DataFrame({"feature":features,"mean_abs_shap":importance}).sort_values(
                "mean_abs_shap",ascending=False).to_csv(out/f"shap_importance_{pd.Timestamp(cutoff).date()}.csv",index=False)
            fold["shap"]={"status":"completed","sample_rows":int(len(shap_sample)),"sample_random_state":42,
                          "explained_model":"lightgbm" if "lightgbm" in fitted else next(iter(fitted))}
        except Exception as e:
            fold["shap"]={"status":"unavailable","reason":f"{type(e).__name__}: {e}"}
        folds.append(fold)
    from retailgrowth.analytics.advanced import _metric_uncertainty
    valid_folds = [fold for fold in folds if fold.get("models")]
    result={"folds":folds,"feature_exclusions":sorted(EXCLUDED),
      "uncertainty_across_origins":_metric_uncertainty(valid_folds),
      "uncertainty_method":"95% Student-t interval for mean metrics across temporal origins; origins are the sampling units.",
      "validation":"Same matured-label rolling cutoffs as the logistic/HistGradientBoosting backtest.",
      "limitations":["SHAP is a predictive attribution, not a causal explanation.",
       "Temporal origins are dependent; intervals are descriptive and should not be interpreted as independent-sample guarantees.",
       "Results depend on the available package versions and usable folds."]}
    (out/"boosted_model_benchmarks.json").write_text(json.dumps(result,indent=2,default=str))
    return result
