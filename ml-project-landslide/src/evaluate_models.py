"""Evaluate once on the shared holdout and create reproducible reports."""
import json
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report, roc_auc_score, roc_curve, ConfusionMatrixDisplay
from .training_docs import write_training_docs

def evaluate(search, X, y):
    pred=search.predict(X); prob=search.predict_proba(X)[:,1]; i=search.best_index_
    result={"accuracy":float(accuracy_score(y,pred)),"precision_macro":float(precision_score(y,pred,average="macro",zero_division=0)),"recall_macro":float(recall_score(y,pred,average="macro",zero_division=0)),"f1_macro":float(f1_score(y,pred,average="macro",zero_division=0)),"positive_precision":float(precision_score(y,pred,zero_division=0)),"positive_recall":float(recall_score(y,pred,zero_division=0)),"positive_f1":float(f1_score(y,pred,zero_division=0)),"roc_auc":float(roc_auc_score(y,prob)),"confusion_matrix":confusion_matrix(y,pred,labels=[0,1]).tolist(),"class_report":classification_report(y,pred,output_dict=True,zero_division=0),"cv_mean_macro_f1":float(search.best_score_),"cv_std_macro_f1":float(search.cv_results_["std_test_score"][i]),"cv_train_mean_macro_f1":float(search.cv_results_["mean_train_score"][i])}
    return result, {"pred":pred,"prob":prob}

def save(path):
    plt.tight_layout();plt.savefig(path,dpi=160,bbox_inches="tight");plt.close()

def write_outputs(root, result, searches, predictions, test_df):
    reports=root/"reports"; figs=reports/"figures";models=root/"models"
    for p in [reports,figs,models]:p.mkdir(parents=True,exist_ok=True)
    metrics=result["metrics"]; rows=[]
    for name,m in metrics.items():
        rows.append({"model":name,**{k:m[k] for k in ["accuracy","precision_macro","recall_macro","f1_macro","positive_recall","roc_auc","cv_mean_macro_f1","cv_std_macro_f1","cv_train_mean_macro_f1"]}})
        fig,ax=plt.subplots(figsize=(6,5));ConfusionMatrixDisplay(np.array(m["confusion_matrix"]),display_labels=["Pseudo-absence","Recorded event"]).plot(ax=ax,colorbar=False,cmap="Blues");ax.set_title(f"{name}: held-out spatial blocks (n={len(test_df)})");save(figs/("confusion_"+name.lower().replace(" ","_")+".png"))
    pd.DataFrame(rows).to_csv(reports/"model_comparison.csv",index=False)
    best={name:{k:(v.item() if isinstance(v,np.generic) else v) for k,v in s.best_params_.items()} for name,s in searches.items()}
    (reports/"best_hyperparameters.json").write_text(json.dumps(best,indent=2),encoding="utf-8")
    result["best_hyperparameters"]=best
    (reports/"training_summary.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    joblib.dump(searches[result["winner"]].best_estimator_,models/"best_model.joblib")
    pd.DataFrame({"sample_id":test_df.sample_id,"label":test_df.landslide,**{name+"_probability":predictions[name]["prob"] for name in predictions}}).to_csv(reports/"holdout_predictions.csv",index=False)
    names=list(metrics)
    for key,title,filename in [("accuracy","Held-out accuracy","model_accuracy_comparison.png"),("f1_macro","Held-out macro F1","model_f1_comparison.png")]:
        plt.figure(figsize=(8,5));plt.bar(names,[metrics[n][key] for n in names],color=["#427f95","#52a095","#cb8a54"]);plt.ylim(0,1);plt.ylabel("Score");plt.title(title+" (higher is better)");save(figs/filename)
    plt.figure(figsize=(8,5));plt.bar(names,[metrics[n]["cv_mean_macro_f1"] for n in names],yerr=[metrics[n]["cv_std_macro_f1"] for n in names],capsize=5,color="#427f95");plt.ylim(0,1);plt.ylabel("Macro F1, mean ± fold standard deviation");plt.title("Five-fold spatial-grouped training cross-validation");save(figs/"model_cv_comparison.png")
    plt.figure(figsize=(7,6))
    for name in names:
        fpr,tpr,_=roc_curve(test_df.landslide,predictions[name]["prob"]);plt.plot(fpr,tpr,label=f"{name}: AUC {metrics[name]['roc_auc']:.3f}")
    plt.plot([0,1],[0,1],"--",color="gray");plt.xlabel("False positive rate");plt.ylabel("True positive rate");plt.title("ROC curves on held-out spatial blocks");plt.legend();save(figs/"model_roc_comparison.png")
    # Produce an importance chart only for a selected tree model.
    chosen=searches[result["winner"]].best_estimator_; model=chosen.named_steps["model"]
    if hasattr(model,"feature_importances_"):
        labels=chosen.named_steps["impute"].get_feature_names_out(result["features"]); imp=model.feature_importances_;order=np.argsort(imp)[-15:]
        plt.figure(figsize=(9,7));plt.barh(np.array(labels)[order],imp[order],color="#427f95");plt.xlabel("Model importance (gain or impurity)");plt.title(f"{result['winner']}: top model features (not causal)");save(figs/"selected_model_feature_importance.png")
    write_training_docs(root,result)
