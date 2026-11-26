"""Export comparisons, figures, and teaching notes from measured results."""
import json,subprocess,sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay

def write_outputs(root,r,df,test,searches):
    reports=root/"reports";figs=reports/"figures";metrics=r["metrics"];names=list(metrics)
    pd.DataFrame([{"model":n,**{k:v for k,v in m.items() if isinstance(v,(float,int))}} for n,m in metrics.items()]).to_csv(reports/"synthetic_model_comparison.csv",index=False)
    (reports/"synthetic_best_hyperparameters.json").write_text(json.dumps({n:m["best_parameters"] for n,m in metrics.items()},indent=2),encoding="utf-8")
    def save(name):plt.tight_layout();plt.savefig(figs/name,dpi=150);plt.close()
    for n,m in metrics.items():
        fig,ax=plt.subplots(figsize=(6,5));ConfusionMatrixDisplay(np.array(m["confusion_matrix"]),display_labels=["Synthetic 0","Synthetic 1"]).plot(ax=ax,colorbar=False);ax.set_title(n+" — synthetic holdout");save("synthetic_confusion_"+n.lower().replace(" ","_")+".png")
    for field,title in [("accuracy","Accuracy"),("precision","Precision"),("recall","Recall"),("f1","F1"),("cv_f1_mean","Cross-validation F1")]:
        plt.figure(figsize=(8,5));plt.bar(names,[metrics[n][field] for n in names],color=["#487f94","#65a096","#c98b5d"]);plt.ylim(0,1);plt.ylabel("Score");plt.title(title+" — synthetic data");save("synthetic_"+field+".png")
    table="\n".join(f"| {n} | {m['accuracy']:.3f} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | {m['cv_f1_mean']:.3f} ± {m['cv_f1_std']:.3f} |" for n,m in metrics.items())
    params="\n".join(f"- {n}: `{json.dumps(m['best_parameters'])}`" for n,m in metrics.items())
    win=r["winner"];w=metrics[win]
    text=f"""# Synthetic model comparison and viva

## Data and goal
We used the complete 40,000-row synthetic dataset from the original LandslideGuard project, not GSI or real NASA/GSI observations. It has {r['dataset_label_counts']['1']} synthetic positive labels and {r['dataset_label_counts']['0']} synthetic negative labels. The SHA-256 of the copied dataset is `{r['source_sha256']}`. Inputs are generated values, so the results do not measure real-world landslide prediction. The full data was split into {r['training_rows']} training and {r['test_rows']} test rows by spatial block; entire blocks stay together. Fitting and tuning use only training rows, and the held-out test is assessed after selecting the model.

We use 20 numeric environmental features and two categorical fields: {', '.join(r['features'])}. The pipeline learns median imputation, scaling and one-hot encoding separately within each training fold. Coordinates, dates and identifiers are excluded.

## Model selection
Logistic Regression is a linear baseline; Random Forest averages independently trained trees; XGBoost adds trees sequentially. We ran `RandomizedSearchCV` with three sampled settings per model and five spatially grouped folds, selecting by positive-class F1. A small search is practical on a laptop but is not exhaustive. CV scores are selection scores and may be optimistic. No untuned baseline was measured, so a tuning improvement is not claimed.

| Model | Test accuracy | Test precision | Test recall | Test F1 | CV F1 ± fold SD |
|---|---:|---:|---:|---:|---:|
{table}

The selected model is **{win}**, with CV F1 **{w['cv_f1_mean']:.3f}** and test F1 **{w['f1']:.3f}**. Fold standard deviation is not a confidence interval; small differences do not establish a statistically significant winner. Best settings:
{params}

## Post-training export
After all models were fitted and evaluated, we made `data/processed/synthetic_sample_30842.csv` with exactly **{r['post_training_export']['rows']}** rows, stratified by the synthetic label using seed {r['seed']}. Its label counts are {r['post_training_export']['label_counts']}. It was not the data used to fit the model. The full 40,000-row source remains unchanged; the model uses the {r['training_rows']}-row training partition, not all 40,000 for fitting.

## Basic concepts
Accuracy is the fraction of correct classifications. Precision asks how many predicted positives were positive; recall asks how many positives were found. F1 balances precision and recall. A confusion matrix compares true and predicted labels. A train/test split keeps test data away from fitting. Cross-validation repeats training on different training folds. Hyperparameters are settings chosen before a model is fitted. Bagging combines independent trees; boosting builds trees sequentially to improve errors.

## Viva questions
1. **Is this real GSI data?** No, all data and labels here are synthetic.
2. **Why split spatial blocks?** Similar nearby records should not be split freely across train and test.
3. **What is the target?** The generated binary `landslide` field.
4. **Why use three algorithms?** To compare a linear baseline and two tree ensembles.
5. **What is logistic regression?** A classifier using a weighted combination of inputs.
6. **What is Random Forest?** An ensemble that averages many decision trees.
7. **What is XGBoost?** An ensemble that builds decision trees sequentially.
8. **What is bagging?** Combining models trained with random variation.
9. **What is boosting?** Sequentially improving an ensemble with new models.
10. **What is cross-validation?** Testing settings across several training folds.
11. **What is RandomizedSearchCV?** It samples hyperparameter settings and compares them through cross-validation.
12. **Why use a pipeline?** It learns preprocessing only from each training fold.
13. **What is F1?** The harmonic mean of precision and recall.
14. **Why keep a test set?** To evaluate chosen settings on untouched rows.
15. **What is data leakage?** Information from evaluation or future observations entering model fitting.
16. **What is the 30,842-row file?** A stratified export created after training, not the training data.
17. **Can this warn people?** No; it has not been validated on real events and is not operational.
18. **Was GSI PCA used?** No; that separate PCA describes historical event dimensions.

## Reproduction
Run `py run_synthetic_training.py`. `src/synthetic_training.py` defines the split, models and search; `src/synthetic_outputs.py` creates reports and figures; `web/prepare_demo_data.py` scores website locations; `web/api/index.py` serves the saved winning pipeline. Repeated runs overwrite generated outputs but never the source CSV. Model performance may differ across package versions.
"""
    (root/"docs/SYNTHETIC_MODEL_TRAINING.md").write_text(text,encoding="utf-8")
    subprocess.run([sys.executable,str(root/"web/prepare_demo_data.py")],check=True,cwd=root)
