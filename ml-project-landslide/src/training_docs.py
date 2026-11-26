"""Generate a simple explanation with measured model results."""
import json

def write_training_docs(root,r):
    metrics=r["metrics"]; winner=r["winner"];best=metrics[winner]
    ordered=sorted(metrics,key=lambda n:metrics[n]["cv_mean_macro_f1"],reverse=True)
    difference=best["cv_mean_macro_f1"]-metrics[ordered[1]]["cv_mean_macro_f1"]
    table="\n".join(f"| {n} | {m['accuracy']:.3f} | {m['precision_macro']:.3f} | {m['recall_macro']:.3f} | {m['f1_macro']:.3f} | {m['cv_mean_macro_f1']:.3f} ± {m['cv_std_macro_f1']:.3f} | {m['positive_recall']:.3f} |" for n,m in metrics.items())
    params="\n".join(f"- {n}: `{json.dumps(v)}`" for n,v in r["best_hyperparameters"].items())
    txt=f"""# LandslideGuard model training

## 1. Dataset and task
This experiment uses **NASA COOLR**, not the GSI inventory used for the PCA demonstration. The source is the previous workspace's `training-v1.parquet`, copied into `data/processed/coolr_comparison_training.csv`. It has {r['dataset_rows']} rows: {r['dataset_class_counts']['1']} recorded landslides and {r['dataset_class_counts']['0']} terrain-matched pseudo-absences. A pseudo-absence means no nearby report was found under the source sampling rules; it is **not** a verified safe or non-landslide site. The task is retrospective discrimination between these two groups, not a reliable future warning or an absolute risk prediction. No GSI PCA components or event measurements are used.

The positive reports were selected for reported rainfall triggers. Comparison locations are on similar terrain and paired with parent events on the same date. The old source documentation explains selection, Earth Engine processing and limits in `C:/Users/aniru/ml/docs/dataset-methodology.md` and `data-sources.md`. The copied dataset's SHA-256 is `{r['sha256']}`. Trigger labels, coordinates, IDs, event descriptions, sample provenance and future information are excluded from the predictor list.

## 2. Inputs and splitting
The {len(r['features'])} environmental inputs are: {', '.join(r['features'])}. They describe terrain, soil, rainfall before the date, and soil moisture. Missing values are median-filled inside each training fold; an indicator records missingness. StandardScaler learns each feature's mean and standard deviation inside each training fold. All models use the same inputs. No categorical encoding is needed because inputs are numeric. No PCA is applied.

A train/test split means keeping some data aside while fitting a model. We grouped observations by 1-degree parent-event anchor blocks, keeping each event and its matched comparison locations together. Training has **{r['train_rows']} rows** in **{r['train_blocks']} blocks**; the final test has **{r['test_rows']} rows** in **{r['test_blocks']} blocks**. This groups by geography, but there is no distance buffer: locations near a block boundary can still be close. These data have been explored before, so the held-out set is not a new independent external dataset.

## 3. Three models
- **Logistic Regression** is a simple baseline. It combines inputs and passes the result through a function that outputs a score between zero and one.
- **Random Forest** averages many decision trees trained on different random samples and feature subsets. This is called bagging.
- **XGBoost** builds boosted decision trees in sequence, each trying to improve the existing model. That is boosting.

An ensemble combines multiple models, often trees. Bagging builds many models in parallel and combines them; boosting adds models sequentially. We compare all three rather than assuming one wins. Logistic Regression and Random Forest use class weights. XGBoost is evaluated with macro F1 to account for imbalance; it has no extra class weighting in this experiment.

## 4. Hyperparameter optimization and cross-validation
Hyperparameters are settings chosen before fitting, such as tree depth or logistic regularization. `RandomizedSearchCV` tries 10 sampled settings per algorithm. Each is tested with five spatially grouped folds of the training set; each fold takes a turn as validation while the other four train. Preprocessing is refit within each fold. The test set is not used for choosing parameters or the winner. Results use seed {r['seed']}; CPU training and one job prevent nested parallelism.

Best settings:
{params}

Search chooses the best of the sampled settings, but without a separate untuned baseline we cannot claim it improved performance. The best cross-validation result itself can be optimistic because multiple settings were tried.

## 5. Understanding scores
Accuracy is the fraction of correct predictions. Precision asks how many predicted items of a class were correct; recall asks how many actual items of that class were found. F1 combines precision and recall. Macro scores calculate each class separately, then average both equally. Positive recall refers to recorded landslide reports, not all future landslides. ROC-AUC measures ranking across thresholds. All are performance on a selected case-control sample, not real-world warning accuracy.

A confusion matrix shows actual classes as rows and predicted classes as columns. For this binary task, the upper left is correct pseudo-absences; upper right is false alarms on pseudo-absences; lower left is missed recorded events; lower right is correctly recognized recorded events. Pseudo-absence errors cannot be interpreted as verified true/false alarms in nature.

## 6. Actual results
| Model | Test accuracy | Test macro precision | Test macro recall | Test macro F1 | CV macro F1 ± SD | Test event recall |
|---|---:|---:|---:|---:|---:|---:|
{table}

**Selected model: {winner}.** Its training-fold mean validation macro F1 was **{best['cv_mean_macro_f1']:.3f}**, compared with **{metrics[ordered[1]]['cv_mean_macro_f1']:.3f}** for the runner-up, a difference of **{difference:.3f}**. Its held-out macro F1 was **{best['f1_macro']:.3f}**, event recall **{best['positive_recall']:.3f}**, and ROC-AUC **{best['roc_auc']:.3f}**. Its average training-fold fit score was **{best['cv_train_mean_macro_f1']:.3f}** versus validation **{best['cv_mean_macro_f1']:.3f}**; a gap can suggest overfitting, but fold scores and small sample size make it uncertain. Fold standard deviation is not a confidence interval or proof that the winner is statistically better. Do not treat a small difference as conclusive. Comparison and class-specific scores are in `reports/training_summary.json`.

## 7. Code and outputs
`run_training.py` calls `src/train_models.py`. `load_data` verifies labels and grouping, `make_split` groups samples, and `candidates` defines the three pipelines and search spaces. `train` runs grouped CV. `src/evaluate_models.py` computes test metrics, plots and saves the winning fitted pipeline. `src/training_docs.py` generates this document from real results. `models/best_model.joblib` includes fitted imputation, scaling and estimator. `reports/holdout_predictions.csv` records holdout scores. Figures and CSV/JSON reports contain the measured results.

## 8. Viva questions
1. **What is the target?** Whether a row is a recorded report or an unverified pseudo-absence.
2. **Why is a pseudo-absence uncertain?** No report nearby does not prove no landslide occurred.
3. **Is this GSI classification?** No; this experiment uses the older COOLR dataset.
4. **Why exclude event size?** It is known after an event and would leak information into advance prediction.
5. **What is a training set?** Data used to fit model parameters.
6. **What is a test set?** Data held aside for final evaluation.
7. **Why group locations?** Nearby events can be similar and cause overly optimistic results.
8. **What is a spatial block?** A geographic grouping used to keep related observations together.
9. **What is cross-validation?** Repeated training/validation using different folds of training data.
10. **What is a pipeline?** A sequence that learns preprocessing and a model together.
11. **Why fit imputation inside folds?** To prevent validation values influencing training.
12. **What is logistic regression?** A baseline model producing class scores from a weighted combination of inputs.
13. **What is Random Forest?** A collection of decision trees combined by averaging or voting.
14. **What is XGBoost?** An implementation of boosted decision trees.
15. **Bagging versus boosting?** Bagging combines separate trees; boosting adds trees sequentially.
16. **What is RandomizedSearchCV?** It samples settings and compares them with cross-validation.
17. **What is macro F1?** F1 computed per class, then averaged equally.
18. **What is recall?** The fraction of actual class examples found.
19. **What is a confusion matrix?** A table of actual versus predicted classes.
20. **Does high test score prove reliable forecasting?** No; this sample is selected and comparison labels are uncertain.
21. **Why is prior PCA not used?** It describes event sizes after landslides and would leak post-event information.
22. **What is overfitting?** Learning details of training data that do not generalize well.

## 9. Limits and next steps
Use verified labels or a carefully justified presence-only study, more representative events and comparison locations, documented pre-event measurements, a new external geographic and temporal test, calibration with representative prevalence, and expert review. The current group split has no geographic buffer, the data are small and selected, and the positive rainfall-trigger filter can bias comparisons. Scores are not calibrated landslide probabilities or official warnings.
"""
    (root/"docs/MODEL_TRAINING.md").write_text(txt,encoding="utf-8")
