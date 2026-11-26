# LandslideGuard model training

## 1. Dataset and task
This experiment uses **NASA COOLR**, not the GSI inventory used for the PCA demonstration. The source is the previous workspace's `training-v1.parquet`, copied into `data/processed/coolr_comparison_training.csv`. It has 776 rows: 456 recorded landslides and 320 terrain-matched pseudo-absences. A pseudo-absence means no nearby report was found under the source sampling rules; it is **not** a verified safe or non-landslide site. The task is retrospective discrimination between these two groups, not a reliable future warning or an absolute risk prediction. No GSI PCA components or event measurements are used.

The positive reports were selected for reported rainfall triggers. Comparison locations are on similar terrain and paired with parent events on the same date. The old source documentation explains selection, Earth Engine processing and limits in `C:/Users/aniru/ml/docs/dataset-methodology.md` and `data-sources.md`. The copied dataset's SHA-256 is `730439ac8d14619b971c7906eedab8d1ba187d983a281b83612184a65c7f81b0`. Trigger labels, coordinates, IDs, event descriptions, sample provenance and future information are excluded from the predictor list.

## 2. Inputs and splitting
The 21 environmental inputs are: elevation_m, slope_deg, aspect_sin, aspect_cos, clay_pct_0_30cm, sand_pct_0_30cm, silt_pct_0_30cm, bulk_density_g_cm3_0_30cm, coarse_fragments_pct_0_30cm, rain_3h_mm, rain_6h_mm, rain_12h_mm, rain_24h_mm, rain_48h_mm, rain_72h_mm, rain_7d_mm, sm_surface_latest, sm_rootzone_latest, sm_surface_24h_mean, sm_surface_72h_mean, sm_rootzone_72h_mean. They describe terrain, soil, rainfall before the date, and soil moisture. Missing values are median-filled inside each training fold; an indicator records missingness. StandardScaler learns each feature's mean and standard deviation inside each training fold. All models use the same inputs. No categorical encoding is needed because inputs are numeric. No PCA is applied.

A train/test split means keeping some data aside while fitting a model. We grouped observations by 1-degree parent-event anchor blocks, keeping each event and its matched comparison locations together. Training has **592 rows** in **61 blocks**; the final test has **184 rows** in **16 blocks**. This groups by geography, but there is no distance buffer: locations near a block boundary can still be close. These data have been explored before, so the held-out set is not a new independent external dataset.

## 3. Three models
- **Logistic Regression** is a simple baseline. It combines inputs and passes the result through a function that outputs a score between zero and one.
- **Random Forest** averages many decision trees trained on different random samples and feature subsets. This is called bagging.
- **XGBoost** builds boosted decision trees in sequence, each trying to improve the existing model. That is boosting.

An ensemble combines multiple models, often trees. Bagging builds many models in parallel and combines them; boosting adds models sequentially. We compare all three rather than assuming one wins. Logistic Regression and Random Forest use class weights. XGBoost is evaluated with macro F1 to account for imbalance; it has no extra class weighting in this experiment.

## 4. Hyperparameter optimization and cross-validation
Hyperparameters are settings chosen before fitting, such as tree depth or logistic regularization. `RandomizedSearchCV` tries 10 sampled settings per algorithm. Each is tested with five spatially grouped folds of the training set; each fold takes a turn as validation while the other four train. Preprocessing is refit within each fold. The test set is not used for choosing parameters or the winner. Results use seed 20261102; CPU training and one job prevent nested parallelism.

Best settings:
- Logistic Regression: `{"model__C": 0.6735583041312183}`
- Random Forest: `{"model__max_depth": 8, "model__max_features": 0.7, "model__min_samples_leaf": 3, "model__min_samples_split": 8, "model__n_estimators": 244}`
- XGBoost: `{"model__colsample_bytree": 0.8481756575143349, "model__learning_rate": 0.03991646460869727, "model__max_depth": 3, "model__min_child_weight": 2, "model__n_estimators": 159, "model__reg_lambda": 7.028522194697204, "model__subsample": 0.7821861361247491}`

Search chooses the best of the sampled settings, but without a separate untuned baseline we cannot claim it improved performance. The best cross-validation result itself can be optimistic because multiple settings were tried.

## 5. Understanding scores
Accuracy is the fraction of correct predictions. Precision asks how many predicted items of a class were correct; recall asks how many actual items of that class were found. F1 combines precision and recall. Macro scores calculate each class separately, then average both equally. Positive recall refers to recorded landslide reports, not all future landslides. ROC-AUC measures ranking across thresholds. All are performance on a selected case-control sample, not real-world warning accuracy.

A confusion matrix shows actual classes as rows and predicted classes as columns. For this binary task, the upper left is correct pseudo-absences; upper right is false alarms on pseudo-absences; lower left is missed recorded events; lower right is correctly recognized recorded events. Pseudo-absence errors cannot be interpreted as verified true/false alarms in nature.

## 6. Actual results
| Model | Test accuracy | Test macro precision | Test macro recall | Test macro F1 | CV macro F1 ± SD | Test event recall |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.565 | 0.546 | 0.547 | 0.546 | 0.586 ± 0.045 | 0.623 |
| Random Forest | 0.690 | 0.707 | 0.717 | 0.689 | 0.679 ± 0.064 | 0.605 |
| XGBoost | 0.717 | 0.701 | 0.681 | 0.686 | 0.674 ± 0.054 | 0.833 |

**Selected model: Random Forest.** Its training-fold mean validation macro F1 was **0.679**, compared with **0.674** for the runner-up, a difference of **0.005**. Its held-out macro F1 was **0.689**, event recall **0.605**, and ROC-AUC **0.765**. Its average training-fold fit score was **0.918** versus validation **0.679**; a gap can suggest overfitting, but fold scores and small sample size make it uncertain. Fold standard deviation is not a confidence interval or proof that the winner is statistically better. Do not treat a small difference as conclusive. Comparison and class-specific scores are in `reports/training_summary.json`.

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
