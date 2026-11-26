# Synthetic model comparison and viva

## Data and goal
We used the complete 40,000-row synthetic dataset from the original LandslideGuard project, not GSI or real NASA/GSI observations. It has 11973 synthetic positive labels and 28027 synthetic negative labels. The SHA-256 of the copied dataset is `7a095186db89b4ad67c547f9be84bf6d1d042f2734952ba49a8d9e8428a6e4b4`. Inputs are generated values, so the results do not measure real-world landslide prediction. The full data was split into 33008 training and 6992 test rows by spatial block; entire blocks stay together. Fitting and tuning use only training rows, and the held-out test is assessed after selecting the model.

We use 20 numeric environmental features and two categorical fields: elevation_m, slope_deg, aspect_sin, aspect_cos, curvature, tpi, twi, ndvi, ndwi, rainfall_24h_mm, rainfall_72h_mm, rainfall_7d_mm, annual_rainfall_mm, soil_moisture, clay_pct, sand_pct, silt_pct, distance_to_road_m, distance_to_river_m, distance_to_fault_m, lulc, lithology. The pipeline learns median imputation, scaling and one-hot encoding separately within each training fold. Coordinates, dates and identifiers are excluded.

## Model selection
Logistic Regression is a linear baseline; Random Forest averages independently trained trees; XGBoost adds trees sequentially. We ran `RandomizedSearchCV` with three sampled settings per model and five spatially grouped folds, selecting by positive-class F1. A small search is practical on a laptop but is not exhaustive. CV scores are selection scores and may be optimistic. No untuned baseline was measured, so a tuning improvement is not claimed.

| Model | Test accuracy | Test precision | Test recall | Test F1 | CV F1 ± fold SD |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.752 | 0.693 | 0.403 | 0.509 | 0.472 ± 0.017 |
| Random Forest | 0.744 | 0.669 | 0.391 | 0.493 | 0.451 ± 0.010 |
| XGBoost | 0.741 | 0.648 | 0.411 | 0.503 | 0.469 ± 0.011 |

The selected model is **Logistic Regression**, with CV F1 **0.472** and test F1 **0.509**. Fold standard deviation is not a confidence interval; small differences do not establish a statistically significant winner. Best settings:
- Logistic Regression: `{"model__C": 7.510315319800209}`
- Random Forest: `{"model__max_depth": null, "model__max_features": 0.7, "model__min_samples_leaf": 6, "model__n_estimators": 64}`
- XGBoost: `{"model__colsample_bytree": 0.8436350297118407, "model__learning_rate": 0.18214744423753768, "model__max_depth": 5, "model__n_estimators": 151, "model__subsample": 0.8996646210492591}`

## Post-training export
After all models were fitted and evaluated, we made `data/processed/synthetic_sample_30842.csv` with exactly **30842** rows, stratified by the synthetic label using seed 42. Its label counts are {'0': 21610, '1': 9232}. It was not the data used to fit the model. The full 40,000-row source remains unchanged; the model uses the 33008-row training partition, not all 40,000 for fitting.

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
