# LandslideGuard: preprocessing and PCA

## 1. Introduction
We use the Geological Survey of India landslide inventory, `GSI_Landslide_Inventory.csv`. The goal in this stage is to understand recorded landslides, clean their data and demonstrate PCA. This stage does not train a risk prediction model.

## 2. Original dataset
The file has **30,842 rows and 54 columns**. Coordinates show recorded locations. State and district describe administrative location. Movement type and triggering describe reported events; geology is a description of local material. Length, width, depth, height, area and volume describe events after they occurred. The source does not contain an explicit event-year column; `INITIATION` contains many plausible years and many zeros, but its meaning has not been verified from a data dictionary; it is preserved and not treated as a confirmed event year. Complete column types and values are in `reports/data_quality_report.json`.

## 3. Problems found
- Missing or placeholder values are present. Most affected columns: REPORT_LANDSLIDE: 30,587 (99.2%); PERSONS_DEATH: 29,931 (97.0%); LIVESTOCK_AFFECTED: 29,784 (96.6%); PEOPLE_AFFECTED: 29,780 (96.6%); PHOTOS: 28,607 (92.8%); REPORT: 27,806 (90.2%).
- Exact duplicate rows: **0**. Repeated coordinate rows beyond the first: **2,468**. There are 3,920 distinct coordinate pairs within 100 m; close points can still represent different events.
- Physical measurement zero/negative counts: LENGTH: 892 zeros and 0 negatives, WIDTH: 790 zeros and 0 negatives, DEPTH: 6,941 zeros and 0 negatives, HEIGHT: 3,414 zeros and 1 negatives, LS_AREA: 11,129 zeros and 0 negatives, LS_VOLUME: 12,423 zeros and 0 negatives. These zero measurements commonly act as missing values; no claim is made that every zero was independently verified.
- Case and whitespace vary in categorical descriptions. Numeric extremes also exist; IQR counts are in `reports/preprocessing_summary.json` and row-level flags are in `data/processed/outlier_flags.csv`; they are not proof of errors.
- A blank string or a documented placeholder counts as missing in the original quality report. Numeric zero counts are reported separately.

## 4. Data cleaning
Exact full-row duplicates removed: **0**. We kept all other events, including nearby locations. Strings are trimmed, internal whitespace normalized and explicit placeholder strings replaced by missing values. Clearly identified spelling/case variants are standardized through small dictionaries. Mixed or uncertain trigger descriptions retain their original meaning. Global latitude/longitude bounds are checked. Missing or malformed coordinates remain missing; rows are not deleted. Positive physical size is required for the six measurements, so zero and negative values are set to missing, not guessed.

## 5. Missing value handling
`NaN` means a value is unknown, not zero. The cleaned file keeps missing values. For this descriptive PCA, we use **complete cases**, not median filling: all six measurements must be present and positive. This leaves **15,342** events and excludes **15,500** from PCA only. These selected events may not represent the entire inventory. Median imputation is an alternative for a future model, but it must be learned on its training set only to avoid leakage. Missingness can bias analysis even after filling values.

## 6. Feature engineering
For each of the six dimensions, a `_missing` flag is 1 when the cleaned value is missing and 0 otherwise. `log1p_ls_area` and `log1p_ls_volume` are log(1 + value) for positive known values and remain missing otherwise; they make skewed distributions easier to examine. `trigger_group` maps only the explicitly listed rainfall, heavy rainfall, anthropogenic and road-cutting labels; unclassified descriptions remain missing in this derived column and are still present in `TRIGGERING`. Added fields: LENGTH_missing, WIDTH_missing, DEPTH_missing, HEIGHT_missing, LS_AREA_missing, LS_VOLUME_missing, log1p_ls_area, log1p_ls_volume, trigger_group. Original raw file remains unchanged.

## 7. Feature selection
PCA uses LENGTH, WIDTH, DEPTH, HEIGHT, LS_AREA, LS_VOLUME. These measurements describe events already observed; using them to predict a future landslide would leak post-event information. IDs, text descriptions, coordinates and outcomes are not PCA inputs. Potential advance susceptibility variables require separate pre-event terrain, lithology, rainfall or soil data, obtained without using future information. This inventory alone does not supply verified negative locations.

## 8. Correlation analysis
The heatmap shows Pearson correlations calculated for each available pair of cleaned dimensions. Spearman correlations and the number of available pairs are also saved. Strong Pearson pairs (|r| >= 0.8): LENGTH / WIDTH: r=0.966 (n=29,867) Correlation measures association, not causation; pairwise counts can differ. Correlation can indicate redundant measurements, but it does not prove one caused another. Large values can strongly affect Pearson correlation.

## 9. StandardScaler
Length, area and volume have different units and ranges. `StandardScaler` subtracts each feature's mean and divides by its standard deviation, so large numeric units do not automatically dominate PCA. It is fitted on the selected PCA sample. In future predictive work, fitting must use training data only.

## 10. Principal Component Analysis
PCA finds new directions (principal components) that summarize variation in standardized inputs. PC1 is the direction with the greatest variance; PC2 is the next, perpendicular direction. Their actual contributions are in `reports/pca_loadings.csv`, not fixed names such as "risk".

We start with **6 dimensions** across **15,342 complete events**. PC1 explains **42.31%**; PC2 explains **19.76%**. The first two together retain **62.06%**. To retain at least 90%, we need **4 components** (92.26% retained; 7.74% omitted). To retain at least 95%, we need **5 components** (99.80% retained). The saved pipeline retains all components; the first 4 provide the 90% representation. Variance retained is not classification accuracy and PCA does not predict landslides.

## 11. Before vs after
| Metric | Before | After |
|---|---:|---:|
| Rows | 30,842 | 30,842 |
| Columns | 54 | 63 |
| Missing values, original columns only | 419,431 | 455,021 |
| Exact duplicate rows | 0 | 0 |
| PCA dimensions, complete-case sample | 6 | 4 for >=90% |

Missing counts include the same original columns and missing-string rules; the increase can reflect zeros/invalid values identified as unknown. The added features intentionally include missing values. PCA uses only complete cases, not all inventory rows.

## 12. Python scripts
- `run_preprocessing.py`: discovers the single source file and runs the workflow.
- `src/data_exploration.py`: `profile` counts missing values, categories, duplicates and nearby coordinates; `iqr_summary` flags outliers.
- `src/preprocessing.py`: `clean_inventory` applies explicit, conservative rules.
- `src/feature_engineering.py`: `add_features` adds indicators and log transforms.
- `src/correlation_analysis.py`: `correlations` exports matrices and pair counts.
- `src/pca_analysis.py`: `run_pca` selects complete rows, scales, fits PCA and saves outputs.
- `src/figures.py`: creates labelled PNG charts.
- `src/documentation.py`: builds this document using current results.
- `tests/test_preprocessing.py`: checks cleaning, feature logic and PCA behavior.

## 13. Teacher viva questions
1. **What is preprocessing?** Preparing raw data for reliable analysis.
2. **Why is it needed?** Raw records may contain inconsistent labels or unknown values.
3. **What is NaN?** A marker for a missing numeric value.
4. **Why keep missing values?** An unknown value is not a known zero.
5. **Why treat zero size as missing?** A recorded landslide normally has positive size; these values likely indicate unrecorded measurements.
6. **What is a duplicate?** An exactly repeated full record; nearby coordinates alone do not prove duplication.
7. **Why keep outliers?** Large landslides can be real. IQR flags require investigation.
8. **What is IQR?** The difference between the 75th and 25th percentiles.
9. **What is feature engineering?** Creating useful fields from existing information.
10. **Why add missing indicators?** They record which measurements are unknown.
11. **Why use a log transform?** It makes large ranges easier to view, without inventing data.
12. **What is correlation?** A measure of how variables vary together, not proof of cause.
13. **What is StandardScaler?** A transformation that centers each feature and scales its standard deviation to one.
14. **What is PCA?** A method creating new perpendicular axes that summarize variation.
15. **What is PC1?** The direction capturing the largest variance in scaled data.
16. **What is explained variance?** The fraction of input variation represented by a component.
17. **Is explained variance accuracy?** No; PCA is unsupervised and has no classifier accuracy.
18. **PCA versus feature selection?** PCA combines variables; feature selection keeps a subset of original variables.
19. **Why cannot presence-only records train a normal binary classifier?** There are no verified non-landslide labels to compare with recorded landslides.
20. **What is data leakage?** Using information unavailable at prediction time, or allowing evaluation data to influence training.
21. **Why not use landslide volume for advance prediction?** It is observed after the landslide.
22. **Why use XGBoost later?** It can model nonlinear relationships, but still needs suitable labels, predictors and independent evaluation.
23. **Why use geographic splits?** Nearby events can be similar; separate areas give a more realistic test of generalization.
24. **Why complete-case PCA?** It avoids inventing unknown values, but selects a potentially biased subset.
25. **Why no year plot?** An explicit, verified event-year field is absent; identifiers and initiation are not assumed to be years.

## 14. Limitations and next steps
This is a presence-only inventory. Reported dimensions and triggers describe past events. Locations and missingness can be uneven, and extreme values need source verification. A future classifier needs defensible non-event samples or an appropriate presence-only method, independently sourced pre-event features, geographic/time separation, careful validation, and calibration. Compare Logistic Regression, Random Forest and XGBoost only after these requirements are met. No susceptibility accuracy or operational warning is claimed here.
