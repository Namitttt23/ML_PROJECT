"""Write teacher-friendly documentation from the current run's actual outputs."""

def write_docs(root,q,s,p):
    n=p["components_for_90_percent"]; m=p["components_for_95_percent"]
    ratios=p["explained_variance_ratio"]; cum=p["cumulative_variance_ratio"]
    missing=sorted(q["missing_values"].items(),key=lambda x:x[1]["count"],reverse=True)[:6]
    top="; ".join(f"{c}: {v['count']:,} ({v['percent']:.1f}%)" for c,v in missing)
    zeros=", ".join(f"{c}: {v['zero']:,} zeros and {v['negative']:,} negatives" for c,v in s["decisions"]["invalid_measurements_and_coordinates"].items() if isinstance(v,dict))
    strong="; ".join(f"{x['features'][0]} / {x['features'][1]}: r={x['pearson']:.3f} (n={x['pair_count']:,})" for x in s["strong_pearson_pairs"]) or "No measurement pairs reached |r| >= 0.8."
    extras=", ".join(s["added_columns"])
    text=f"""# LandslideGuard: preprocessing and PCA

## 1. Introduction
We use the Geological Survey of India landslide inventory, `{q['source_file']}`. The goal in this stage is to understand recorded landslides, clean their data and demonstrate PCA. This stage does not train a risk prediction model.

## 2. Original dataset
The file has **{q['rows']:,} rows and {q['columns']} columns**. Coordinates show recorded locations. State and district describe administrative location. Movement type and triggering describe reported events; geology is a description of local material. Length, width, depth, height, area and volume describe events after they occurred. The source does not contain an explicit event-year column; `INITIATION` contains many plausible years and many zeros, but its meaning has not been verified from a data dictionary; it is preserved and not treated as a confirmed event year. Complete column types and values are in `reports/data_quality_report.json`.

## 3. Problems found
- Missing or placeholder values are present. Most affected columns: {top}.
- Exact duplicate rows: **{q['exact_duplicate_rows']:,}**. Repeated coordinate rows beyond the first: **{q['repeated_coordinate_rows_beyond_first']:,}**. There are {q['unique_coordinate_pairs_within_100m']:,} distinct coordinate pairs within 100 m; close points can still represent different events.
- Physical measurement zero/negative counts: {zeros}. These zero measurements commonly act as missing values; no claim is made that every zero was independently verified.
- Case and whitespace vary in categorical descriptions. Numeric extremes also exist; IQR counts are in `reports/preprocessing_summary.json` and row-level flags are in `data/processed/outlier_flags.csv`; they are not proof of errors.
- A blank string or a documented placeholder counts as missing in the original quality report. Numeric zero counts are reported separately.

## 4. Data cleaning
Exact full-row duplicates removed: **{s['decisions']['exact_duplicate_rows_removed']:,}**. We kept all other events, including nearby locations. Strings are trimmed, internal whitespace normalized and explicit placeholder strings replaced by missing values. Clearly identified spelling/case variants are standardized through small dictionaries. Mixed or uncertain trigger descriptions retain their original meaning. Global latitude/longitude bounds are checked. Missing or malformed coordinates remain missing; rows are not deleted. Positive physical size is required for the six measurements, so zero and negative values are set to missing, not guessed.

## 5. Missing value handling
`NaN` means a value is unknown, not zero. The cleaned file keeps missing values. For this descriptive PCA, we use **complete cases**, not median filling: all six measurements must be present and positive. This leaves **{p['eligible_complete_cases']:,}** events and excludes **{p['excluded_incomplete_cases']:,}** from PCA only. These selected events may not represent the entire inventory. Median imputation is an alternative for a future model, but it must be learned on its training set only to avoid leakage. Missingness can bias analysis even after filling values.

## 6. Feature engineering
For each of the six dimensions, a `_missing` flag is 1 when the cleaned value is missing and 0 otherwise. `log1p_ls_area` and `log1p_ls_volume` are log(1 + value) for positive known values and remain missing otherwise; they make skewed distributions easier to examine. `trigger_group` maps only the explicitly listed rainfall, heavy rainfall, anthropogenic and road-cutting labels; unclassified descriptions remain missing in this derived column and are still present in `TRIGGERING`. Added fields: {extras}. Original raw file remains unchanged.

## 7. Feature selection
PCA uses {', '.join(p['features'])}. These measurements describe events already observed; using them to predict a future landslide would leak post-event information. IDs, text descriptions, coordinates and outcomes are not PCA inputs. Potential advance susceptibility variables require separate pre-event terrain, lithology, rainfall or soil data, obtained without using future information. This inventory alone does not supply verified negative locations.

## 8. Correlation analysis
The heatmap shows Pearson correlations calculated for each available pair of cleaned dimensions. Spearman correlations and the number of available pairs are also saved. Strong Pearson pairs (|r| >= 0.8): {strong} Correlation measures association, not causation; pairwise counts can differ. Correlation can indicate redundant measurements, but it does not prove one caused another. Large values can strongly affect Pearson correlation.

## 9. StandardScaler
Length, area and volume have different units and ranges. `StandardScaler` subtracts each feature's mean and divides by its standard deviation, so large numeric units do not automatically dominate PCA. It is fitted on the selected PCA sample. In future predictive work, fitting must use training data only.

## 10. Principal Component Analysis
PCA finds new directions (principal components) that summarize variation in standardized inputs. PC1 is the direction with the greatest variance; PC2 is the next, perpendicular direction. Their actual contributions are in `reports/pca_loadings.csv`, not fixed names such as "risk".

We start with **{p['input_dimensions']} dimensions** across **{p['eligible_complete_cases']:,} complete events**. PC1 explains **{ratios[0]*100:.2f}%**; PC2 explains **{ratios[1]*100:.2f}%**. The first two together retain **{cum[1]*100:.2f}%**. To retain at least 90%, we need **{n} components** ({p['variance_at_90_percent_components']*100:.2f}% retained; {(1-p['variance_at_90_percent_components'])*100:.2f}% omitted). To retain at least 95%, we need **{m} components** ({p['variance_at_95_percent_components']*100:.2f}% retained). The saved pipeline retains all components; the first {n} provide the 90% representation. Variance retained is not classification accuracy and PCA does not predict landslides.

## 11. Before vs after
| Metric | Before | After |
|---|---:|---:|
| Rows | {s['original_rows']:,} | {s['cleaned_rows']:,} |
| Columns | {s['original_columns']} | {s['cleaned_columns']} |
| Missing values, original columns only | {s['original_missing_original_columns']:,} | {s['cleaned_missing_original_columns']:,} |
| Exact duplicate rows | {q['exact_duplicate_rows']:,} | {s['exact_duplicates_after']:,} |
| PCA dimensions, complete-case sample | {p['input_dimensions']} | {n} for >=90% |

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
"""
    (root/"docs"/"PREPROCESSING.md").write_text(text,encoding="utf-8")
