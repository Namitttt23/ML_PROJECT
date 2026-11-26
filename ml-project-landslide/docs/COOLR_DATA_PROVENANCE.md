# COOLR comparison dataset provenance

`data/processed/coolr_comparison_training.csv` is a CSV export of `C:/Users/aniru/ml/data/processed/training-v1.parquet` (776 rows). The parquet was read with pandas and exported with `DataFrame.to_csv(index=False)`; the source is unchanged.

- Source parquet SHA-256: `7427f7a8700110b41b41b4a812580f9b2e6d34b663525dfff64ddea0a744c011`
- Copied CSV SHA-256: `730439ac8d14619b971c7906eedab8d1ba187d983a281b83612184a65c7f81b0`
- Labels: 456 recorded COOLR events, 320 terrain-matched pseudo-absences. Pseudo-absences are not verified negatives.
- Source construction and extraction: `C:/Users/aniru/ml/docs/dataset-methodology.md` and `C:/Users/aniru/ml/docs/data-sources.md`.
- Source dates and features are retrospective; see the source documentation for sampling windows and provenance. This is not the GSI dataset.
