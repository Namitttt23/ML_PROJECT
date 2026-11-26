# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

delegated: Next.js map interface and a tiny FastAPI prediction service, following the requested Vercel deployment path where available.

## Users

Inferred from the project brief: a college-project evaluator or student exploring landslide susceptibility, checking locations on an India map, and submitting a manual environmental assessment.

## Product Purpose

LandslideGuard makes terrain and environmental risk estimates legible in a map-focused academic demonstration. Success is a user inspecting a mapped location, entering environmental values, receiving an XGBoost-derived risk score with factors, and recording a temporary field observation.

## Positioning

An India-wide demonstration that exposes environmental inputs and model-derived risk in one field-research map interface.

## Operating Context

The interface supports quick desktop and mobile demonstrations. Users can inspect representative map locations, assess a location manually, and add a field observation that lasts only for the current browser session.

## Capabilities and Constraints

- Train an XGBoost classifier on `landslideguard_synthetic_india.csv`, using environmental predictors and grouped splitting by `spatial_block_id`.
- Exclude identifying, geographic, temporal, grouping, and redundant aspect metadata from model features.
- Provide only `GET /health` and `POST /predict` in the API.
- Use MapLibre GL JS with a no-key OpenStreetMap-derived basemap.
- Field reports are unverified and in-memory in the browser only. No database, account system, file upload, persistent alert, or background processing.
- The deployed model performs CPU inference; local training uses CUDA only.
- Inferred from the explicit brief. Open implementation decision: deployment provider depends on existing authorization and runtime compatibility.

## Brand Commitments

The product name is LandslideGuard. Use calm, clear operational language and the phrase “Terrain risk, made legible.” The requested visual direction is an extremely minimal, premium, scientific, editorial Field Research Console with warm whites, near-black text, thin borders, generous spacing, and risk colors reserved for risk states.

## Evidence on Hand

- `landslideguard_synthetic_india.csv`: 40,000 synthetic India-wide records. These are generated values, not observations or validated ground truth.
- `LANDSLIDEGUARD_SYNTHETIC_DATASET_README.md` and `landslideguard_data_dictionary.csv` describe the dataset and intended feature use.
- `train_xgboost_synthetic.py` is the existing baseline training script.
- No field validation, authentic inventory, or live satellite measurements are supplied. Do not imply otherwise.

## Product Principles

- Make the map and the environmental evidence easy to inspect.
- Keep model output explainable through visible inputs and deterministic factors.
- Label synthetic and unverified information clearly.
- Keep the demonstration small, temporary, and usable on mobile.
