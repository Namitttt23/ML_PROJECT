from __future__ import annotations

import math
import joblib
import pandas as pd
from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT
FEATURES = [
    "elevation_m", "slope_deg", "aspect_sin", "aspect_cos", "curvature",
    "tpi", "twi", "ndvi", "ndwi", "rainfall_24h_mm", "rainfall_72h_mm",
    "rainfall_7d_mm", "annual_rainfall_mm", "soil_moisture", "clay_pct",
    "sand_pct", "silt_pct", "distance_to_road_m", "distance_to_river_m",
    "distance_to_fault_m", "lulc", "lithology",
]
DEFAULT_VALUES = {
    "elevation_m": 983.6500000000001,
    "slope_deg": 19.39,
    "aspect_sin": -0.0021,
    "aspect_cos": -0.01025,
    "curvature": -0.0092,
    "tpi": -0.54,
    "twi": 8.11,
    "ndvi": 0.6729,
    "ndwi": 0.0698,
    "rainfall_24h_mm": 7.9,
    "rainfall_72h_mm": 28.08,
    "rainfall_7d_mm": 67.31,
    "annual_rainfall_mm": 2214.5,
    "soil_moisture": 0.2199,
    "clay_pct": 32.265,
    "sand_pct": 33.02,
    "silt_pct": 31.17,
    "distance_to_road_m": 882.2,
    "distance_to_river_m": 799.6,
    "distance_to_fault_m": 4125.45,
    "lulc": "forest",
    "lithology": "metamorphic",
}

app = FastAPI(title="LandslideGuard", docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class PredictionRequest(BaseModel):
    location_name: str = Field(default="Selected location", max_length=120)
    elevation_m: float | None = None
    slope_deg: float | None = None
    aspect_sin: float | None = None
    aspect_cos: float | None = None
    curvature: float | None = None
    tpi: float | None = None
    twi: float | None = None
    ndvi: float | None = None
    ndwi: float | None = None
    rainfall_24h_mm: float | None = None
    rainfall_72h_mm: float | None = None
    rainfall_7d_mm: float | None = None
    annual_rainfall_mm: float | None = None
    soil_moisture: float | None = None
    clay_pct: float | None = None
    sand_pct: float | None = None
    silt_pct: float | None = None
    distance_to_road_m: float | None = None
    distance_to_river_m: float | None = None
    distance_to_fault_m: float | None = None
    lulc: str | None = None
    lithology: str | None = None


@lru_cache(maxsize=1)
def load_model():
    return joblib.load(WEB / "model" / "xgboost_synthetic_model.joblib")

@lru_cache(maxsize=1)
def load_defaults() -> dict:
    # Keep the fallback inside the function bundle; Vercel does not include
    # unrelated public files in a Python function by default.
    return DEFAULT_VALUES.copy()


def risk_level(score: float) -> Literal["LOW", "MODERATE", "HIGH", "CRITICAL"]:
    if score < 0.25:
        return "LOW"
    if score < 0.50:
        return "MODERATE"
    if score < 0.85:
        return "HIGH"
    return "CRITICAL"


def explain(values: dict) -> list[str]:
    signals: list[tuple[float, str]] = []
    checks = [
        (values["rainfall_72h_mm"] >= 100, 0.32, "Heavy accumulated rainfall"),
        (values["rainfall_24h_mm"] >= 50, 0.27, "High 24-hour rainfall"),
        (values["rainfall_7d_mm"] >= 200, 0.24, "Sustained weekly rainfall"),
        (values["soil_moisture"] >= 0.42, 0.28, "Elevated soil saturation"),
        (values["slope_deg"] >= 25, 0.26, "Steep terrain"),
        (values["elevation_m"] >= 2000, 0.12, "High-elevation terrain"),
        (values["ndvi"] < 0.30, 0.13, "Sparse vegetation cover"),
        (values["distance_to_river_m"] <= 250, 0.10, "Near a river channel"),
        (values["distance_to_fault_m"] <= 350, 0.09, "Near a mapped fault zone"),
        (values["distance_to_road_m"] <= 250, 0.07, "Near a road corridor"),
    ]
    signals.extend((weight, label) for passed, weight, label in checks if passed)
    signals.sort(key=lambda item: -item[0])
    if signals:
        return [label for _, label in signals[:3]]
    return [
        "Rainfall below elevated screening thresholds",
        "Slope below the steep-terrain threshold",
        "Soil moisture below the elevated range",
    ]


def predict_score(values: dict) -> float:
    frame = pd.DataFrame([{name: values[name] for name in FEATURES}])
    return float(load_model().predict_proba(frame)[0, 1])


@app.get("/health")
@app.get("/api/health", include_in_schema=False)
@app.get("/api/index", include_in_schema=False)
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
@app.post("/api/predict", include_in_schema=False)
@app.post("/api/index", include_in_schema=False)
def predict(request: PredictionRequest) -> dict:
    values = load_defaults()
    supplied = request.model_dump(exclude={"location_name"}, exclude_none=True)
    values.update(supplied)
    score = predict_score(values)
    return {
        "riskScore": round(score, 2),
        "riskLevel": risk_level(score),
        "factors": explain(values),
    }
