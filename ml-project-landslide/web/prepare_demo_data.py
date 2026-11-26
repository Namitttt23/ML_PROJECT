"""Export a small map sample and transparent, data-derived defaults."""

import json
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "web" / "public"
FEATURES = [
    "elevation_m", "slope_deg", "aspect_sin", "aspect_cos", "curvature",
    "tpi", "twi", "ndvi", "ndwi", "rainfall_24h_mm", "rainfall_72h_mm",
    "rainfall_7d_mm", "annual_rainfall_mm", "soil_moisture", "clay_pct",
    "sand_pct", "silt_pct", "distance_to_road_m", "distance_to_river_m",
    "distance_to_fault_m", "lulc", "lithology",
]


def risk_level(score: float) -> str:
    if score < 0.25:
        return "LOW"
    if score < 0.50:
        return "MODERATE"
    if score < 0.85:
        return "HIGH"
    return "CRITICAL"


def factors(row: dict) -> list[str]:
    checks = [
        (row["rainfall_72h_mm"] >= 100, 0.32, "Heavy accumulated rainfall"),
        (row["rainfall_24h_mm"] >= 50, 0.27, "High 24-hour rainfall"),
        (row["rainfall_7d_mm"] >= 200, 0.24, "Sustained weekly rainfall"),
        (row["soil_moisture"] >= 0.42, 0.28, "Elevated soil saturation"),
        (row["slope_deg"] >= 25, 0.26, "Steep terrain"),
        (row["elevation_m"] >= 2000, 0.12, "High-elevation terrain"),
        (row["ndvi"] < 0.30, 0.13, "Sparse vegetation cover"),
        (row["distance_to_river_m"] <= 250, 0.10, "Near a river channel"),
        (row["distance_to_fault_m"] <= 350, 0.09, "Near a mapped fault zone"),
        (row["distance_to_road_m"] <= 250, 0.07, "Near a road corridor"),
    ]
    signals = sorted(((weight, label) for passed, weight, label in checks if passed), reverse=True)
    if signals:
        return [label for _, label in signals[:3]]
    return [
        "Rainfall below elevated screening thresholds",
        "Slope below the steep-terrain threshold",
        "Soil moisture below the elevated range",
    ]


def main() -> None:
    PUBLIC.mkdir(exist_ok=True)
    df = pd.read_csv(ROOT / "data" / "raw" / "landslideguard_synthetic_india.csv")
    numeric = [name for name in FEATURES if name not in {"lulc", "lithology"}]
    defaults = {name: float(df[name].median()) for name in numeric}
    defaults.update({name: str(df[name].mode().iloc[0]) for name in ["lulc", "lithology"]})
    (PUBLIC / "model-defaults.json").write_text(json.dumps(defaults, separators=(",", ":")), encoding="utf-8")

    pieces = [
        group.sample(n=min(24, len(group)), random_state=42)
        for _, group in df.groupby("state", sort=True)
    ]
    sample = pd.concat(pieces).sample(frac=1, random_state=42).reset_index(drop=True)
    model = joblib.load(ROOT / "web" / "model" / "xgboost_synthetic_model.joblib")
    scores = model.predict_proba(sample[FEATURES])[:, 1]
    locations = []
    for index, (_, source) in enumerate(sample.iterrows()):
        row = source[FEATURES].to_dict()
        row = {key: (str(value) if key in {"lulc", "lithology"} else float(value)) for key, value in row.items()}
        score = float(scores[index])
        locations.append(
            {
                "id": str(source["sample_id"]),
                "state": str(source["state"]),
                "district": str(source["district"]),
                "region": str(source["region"]),
                "latitude": float(source["latitude"]),
                "longitude": float(source["longitude"]),
                "riskScore": round(score, 4),
                "riskLevel": risk_level(score),
                "factors": factors(row),
                "features": row,
            }
        )
    (PUBLIC / "locations.json").write_text(json.dumps(locations, separators=(",", ":")), encoding="utf-8")
    (PUBLIC / "holdout-metrics.json").write_text(
        json.dumps(json.loads((ROOT / "reports" / "synthetic_training_summary.json").read_text(encoding="utf-8"))["metrics"][json.loads((ROOT / "reports" / "synthetic_training_summary.json").read_text(encoding="utf-8"))["winner"]]), encoding="utf-8"
    )
    print(f"Exported {len(locations)} representative locations across {sample['state'].nunique()} states")


if __name__ == "__main__":
    main()
