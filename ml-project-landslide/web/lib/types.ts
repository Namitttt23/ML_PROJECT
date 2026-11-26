export type RiskLevel = "LOW" | "MODERATE" | "HIGH" | "CRITICAL";

export type EnvironmentalValues = {
  elevation_m: number;
  slope_deg: number;
  aspect_sin: number;
  aspect_cos: number;
  curvature: number;
  tpi: number;
  twi: number;
  ndvi: number;
  ndwi: number;
  rainfall_24h_mm: number;
  rainfall_72h_mm: number;
  rainfall_7d_mm: number;
  annual_rainfall_mm: number;
  soil_moisture: number;
  clay_pct: number;
  sand_pct: number;
  silt_pct: number;
  distance_to_road_m: number;
  distance_to_river_m: number;
  distance_to_fault_m: number;
  lulc: string;
  lithology: string;
};

export type RiskLocation = {
  id: string;
  state: string;
  district: string;
  region: string;
  latitude: number;
  longitude: number;
  riskScore: number;
  riskLevel: RiskLevel;
  factors: string[];
  features: EnvironmentalValues;
};


