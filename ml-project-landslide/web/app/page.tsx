"use client";

import dynamic from "next/dynamic";
import { useEffect, useId, useMemo, useRef, useState, type FormEvent, type KeyboardEvent as ReactKeyboardEvent } from "react";
import {
  ArrowUpRight,
  ChevronDown,
  CircleHelp,
  MapPin,
  Radar,
  X,
} from "lucide-react";
import type { EnvironmentalValues, RiskLevel, RiskLocation } from "@/lib/types";

const RiskMap = dynamic(() => import("@/components/RiskMap"), { ssr: false });

const API_BASE = (process.env.NEXT_PUBLIC_API_BASE_URL ?? "").replace(/\/$/, "");
const riskTone: Record<RiskLevel, string> = {
  LOW: "tone-low",
  MODERATE: "tone-moderate",
  HIGH: "tone-high",
  CRITICAL: "tone-critical",
};

const fieldGroups: { title: string; items: { key: keyof EnvironmentalValues; label: string; unit: string; step: string }[] }[] = [
  { title: "Terrain", items: [
    { key: "aspect_sin", label: "Aspect sine", unit: "", step: "0.01" },
    { key: "aspect_cos", label: "Aspect cosine", unit: "", step: "0.01" },
    { key: "curvature", label: "Curvature", unit: "", step: "0.001" },
    { key: "tpi", label: "Topographic position", unit: "index", step: "0.1" },
    { key: "twi", label: "Wetness index", unit: "index", step: "0.1" },
  ] },
  { title: "Water & climate", items: [
    { key: "ndwi", label: "NDWI", unit: "index", step: "0.01" },
    { key: "annual_rainfall_mm", label: "Annual rainfall", unit: "mm", step: "1" },
  ] },
  { title: "Soil & proximity", items: [
    { key: "clay_pct", label: "Clay", unit: "%", step: "0.1" },
    { key: "sand_pct", label: "Sand", unit: "%", step: "0.1" },
    { key: "silt_pct", label: "Silt", unit: "%", step: "0.1" },
    { key: "distance_to_road_m", label: "Distance to road", unit: "m", step: "1" },
    { key: "distance_to_river_m", label: "Distance to river", unit: "m", step: "1" },
    { key: "distance_to_fault_m", label: "Distance to fault", unit: "m", step: "1" },
  ] },
];

const primaryFields: { key: keyof EnvironmentalValues; label: string; unit: string; step: string }[] = [
  { key: "rainfall_24h_mm", label: "Rainfall · 24 hours", unit: "mm", step: "0.1" },
  { key: "rainfall_72h_mm", label: "Rainfall · 72 hours", unit: "mm", step: "0.1" },
  { key: "rainfall_7d_mm", label: "Rainfall · 7 days", unit: "mm", step: "0.1" },
  { key: "soil_moisture", label: "Soil moisture", unit: "fraction", step: "0.001" },
  { key: "slope_deg", label: "Slope", unit: "°", step: "0.1" },
  { key: "elevation_m", label: "Elevation", unit: "m", step: "1" },
  { key: "ndvi", label: "NDVI", unit: "index", step: "0.01" },
];

type Assessment = {
  riskScore: number;
  riskLevel: RiskLevel;
  factors: string[];
  locationName: string;
  state?: string;
  district?: string;
  coordinates?: [number, number];
  features: EnvironmentalValues;
  locationId?: string;
};

type Metrics = {
  roc_auc: number;
  pr_auc: number;
  precision: number;
  recall: number;
  f1: number;
  confusion_matrix: number[][];
};

const riskColors: Record<RiskLevel, string> = {
  LOW: "#63846a",
  MODERATE: "#bc9138",
  HIGH: "#d46a38",
  CRITICAL: "#bd4739",
};

function BrandMark() {
  return (
    <svg className="brand-mark" viewBox="0 0 34 34" fill="none" aria-hidden="true">
      <path d="M4 23.8 12.1 10l5.2 8.1 3.2-4.7L30 27H6.1A2.1 2.1 0 0 1 4 23.8Z" stroke="currentColor" strokeWidth="1.35" strokeLinejoin="round" />
      <path d="M10.2 23.5c3.5-2.3 7.7-2.3 12 0M12.6 27c3-1.3 5.9-1.3 8.9 0" stroke="currentColor" strokeWidth="1.15" strokeLinecap="round" />
      <circle cx="25.1" cy="8.2" r="1.55" fill="#d46a38" />
    </svg>
  );
}

function valueText(value: number, digits = 1) {
  return new Intl.NumberFormat("en-IN", { maximumFractionDigits: digits }).format(value);
}

function LocationAutocomplete({
  locations,
  label,
  value,
  onChange,
  onSelect,
}: {
  locations: RiskLocation[];
  label: string;
  value: string;
  onChange: (value: string) => void;
  onSelect: (location: RiskLocation) => void;
}) {
  const fieldRef = useRef<HTMLDivElement>(null);
  const inputId = useId();
  const listId = `location-options-${inputId.replaceAll(":", "")}`;
  const [open, setOpen] = useState(false);
  const [activeIndex, setActiveIndex] = useState(-1);
  const monitoredLocations = useMemo(() => {
    const unique = new Map<string, RiskLocation>();
    for (const location of locations) {
      const key = `${location.district.trim().toLocaleLowerCase()}|${location.state.trim().toLocaleLowerCase()}`;
      if (!unique.has(key)) unique.set(key, location);
    }
    return [...unique.values()];
  }, [locations]);
  const matches = useMemo(() => {
    const query = value.trim().toLocaleLowerCase();
    if (!query) return [];
    return monitoredLocations
      .filter((location) => location.district.toLocaleLowerCase().includes(query) || location.state.toLocaleLowerCase().includes(query))
      .sort((left, right) => {
        const rank = (location: RiskLocation) => {
          const district = location.district.toLocaleLowerCase();
          const state = location.state.toLocaleLowerCase();
          return district.startsWith(query) ? 0 : state.startsWith(query) ? 1 : district.includes(query) ? 2 : 3;
        };
        return rank(left) - rank(right);
      })
      .slice(0, 6);
  }, [monitoredLocations, value]);

  useEffect(() => {
    const closeOnOutsidePointer = (event: PointerEvent) => {
      if (!fieldRef.current?.contains(event.target as Node)) setOpen(false);
    };
    document.addEventListener("pointerdown", closeOnOutsidePointer);
    return () => document.removeEventListener("pointerdown", closeOnOutsidePointer);
  }, []);

  function choose(location: RiskLocation) {
    onChange(`${location.district}, ${location.state}`);
    onSelect(location);
    setActiveIndex(-1);
    setOpen(false);
  }

  function handleKeyDown(event: ReactKeyboardEvent<HTMLInputElement>) {
    if (event.key === "ArrowDown" && matches.length) {
      event.preventDefault();
      setOpen(true);
      setActiveIndex((current) => (current + 1) % matches.length);
    } else if (event.key === "ArrowUp" && matches.length) {
      event.preventDefault();
      setActiveIndex((current) => current <= 0 ? matches.length - 1 : current - 1);
    } else if (event.key === "Enter" && open && matches.length) {
      event.preventDefault();
      choose(matches[activeIndex >= 0 ? activeIndex : 0]);
    } else if (event.key === "Escape") {
      setOpen(false);
      setActiveIndex(-1);
    }
  }

  const showOptions = open && value.trim().length > 0;

  return (
    <div className="text-field location-field" ref={fieldRef}>
      <label className="field-label" htmlFor={inputId}>{label}</label>
      <div className="location-input-wrap">
        <MapPin size={16} />
        <input
          id={inputId}
          type="text"
          role="combobox"
          aria-autocomplete="list"
          aria-expanded={showOptions && matches.length > 0}
          aria-controls={listId}
          aria-activedescendant={showOptions && activeIndex >= 0 ? `${listId}-${activeIndex}` : undefined}
          autoComplete="off"
          value={value}
          onFocus={() => setOpen(true)}
          onChange={(event) => {
            const next = event.target.value;
            onChange(next);
            setActiveIndex(-1);
            setOpen(true);
          }}
          onKeyDown={handleKeyDown}
          placeholder="Search a monitored location"
          required
          maxLength={120}
        />
        {showOptions && <div className="location-suggestions" id={listId} role="listbox" aria-label="Monitored locations">
          {matches.length ? matches.map((location, index) => (
            <div
              className={`location-option ${index === activeIndex ? "is-active" : ""}`}
              id={`${listId}-${index}`}
              key={`${location.district}-${location.state}`}
              role="option"
              aria-selected={index === activeIndex}
              onMouseDown={(event) => event.preventDefault()}
              onMouseEnter={() => setActiveIndex(index)}
              onClick={() => choose(location)}
            >
              <span><strong>{location.district}</strong><small>{location.state}</small></span>
            </div>
          )) : <div className="location-suggestion-status" role="status">No monitored location found</div>}
        </div>}
      </div>
      <span className="location-helper">Search a monitored district or state</span>
    </div>
  );
}

function FieldInput({
  item,
  value,
  onChange,
}: {
  item: { key: keyof EnvironmentalValues; label: string; unit: string; step: string };
  value: string;
  onChange: (key: keyof EnvironmentalValues, value: string) => void;
}) {
  return (
    <label className="field-input">
      <span className="field-label">{item.label}</span>
      <span className="input-wrap">
        <input
          type="number"
          inputMode="decimal"
          step={item.step}
          value={value}
          aria-label={`${item.label}${item.unit ? `, ${item.unit}` : ""}`}
          onChange={(event) => onChange(item.key, event.target.value)}
        />
        {item.unit && <span className="input-unit">{item.unit}</span>}
      </span>
    </label>
  );
}

function RiskLegend() {
  const entries: RiskLevel[] = ["LOW", "MODERATE", "HIGH", "CRITICAL"];
  return (
    <div className="map-legend" aria-label="Map risk levels">
      {entries.map((level) => (
        <span className="legend-entry" key={level}>
          <i style={{ backgroundColor: riskColors[level] }} />{level.charAt(0) + level.slice(1).toLowerCase()}
        </span>
      ))}
    </div>
  );
}

function MethodologyDialog({ metrics, onClose }: { metrics: Metrics | null; onClose: () => void }) {
  useEffect(() => {
    const closeOnEscape = (event: KeyboardEvent) => { if (event.key === "Escape") onClose(); };
    window.addEventListener("keydown", closeOnEscape);
    return () => window.removeEventListener("keydown", closeOnEscape);
  }, [onClose]);

  const metricRows = [
    ["ROC-AUC", metrics?.roc_auc],
    ["PR-AUC", metrics?.pr_auc],
    ["Precision", metrics?.precision],
    ["Recall", metrics?.recall],
    ["F1", metrics?.f1],
  ] as const;

  return (
    <div className="dialog-backdrop" onMouseDown={(event) => { if (event.target === event.currentTarget) onClose(); }}>
      <section className="methodology-dialog" role="dialog" aria-modal="true" aria-labelledby="method-title">
        <button className="dialog-close" type="button" onClick={onClose} aria-label="Close methodology"><X size={19} /></button>
        <span className="method-kicker">MODEL PIPELINE</span>
        <h2 id="method-title">From environmental signals to risk score</h2>
        <p className="dialog-intro">Each assessment follows the same feature order and trained tree ensemble, so the same inputs produce the same score.</p>

        <ol className="method-flow" aria-label="Model pipeline">
          <li className="method-stage"><span>01 · INPUT</span><strong>Environmental features</strong><p>20 numeric variables, plus land cover and lithology.</p></li>
          <li className="method-stage"><span>02 · PREPARE</span><strong>Feature encoding</strong><p>Numeric values pass through; categories are one-hot encoded in saved model order.</p></li>
          <li className="method-stage"><span>03 · MODEL</span><strong>Selected classifier</strong><p>The selected model combines environmental features into a score.</p></li>
          <li className="method-stage"><span>04 · OUTPUT</span><strong>Score and level</strong><p>A sigmoid maps the margin to 0–1; fixed thresholds assign the risk band.</p></li>
        </ol>

        <section className="threshold-section" aria-labelledby="threshold-title">
          <div className="section-heading-line"><h3 id="threshold-title">Risk score bands</h3><span>DETERMINISTIC CUT-OFFS</span></div>
          <div className="method-thresholds">
            <div className="threshold-low"><span>Low</span><strong>&lt; 0.25</strong></div>
            <div className="threshold-moderate"><span>Moderate</span><strong>0.25–&lt; 0.50</strong></div>
            <div className="threshold-high"><span>High</span><strong>0.50–&lt; 0.85</strong></div>
            <div className="threshold-critical"><span>Critical</span><strong>≥ 0.85</strong></div>
          </div>
        </section>

        <div className="metrics-section">
          <div className="section-heading-line"><h3>Spatial holdout metrics</h3><span>80 / 20 GROUP SPLIT</span></div>
          <dl className="metric-list">
            {metricRows.map(([label, value]) => <div key={label}><dt>{label}</dt><dd>{value == null ? "—" : value.toFixed(3)}</dd></div>)}
          </dl>
          <div className="confusion-title"><span>Confusion matrix</span><span>Predicted</span></div>
          <table className="confusion-table">
            <thead><tr><th>Actual</th><th>No event</th><th>Event</th></tr></thead>
            <tbody>
              <tr><th>No event</th><td>{metrics?.confusion_matrix[0]?.[0]?.toLocaleString("en-IN") ?? "—"}</td><td>{metrics?.confusion_matrix[0]?.[1]?.toLocaleString("en-IN") ?? "—"}</td></tr>
              <tr><th>Event</th><td>{metrics?.confusion_matrix[1]?.[0]?.toLocaleString("en-IN") ?? "—"}</td><td>{metrics?.confusion_matrix[1]?.[1]?.toLocaleString("en-IN") ?? "—"}</td></tr>
            </tbody>
          </table>
        </div>

        <p className="method-explainer">Validation uses one 80/20 GroupShuffleSplit on <code>spatial_block_id</code>, keeping each spatial block entirely in either train or holdout. The reported metrics describe the held-out training set.</p>

        <div className="method-note">
          <h3>Data and interpretation</h3>
          <p>The model was trained on 40,000 generated India-wide examples built from common landslide-susceptibility variables. The map displays saved feature rows; live rainfall and satellite feeds are not connected.</p>
          <p>The risk score comes from the selected trained model. Factor text summarizes which configured environmental thresholds the input crosses.</p>
        </div>
      </section>
    </div>
  );
}

export default function Home() {
  const [locations, setLocations] = useState<RiskLocation[]>([]);
  const [form, setForm] = useState<Record<string, string>>({});
  const [assessment, setAssessment] = useState<Assessment | null>(null);
  const [selectedLocation, setSelectedLocation] = useState<RiskLocation | null>(null);
  const [mapFocus, setMapFocus] = useState<[number, number] | null>(null);
  const [metrics, setMetrics] = useState<Metrics | null>(null);
  const [methodOpen, setMethodOpen] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    Promise.all([
      fetch("/locations.json").then((response) => response.json()),
      fetch("/model-defaults.json").then((response) => response.json()),
      fetch("/holdout-metrics.json").then((response) => response.json()),
    ]).then(([locationRows, defaults, scorecard]) => {
      setLocations(locationRows);
      setMetrics(scorecard);
      const prepared: Record<string, string> = { location_name: "Mandi, Himachal Pradesh" };
      for (const [key, value] of Object.entries(defaults)) prepared[key] = String(value);
      setForm(prepared);
    }).catch(() => setError("Map data could not be loaded. Refresh this page to try again."));
  }, []);

  const fieldCountLabel = useMemo(() => `${locations.length} modelled locations · ${new Set(locations.map((point) => point.state)).size} states`, [locations]);

  function updateField(key: keyof EnvironmentalValues, value: string) {
    setForm((previous) => ({ ...previous, [key]: value }));
  }

  function selectLocation(location: RiskLocation) {
    setSelectedLocation(location);
    const name = `${location.district}, ${location.state}`;
    const nextForm: Record<string, string> = { location_name: name };
    for (const [key, value] of Object.entries(location.features)) nextForm[key] = String(value);
    setForm(nextForm);
    setAssessment({
      riskScore: location.riskScore,
      riskLevel: location.riskLevel,
      factors: location.factors,
      locationName: name,
      state: location.state,
      district: location.district,
      coordinates: [location.longitude, location.latitude],
      features: location.features,
      locationId: location.id,
    });
    setError("");
  }

  function prepareAssessmentLocation(location: RiskLocation) {
    setSelectedLocation(location);
    const name = `${location.district}, ${location.state}`;
    const nextForm: Record<string, string> = { location_name: name };
    for (const [key, value] of Object.entries(location.features)) nextForm[key] = String(value);
    setForm(nextForm);
    setAssessment(null);
    setMapFocus([location.longitude, location.latitude]);
    setError("");
  }

  async function assess(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setSubmitting(true);
    setError("");
    const payload: Record<string, string | number> = { location_name: form.location_name || "Selected location" };
    for (const key of Object.keys(form)) {
      if (key === "location_name") continue;
      const value = form[key];
      if (value !== undefined && value !== "") payload[key] = key === "lulc" || key === "lithology" ? value : Number(value);
    }
    try {
      const response = await fetch(`${API_BASE}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!response.ok) throw new Error(response.status === 404 ? "Prediction route not found." : "Prediction service returned an error.");
      const output = await response.json();
      const currentFeatures = {} as EnvironmentalValues;
      for (const [key, value] of Object.entries(form)) {
        if (key !== "location_name") (currentFeatures as unknown as Record<string, string | number>)[key] = key === "lulc" || key === "lithology" ? value : Number(value);
      }
      setAssessment({
        riskScore: output.riskScore,
        riskLevel: output.riskLevel,
        factors: output.factors,
        locationName: form.location_name || "Selected location",
        state: selectedLocation?.state,
        district: selectedLocation?.district,
        coordinates: selectedLocation ? [selectedLocation.longitude, selectedLocation.latitude] : undefined,
        features: currentFeatures,
        locationId: selectedLocation?.id,
      });
      setSelectedLocation(null);
    } catch (cause) {
      const reason = cause instanceof Error ? cause.message : "Unable to reach the prediction service.";
      setError(`${reason} Start the FastAPI service and try again.`);
    } finally {
      setSubmitting(false);
    }
  }

  function resetAssessment() {
    setAssessment(null);
    setSelectedLocation(null);
    setError("");
  }

  return (
    <main className="app-shell">
      <header className="topbar">
        <a href="#map" className="brand" aria-label="LandslideGuard risk map home">
          <BrandMark /><span>Landslide<span className="brand-light">Guard</span></span>
        </a>
        <div className="brand-tagline">Terrain risk, made legible.</div>
        <nav className="topnav" aria-label="Main navigation">
          <a className="nav-current" href="#map"><Radar size={15} />Risk map</a>
          <button type="button" onClick={() => setMethodOpen(true)}><CircleHelp size={15} />Methodology</button>
        </nav>
      </header>

      <section className="workspace" id="map">
        <section className="map-panel" aria-label="India risk map">
          <RiskMap locations={locations} focusCoordinates={mapFocus} onSelect={selectLocation} />
          <div className="map-heading">
            <h1>India risk map</h1>
            <span>{fieldCountLabel || "Loading map data"}</span>
          </div>
          <div className="map-coordinate-note"><span className="live-dot" />MODELLED RISK LOCATIONS</div>
          <RiskLegend />
          <div className="map-credit">OpenFreeMap · OpenStreetMap contributors</div>
        </section>

        <aside className={`assessment-panel ${assessment ? "has-result" : ""}`} aria-label="Location assessment">
          <div className="sheet-grip" aria-hidden="true"><span /></div>
          {!assessment ? (
            <div className="panel-content">
              <div className="panel-topline"><span>Location assessment</span></div>
              <h2>Assess location</h2>
              <p className="panel-intro">Enter current environmental conditions to estimate landslide susceptibility.</p>
              <form className="assessment-form" onSubmit={assess}>
                <LocationAutocomplete
                  locations={locations}
                  label="State / location name"
                  value={form.location_name ?? ""}
                  onChange={(value) => {
                    setForm((previous) => ({ ...previous, location_name: value }));
                    setSelectedLocation(null);
                  }}
                  onSelect={(location) => {
                    prepareAssessmentLocation(location);
                  }}
                />
                <div className="form-subhead"><span>Environmental conditions</span><span>Use observed values</span></div>
                <div className="primary-fields">
                  {primaryFields.map((item) => <FieldInput key={item.key} item={item} value={form[item.key] ?? ""} onChange={updateField} />)}
                </div>
                <details className="advanced-fields">
                  <summary>Advanced parameters <ChevronDown size={15} /></summary>
                  {fieldGroups.map((group) => <fieldset className="advanced-group" key={group.title}><legend>{group.title}</legend><div className="primary-fields">{group.items.map((item) => <FieldInput key={item.key} item={item} value={form[item.key] ?? ""} onChange={updateField} />)}</div></fieldset>)}
                  <div className="category-fields">
                    <label className="text-field"><span>Land cover</span><span className="select-wrap"><select value={form.lulc ?? ""} onChange={(event) => updateField("lulc", event.target.value)}>{["forest", "cropland", "grassland", "shrubland", "bare", "built_up", "water"].map((item) => <option key={item} value={item}>{item.replaceAll("_", " ")}</option>)}</select><ChevronDown size={16} /></span></label>
                    <label className="text-field"><span>Lithology</span><span className="select-wrap"><select value={form.lithology ?? ""} onChange={(event) => updateField("lithology", event.target.value)}>{["weathered_rock", "metamorphic", "sedimentary", "igneous", "alluvial", "mixed"].map((item) => <option key={item} value={item}>{item.replaceAll("_", " ")}</option>)}</select><ChevronDown size={16} /></span></label>
                  </div>
                </details>
                {error && <p className="form-error" role="alert">{error}</p>}
                <button className="button button-assess" type="submit" disabled={submitting || locations.length === 0}>
                  {submitting ? <><span className="button-spinner" />Estimating risk…</> : <>Assess risk <ArrowUpRight size={17} /></>}
                </button>
                <p className="form-footnote">Prefilled with India-wide medians. Replace with measured local values where available.</p>
              </form>
            </div>
          ) : (
            <div className="panel-content result-content" key={assessment.locationId ?? assessment.locationName}>
              <div className="panel-topline"><span>Location assessment</span><span className="result-state"><MapPin size={13} />{assessment.state ?? "MANUAL INPUT"}</span></div>
              <h2 className="result-location">{assessment.locationName}</h2>
              <div className={`risk-summary ${riskTone[assessment.riskLevel]}`}>
                <div className="risk-summary-top"><span className="risk-pill"><i />{assessment.riskLevel} RISK</span></div>
                <div className="risk-score-line"><strong>{assessment.riskScore.toFixed(2)}</strong><span>risk score</span></div>
                <div className="risk-scale" aria-label={`Risk score ${assessment.riskScore.toFixed(2)} out of 1`}><span style={{ transform: `scaleX(${Math.max(0.04, assessment.riskScore)})` }} /></div>
              </div>
              <div className="conditions-block">
                <div className="section-heading-line"><h3>Environmental conditions</h3><span>{assessment.locationId ? "MONITORED LOCATION" : "ASSESSED INPUT"}</span></div>
                <dl className="conditions-list">
                  <div><dt>Rainfall · 72 hours</dt><dd>{valueText(assessment.features.rainfall_72h_mm)} <span>mm</span></dd></div>
                  <div><dt>Soil moisture</dt><dd>{valueText(assessment.features.soil_moisture, 2)}</dd></div>
                  <div><dt>Slope</dt><dd>{valueText(assessment.features.slope_deg)}<span>°</span></dd></div>
                  <div><dt>Elevation</dt><dd>{valueText(assessment.features.elevation_m, 0)} <span>m</span></dd></div>
                  <div><dt>Rainfall · 24 hours</dt><dd>{valueText(assessment.features.rainfall_24h_mm)} <span>mm</span></dd></div>
                  <div><dt>Vegetation · NDVI</dt><dd>{valueText(assessment.features.ndvi, 2)}</dd></div>
                </dl>
              </div>
              <div className="factors-block">
                <div className="section-heading-line"><h3>Primary factors</h3><span>INPUT SIGNALS</span></div>
                <ul>{assessment.factors.map((factor, index) => <li key={factor}><span>{String(index + 1).padStart(2, "0")}</span>{factor}</li>)}</ul>
              </div>
              <p className="result-caveat">Model-derived estimate · Based on the displayed environmental inputs</p>
              <button className="button button-assess another-button" type="button" onClick={resetAssessment}>Assess another location <ArrowUpRight size={17} /></button>
            </div>
          )}
        </aside>
      </section>

      <footer className="bottomline">
        <span>LANDSLIDEGUARD <span className="bottom-dot">·</span> INDIA RISK MAP</span>
        <span>India-wide environmental model</span>
        <button type="button" onClick={() => setMethodOpen(true)}>Model &amp; data <ArrowUpRight size={13} /></button>
      </footer>

      {methodOpen && <MethodologyDialog metrics={metrics} onClose={() => setMethodOpen(false)} />}
    </main>
  );
}

