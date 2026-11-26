"use client";

import { useEffect, useRef } from "react";
import * as maplibregl from "maplibre-gl";
import type { GeoJSONSource, Map as MapLibreMap } from "maplibre-gl";
import type { FeatureCollection } from "geojson";
import type { RiskLocation } from "@/lib/types";

type Props = {
  locations: RiskLocation[];
  focusCoordinates?: [number, number] | null;
  onSelect: (location: RiskLocation) => void;
};

const STYLE_URL = "https://tiles.openfreemap.org/styles/positron";

function locationGeoJSON(locations: RiskLocation[]): FeatureCollection {
  return {
    type: "FeatureCollection",
    features: locations.map((point) => ({
      type: "Feature",
      geometry: { type: "Point", coordinates: [point.longitude, point.latitude] },
      properties: { id: point.id, riskLevel: point.riskLevel, riskScore: point.riskScore },
    })),
  } as FeatureCollection;
}

export default function RiskMap({ locations, focusCoordinates, onSelect }: Props) {
  const containerRef = useRef<HTMLDivElement>(null);
  const mapRef = useRef<MapLibreMap | null>(null);
  const readyRef = useRef(false);
  const locationsRef = useRef(locations);
  const focusCoordinatesRef = useRef(focusCoordinates);
  const onSelectRef = useRef(onSelect);

  useEffect(() => { locationsRef.current = locations; }, [locations]);
  useEffect(() => {
    focusCoordinatesRef.current = focusCoordinates;
    if (!focusCoordinates || !readyRef.current) return;
    mapRef.current?.easeTo({ center: focusCoordinates, zoom: 8, duration: 650 });
  }, [focusCoordinates]);
  useEffect(() => { onSelectRef.current = onSelect; }, [onSelect]);

  useEffect(() => {
    if (!containerRef.current || mapRef.current) return;

    maplibregl.setWorkerUrl("/maplibre-gl-worker.mjs");
    const map = new maplibregl.Map({
      container: containerRef.current,
      style: STYLE_URL,
      center: [79.2, 23.2],
      zoom: 4.15,
      minZoom: 3.2,
      maxZoom: 12,
      cooperativeGestures: true,
    });
    mapRef.current = map;
    map.addControl(new maplibregl.NavigationControl({ showCompass: false }), "top-right");

    map.on("load", () => {
      map.addSource("risk-locations", {
        type: "geojson",
        data: locationGeoJSON(locationsRef.current),
        cluster: true,
        clusterRadius: 34,
        clusterMaxZoom: 7,
      });
      map.addLayer({
        id: "risk-clusters",
        type: "circle",
        source: "risk-locations",
        filter: ["has", "point_count"],
        paint: {
          "circle-color": "#343832",
          "circle-radius": ["step", ["get", "point_count"], 14, 15, 18, 60, 22],
          "circle-opacity": 0.9,
          "circle-stroke-color": "#f8f7f3",
          "circle-stroke-width": 1.5,
        },
      });
      map.addLayer({
        id: "risk-cluster-count",
        type: "symbol",
        source: "risk-locations",
        filter: ["has", "point_count"],
        layout: { "text-field": ["get", "point_count_abbreviated"], "text-size": 11, "text-font": ["Noto Sans Regular"] },
        paint: { "text-color": "#fffefa" },
      });
      map.addLayer({
        id: "risk-points",
        type: "circle",
        source: "risk-locations",
        filter: ["!", ["has", "point_count"]],
        paint: {
          "circle-color": ["match", ["get", "riskLevel"], "LOW", "#63846a", "MODERATE", "#bc9138", "HIGH", "#d46a38", "CRITICAL", "#bd4739", "#77786f"],
          "circle-radius": ["interpolate", ["linear"], ["zoom"], 3, 4.2, 8, 6.5],
          "circle-opacity": 0.9,
          "circle-stroke-color": "#fffefa",
          "circle-stroke-width": 1.25,
        },
      });
      readyRef.current = true;

      map.on("click", "risk-points", (event) => {
        const feature = event.features?.[0];
        const id = feature?.properties?.id;
        const selected = locationsRef.current.find((point) => point.id === id);
        if (selected) onSelectRef.current(selected);
      });
      map.on("click", "risk-clusters", (event) => {
        const feature = event.features?.[0];
        const clusterId = feature?.properties?.cluster_id;
        const source = map.getSource("risk-locations") as GeoJSONSource;
        if (clusterId === undefined || !feature || feature.geometry.type !== "Point") return;
        const center = feature.geometry.coordinates as [number, number];
        source.getClusterExpansionZoom(Number(clusterId)).then((zoom) => {
          map.easeTo({ center, zoom, duration: 420 });
        }).catch(() => undefined);
      });
      for (const layer of ["risk-points", "risk-clusters"]) {
        map.on("mouseenter", layer, () => { map.getCanvas().style.cursor = "pointer"; });
        map.on("mouseleave", layer, () => { map.getCanvas().style.cursor = ""; });
      }
      const compactMap = map.getCanvasContainer().clientWidth < 820;
      map.fitBounds([[68, 5.5], [98.5, 37.7]], {
        padding: compactMap ? { top: 9, right: 18, bottom: 16, left: 18 } : { top: 55, right: 48, bottom: 62, left: 48 },
        maxZoom: 4.7,
        duration: 0,
      });
      if (focusCoordinatesRef.current) {
        map.easeTo({ center: focusCoordinatesRef.current, zoom: 8, duration: 0 });
      }
    });

    return () => {
      readyRef.current = false;
      map.remove();
      mapRef.current = null;
    };
  }, []);

  useEffect(() => {
    if (!readyRef.current) return;
    (mapRef.current?.getSource("risk-locations") as GeoJSONSource | undefined)?.setData(locationGeoJSON(locations));
  }, [locations]);

  return <div className="map-canvas" ref={containerRef} aria-label="Interactive map of modelled landslide risk across India" />;
}

