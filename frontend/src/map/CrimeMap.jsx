import { useEffect, useMemo } from "react";
import L from "leaflet";
import "leaflet.heat";
import { CircleMarker, MapContainer, TileLayer, Tooltip, useMap } from "react-leaflet";
import "leaflet/dist/leaflet.css";
import { HEAT_GRADIENT, RISK_COLORS } from "../lib/theme";
import { fmtInt, titleCase } from "../lib/format";

const TILE_URL = import.meta.env.VITE_MAP_TILE_URL || "https://tile.openstreetmap.org/{z}/{x}/{y}.png";
const ATTRIBUTION = '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors';

// Chicago city extent, used as the initial view.
const CENTER = [41.84, -87.68];

function percentile(values, p) {
  if (!values.length) return 1;
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * p))] || 1;
}

function HeatLayer({ points, visible }) {
  const map = useMap();
  // Normalise on the 97th percentile so a handful of very dense cells don't wash out the rest.
  const max = useMemo(() => Math.max(1, percentile(points.map((p) => p[2]), 0.97)), [points]);

  useEffect(() => {
    if (!visible || !points.length) return undefined;
    const layer = L.heatLayer(points, { radius: 12, blur: 16, maxZoom: 14, max, minOpacity: 0.3, gradient: HEAT_GRADIENT });
    layer.addTo(map);
    return () => { map.removeLayer(layer); };
  }, [map, points, visible, max]);

  return null;
}

function ResizeWatcher() {
  const map = useMap();
  useEffect(() => {
    const el = map.getContainer();
    const observer = new ResizeObserver(() => map.invalidateSize());
    observer.observe(el);
    return () => observer.disconnect();
  }, [map]);
  return null;
}

function FlyToSelected({ target }) {
  const map = useMap();
  const lat = target?.latitude;
  const lon = target?.longitude;
  useEffect(() => {
    if (lat === undefined || lat === null || lon === undefined || lon === null) return;
    map.flyTo([lat, lon], Math.max(map.getZoom(), 12), { duration: 1.1 });
  }, [lat, lon, map]);
  return null;
}

export default function CrimeMap({ heatPoints = [], beats = [], layers, selectedBeat, onSelectBeat, assessments = {}, compact = false, flyTarget }) {
  const maxBeat = useMemo(() => Math.max(1, ...beats.map((b) => b.count)), [beats]);

  return (
    <MapContainer center={CENTER} zoom={compact ? 10 : 10.5} zoomSnap={0.25} zoomControl scrollWheelZoom minZoom={9} className="crime-map" attributionControl>
      <TileLayer
  url={TILE_URL}
  attribution={ATTRIBUTION}
  maxZoom={19}
  maxNativeZoom={19}
  updateWhenIdle
  keepBuffer={3}
/>
      <ResizeWatcher />
      <HeatLayer points={heatPoints} visible={layers.heat} />
      {flyTarget && <FlyToSelected target={flyTarget} />}

      {layers.beats &&
        beats
          .filter((b) => b.latitude !== null && b.longitude !== null)
          .map((b) => {
            const selected = selectedBeat === b.beat;
            return (
              <CircleMarker
                key={b.beat}
                center={[b.latitude, b.longitude]}
                radius={selected ? 11 : 4 + Math.sqrt(b.count / maxBeat) * 9}
                pathOptions={{
                  color: selected ? "#ffffff" : "#f39a63",
                  weight: selected ? 2.5 : 1,
                  fillColor: "#e8743b",
                  fillOpacity: selected ? 0.95 : 0.5,
                }}
                eventHandlers={{ click: () => onSelectBeat && onSelectBeat(b) }}
              >
                <Tooltip direction="top" offset={[0, -6]} className="map-tooltip">
                  <strong>Beat {b.beat}</strong>
                  <br />
                  {fmtInt(b.count)} observed incidents
                  {b.top_category && <><br />Most common: {titleCase(b.top_category)}</>}
                  <br />
                  <em>Click for details</em>
                </Tooltip>
              </CircleMarker>
            );
          })}

      {layers.assessed &&
        Object.values(assessments).map((a) => {
          const beat = beats.find((b) => b.beat === a.beat);
          const lat = beat?.latitude ?? a.latitude;
          const lon = beat?.longitude ?? a.longitude;
          if (lat === null || lat === undefined || lon === null || lon === undefined) return null;
          const color = RISK_COLORS[a.level] || "#a7b1c6";
          return (
            <CircleMarker key={`risk-${a.beat}`} center={[lat, lon]} radius={20} pathOptions={{ color, weight: 2.5, dashArray: "5 5", fillOpacity: 0 }}>
              <Tooltip direction="bottom" offset={[0, 14]} className="map-tooltip">
                <strong>Model estimate · Beat {a.beat}</strong>
                <br />
                {a.level} (consensus {Math.round(a.score * 100)}%)
                <br />
                <em>Not an observed incident count</em>
              </Tooltip>
            </CircleMarker>
          );
        })}
    </MapContainer>
  );
}
