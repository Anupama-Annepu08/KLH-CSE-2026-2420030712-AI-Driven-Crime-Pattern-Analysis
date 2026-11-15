import { useMemo, useState } from "react";
import CrimeMap from "./CrimeMap";
import { HEAT_GRADIENT } from "../lib/theme";
import Icon from "../components/Icon";
import { ErrorState, LoadingBlock } from "../components/States";
import { useApi } from "../hooks/useApi";
import { useFilters } from "../hooks/useFilters";
import { fmtInt } from "../lib/format";

function Legend({ maxCount, layers, hasAssessments }) {
  const stops = Object.entries(HEAT_GRADIENT).map(([at, color]) => `${color} ${Number(at) * 100}%`).join(", ");
  return (
    <div className="map-legend" aria-label="Map legend">
      {layers.heat && (
        <div>
          <strong>Observed incident density</strong>
          <div className="legend-ramp" style={{ background: `linear-gradient(90deg, ${stops})` }} />
          <div className="legend-ramp-labels"><span>Low</span><span>High{maxCount ? ` (up to ${fmtInt(maxCount)} per cell)` : ""}</span></div>
        </div>
      )}
      <ul>
        {layers.beats && <li><i className="legend-dot" />Beat marker (size = observed incidents)</li>}
        {layers.assessed && <li><i className="legend-ring" />Model risk estimate (assessed beats only){hasAssessments ? "" : " — none yet"}</li>}
      </ul>
    </div>
  );
}

// Shared map card: fetches the real heat grid for the current global filters and
// keeps observed incident layers visually separate from model estimates.
export default function MapPanel({ beats = [], selectedBeat, onSelectBeat, assessments = {}, compact = false, height = 520, flyTarget }) {
  const { params } = useFilters();
  const [layers, setLayers] = useState({ heat: true, beats: true, assessed: true });
  const heatmap = useApi("/chicago/heatmap", params);
  const data = heatmap.data;
  const points = useMemo(() => data?.points || [], [data]);
  const toggle = (key) => setLayers((l) => ({ ...l, [key]: !l[key] }));
  const hasAssessments = Object.keys(assessments).length > 0;

  return (
    <div className={`map-shell ${compact ? "compact" : ""}`} style={{ height }}>
      <CrimeMap heatPoints={points} beats={beats} layers={layers} selectedBeat={selectedBeat} onSelectBeat={onSelectBeat} assessments={assessments} compact={compact} flyTarget={flyTarget} />

      <div className="map-toggles" role="group" aria-label="Map layers">
        <span><Icon name="layers" size={14} /> Layers</span>
        <button type="button" className={layers.heat ? "on" : ""} aria-pressed={layers.heat} onClick={() => toggle("heat")}>Density heatmap</button>
        <button type="button" className={layers.beats ? "on" : ""} aria-pressed={layers.beats} onClick={() => toggle("beats")}>Beat markers</button>
        <button type="button" className={layers.assessed ? "on" : ""} aria-pressed={layers.assessed} onClick={() => toggle("assessed")}>Model estimates</button>
      </div>

      <div className="map-status">
        {data ? (
          <>
            <strong>{fmtInt(data.records_plotted)}</strong> incidents plotted
            {data.records_missing_coordinates > 0 && <span> · {fmtInt(data.records_missing_coordinates)} without coordinates</span>}
          </>
        ) : heatmap.error ? "Map data unavailable" : "Loading map data…"}
        <span className="map-status-note">Historical observed records</span>
      </div>

      {!compact && <Legend maxCount={data?.max_count} layers={layers} hasAssessments={hasAssessments} />}

      {heatmap.loading && !data && <div className="map-overlay-state"><LoadingBlock label="Loading incident coordinates…" height={80} /></div>}
      {heatmap.error && !data && <div className="map-overlay-state"><ErrorState error={heatmap.error} onRetry={heatmap.reload} height={80} /></div>}
      {data && data.records_plotted === 0 && !heatmap.loading && (
        <div className="map-overlay-state"><div className="state state-empty"><strong>No incidents with coordinates match these filters.</strong></div></div>
      )}
    </div>
  );
}
