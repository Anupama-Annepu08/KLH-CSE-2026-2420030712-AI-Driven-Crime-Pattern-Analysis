import { useMemo, useState } from "react";
import PageHeader from "../components/PageHeader";
import Filters from "../components/Filters";
import DataStatus from "../components/DataStatus";
import Panel from "../components/Panel";
import BeatAssessment from "../components/BeatAssessment";
import RankBars from "../charts/RankBars";
import MapPanel from "../map/MapPanel";
import { useApi } from "../hooks/useApi";
import { useExplore } from "../hooks/useExplore";
import { useFilters } from "../hooks/useFilters";
import { assessBeat } from "../lib/risk";
import { fmtInt, normalizeBeat, titleCase } from "../lib/format";

export default function HotspotMapPage({ selectedBeat, onSelectBeat, assessments, onAssessed }) {
  const { params, colorFor, filters, toggleCategory } = useFilters();
  const [assessState, setAssessState] = useState({ loading: false, error: "", byBeat: {} });

  const explore = useExplore({ topN: 6 });
  const beats = useApi("/chicago/beats", { ...params, limit: 80 });
  const allBeats = useApi("/chicago/beats", { limit: 500 });
  const evaluation = useApi("/model/evaluation");
  const beatStats = useExplore({ extra: { beat: selectedBeat }, topN: 3, enabled: Boolean(selectedBeat) });

  const e = explore.data;
  const beatList = useMemo(() => beats.data?.beats || [], [beats.data]);
  const info = useMemo(() => (selectedBeat ? (allBeats.data?.beats || []).find((b) => b.beat === selectedBeat) || null : null), [allBeats.data, selectedBeat]);
  const flyTarget = info ? { latitude: info.latitude, longitude: info.longitude } : null;
  const assessment = selectedBeat ? assessState.byBeat[selectedBeat] : null;

  const runAssessment = async () => {
    if (!info) return;
    setAssessState((s) => ({ ...s, loading: true, error: "" }));
    try {
      const result = await assessBeat({ beat: info.beat, latitude: info.latitude, longitude: info.longitude });
      setAssessState((s) => ({ loading: false, error: "", byBeat: { ...s.byBeat, [result.beat]: result } }));
      onAssessed({
        beat: result.beat,
        level: result.result.consensus.risk_level,
        score: result.result.consensus.consensus_score,
        latitude: info.latitude,
        longitude: info.longitude,
      });
    } catch (error) {
      setAssessState((s) => ({ ...s, loading: false, error: error.message || "Unable to retrieve the GARUDA assessment." }));
    }
  };

  const categoryItems = (e?.categories || []).slice(0, 6).map((c) => ({ key: c.category, label: titleCase(c.category), value: c.count, color: colorFor(c.category) }));
  const select = (b) => onSelectBeat(normalizeBeat(typeof b === "string" ? b : b.beat));

  return (
    <>
      <PageHeader eyebrow="Spatial intelligence" title="Hotspot map" subtitle="Observed incident density and beat-level counts. Model risk estimates are shown separately and only for beats you assess." />
      <DataStatus />

      <div className="map-page">
        <aside className="map-left">
          <Panel title="Filters" className="panel-tight"><Filters layout="stack" /></Panel>
          <Panel title="Selection" className="panel-tight" request={explore} empty={e && e.totals.records === 0} emptyMessage="No incidents match these filters.">
            {e && (
              <dl className="stat-list">
                <div><dt>Incidents</dt><dd>{fmtInt(e.totals.records)}</dd></div>
                <div><dt>With coordinates</dt><dd>{fmtInt(e.totals.with_coordinates)}</dd></div>
                <div><dt>Beats involved</dt><dd>{fmtInt(e.totals.beats)}</dd></div>
                <div><dt>Districts</dt><dd>{fmtInt(e.totals.districts)}</dd></div>
              </dl>
            )}
          </Panel>
        </aside>

        <div className="map-center">
          <MapPanel height={640} beats={beatList} selectedBeat={selectedBeat} onSelectBeat={select} assessments={assessments} flyTarget={flyTarget} />
        </div>

        <aside className="map-right">
          {selectedBeat ? (
            <BeatAssessment
              beat={selectedBeat}
              info={info}
              stats={beatStats.data}
              statsLoading={beatStats.loading}
              assessment={assessment}
              loading={assessState.loading}
              error={assessState.error}
              onRun={runAssessment}
              onClose={() => onSelectBeat(null)}
              evaluation={evaluation.data}
            />
          ) : (
            <Panel title="Beat details" className="panel-tight">
              <p className="muted small">Select a beat marker on the map or a beat from the list to see its observed counts and optionally run the model assessment.</p>
            </Panel>
          )}
          <Panel title="Incident frequency" subtitle="Top categories · click to filter" className="panel-tight" request={explore} empty={e && e.totals.records === 0}>
            <RankBars items={categoryItems} total={e?.totals.records} onToggle={toggleCategory} activeKeys={filters.categories} />
          </Panel>
          <Panel title="Highest observed counts" subtitle="Beats ranked by recorded incidents" className="panel-tight" request={beats} empty={beats.data && beatList.length === 0}>
            <RankBars items={beatList.slice(0, 8).map((b) => ({ key: b.beat, label: `Beat ${b.beat}`, value: b.count, sub: b.top_category ? titleCase(b.top_category) : "" }))} onToggle={select} activeKeys={selectedBeat ? [selectedBeat] : []} showShare={false} />
            <p className="chart-note">Historical counts only — not a confirmed future hotspot.</p>
          </Panel>
        </aside>
      </div>
    </>
  );
}
