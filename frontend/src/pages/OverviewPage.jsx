import { useMemo, useState } from "react";
import PageHeader from "../components/PageHeader";
import Filters from "../components/Filters";
import DataStatus from "../components/DataStatus";
import KpiCard from "../components/KpiCard";
import Panel from "../components/Panel";
import Segmented from "../components/Segmented";
import DataTable from "../components/DataTable";
import Icon from "../components/Icon";
import TrendChart, { TrendLegend } from "../charts/TrendChart";
import CategoryDonut from "../charts/CategoryDonut";
import RankBars from "../charts/RankBars";
import { HourChart } from "../charts/BarCharts";
import MapPanel from "../map/MapPanel";
import { useApi } from "../hooks/useApi";
import { useExplore } from "../hooks/useExplore";
import { useFilters } from "../hooks/useFilters";
import { buildInsights, deployedModelRow } from "../lib/insights";
import { anomalyColumns, incidentColumns } from "../lib/columns";
import { fmtInt, fmtNum, fmtPct, titleCase } from "../lib/format";

export default function OverviewPage({ onOpenBeat, onNavigate, assessments }) {
  const { params, colorFor, filters, toggleCategory } = useFilters();
  const [granularity, setGranularity] = useState("daily");
  const [mode, setMode] = useState("total");
  const [showBaseline, setShowBaseline] = useState(true);

  const explore = useExplore({ granularity });
  const beats = useApi("/chicago/beats", { ...params, limit: 60 });
  const incidents = useApi("/chicago/incidents", { ...params, limit: 100 });
  const evaluation = useApi("/model/evaluation");

  const e = explore.data;
  const t = e?.totals;
  const rvp = e?.recent_vs_prior?.metrics;
  const spark = (key) => (e?.daily || []).filter((d) => !d.partial).slice(-30).map((d) => d[key]);
  const e4 = deployedModelRow(evaluation.data);
  const insights = useMemo(() => buildInsights(e), [e]);
  const beatList = beats.data?.beats || [];
  const empty = Boolean(e) && t.records === 0;

  return (
    <>
      <PageHeader eyebrow="Executive overview" title="GARUDA crime intelligence" subtitle="Observed Chicago incident records, spatial density and model evaluation — every figure is computed from the project data." />
      <Filters />
      <DataStatus />

      <section className="kpi-grid" aria-label="Key figures">
        <KpiCard label="Incidents in selection" icon="analysis" value={fmtInt(t?.records)} loading={!e} sub={e ? `of ${fmtInt(e.dataset.total_records)} in the dataset` : ""} delta={rvp?.records?.change_pct} deltaLabel="vs prior 7 days" spark={spark("count")} />
        <KpiCard label="Violent incidents" icon="alert" tone="warn" value={fmtInt(t?.violent)} loading={!e} sub={t ? `${fmtPct(t.violent_share)} of selection` : ""} delta={rvp?.violent?.change_pct} deltaLabel="vs prior 7 days" spark={spark("violent")} />
        <KpiCard label="Arrests recorded" icon="shield" tone="ok" value={fmtInt(t?.arrests)} loading={!e} sub={t ? `arrest rate ${fmtPct(t.arrest_rate)}` : ""} delta={rvp?.arrests?.change_pct} deltaLabel="vs prior 7 days" spark={spark("arrests")} neutralDelta />
        <KpiCard label="Domestic-related" icon="users" tone="blue" value={fmtInt(t?.domestic)} loading={!e} sub={t ? `${fmtPct(t.domestic_rate)} of selection` : ""} delta={rvp?.domestic?.change_pct} deltaLabel="vs prior 7 days" spark={spark("domestic")} neutralDelta />
        <KpiCard label="Model ROC-AUC (hold-out)" icon="model" tone="warn" caution value={e4 ? fmtNum(e4["ROC-AUC Mean"], 3) : evaluation.error ? "n/a" : "…"} sub={e4 ? `±${fmtNum(e4["ROC-AUC Std"], 3)} over ${e4.Seed_Count} seeds · 0.50 = chance` : "from results/strict_v1"} />
      </section>

      <div className="grid grid-trend">
        <Panel
          title="Incidents over time"
          subtitle={granularity === "daily" ? "Daily observed incidents against the typical level for each weekday" : `${titleCase(granularity)} observed incidents`}
          request={explore}
          empty={empty}
          actions={
            <>
              <Segmented label="Granularity" value={granularity} onChange={setGranularity} options={[{ value: "daily", label: "Daily" }, { value: "weekly", label: "Weekly" }, { value: "monthly", label: "Monthly" }]} />
              <Segmented label="Chart view" value={mode} onChange={setMode} options={[{ value: "total", label: "Total" }, { value: "category", label: "By category" }]} />
            </>
          }
          footer={
            e && (
              <div className="trend-foot">
                <TrendLegend mode={mode} categories={e.series_categories} colorFor={colorFor} showBaseline={showBaseline} granularity={granularity} hasAnomalies={e.anomalies.length > 0} />
                {mode === "total" && granularity === "daily" && (
                  <label className="toggle-inline"><input type="checkbox" checked={showBaseline} onChange={(ev) => setShowBaseline(ev.target.checked)} /> Show weekday baseline</label>
                )}
              </div>
            )
          }
        >
          {e && <TrendChart series={e.series} daily={e.daily} anomalies={e.anomalies} granularity={granularity} mode={mode} categories={e.series_categories} colorFor={colorFor} showBaseline={showBaseline} height={310} />}
        </Panel>

        <Panel title="Analytical summary" subtitle="Computed from the current selection · descriptive, not a forecast" request={explore} empty={empty}>
          <ul className="insight-list">
            {insights.map((i) => (
              <li key={i.text}><span className="insight-icon"><Icon name={i.icon} size={15} /></span><span>{i.text}</span></li>
            ))}
          </ul>
        </Panel>
      </div>

      <div className="grid grid-3">
        <Panel title="Incident mix by category" subtitle="Click a slice to filter the whole dashboard" request={explore} empty={empty}>
          {e && <CategoryDonut categories={e.categories} colorFor={colorFor} onToggle={toggleCategory} activeKeys={filters.categories} />}
        </Panel>
        <Panel title="Time of day" subtitle="Incidents by hour (records with a known time)" request={explore} empty={empty}>
          {e && (
            <>
              <HourChart data={e.by_hour} height={230} />
              {e.time_unknown.records > 0 && <p className="chart-note">{fmtInt(e.time_unknown.records)} records ({fmtPct(e.time_unknown.share)}) are stamped 00:00:00 and left out.</p>}
            </>
          )}
        </Panel>
        <Panel title="Unusual days" subtitle="Complete days far from the typical weekday level" request={explore} empty={empty}
          footer={e && <span className="foot-note">Statistical outlier test (|z| ≥ {e.anomaly_method.z_threshold}); not the Isolation Forest model.</span>}>
          {e && <DataTable columns={anomalyColumns} rows={e.anomalies} rowKey={(r) => r.date} pageSize={6} dense emptyText="No complete day exceeds the outlier threshold." />}
        </Panel>
      </div>

      <div className="grid grid-map">
        <Panel title="Hotspot map" subtitle="Observed incident density for the current filters" className="panel-flush"
          actions={<button type="button" className="btn btn-ghost" onClick={() => onNavigate("map")}>Open full map <Icon name="up" size={14} /></button>}>
          <MapPanel compact height={440} beats={beatList} onSelectBeat={(b) => onOpenBeat(b.beat)} assessments={assessments} />
        </Panel>
        <Panel title="Highest observed counts" subtitle="Beats ranked by recorded incidents · click to open on the map" request={beats} empty={beats.data && beatList.length === 0}>
          <RankBars items={beatList.slice(0, 8).map((b) => ({ key: b.beat, label: `Beat ${b.beat}`, value: b.count, sub: b.top_category ? titleCase(b.top_category) : "" }))} onToggle={onOpenBeat} showShare={false} />
          <p className="chart-note">Historical counts only — a high count is not a confirmed future hotspot.</p>
        </Panel>
      </div>

      <Panel title="Recent incidents" subtitle="Most recent records matching the filters" request={incidents} empty={incidents.data && incidents.data.records.length === 0}
        footer={incidents.data && <span className="foot-note">Showing the latest {fmtInt(incidents.data.returned_records)} of {fmtInt(incidents.data.total_matching_records)} matching records.</span>}>
        <DataTable columns={incidentColumns} rows={incidents.data?.records || []} rowKey={(r) => r.id} searchable searchPlaceholder="Search description, location, case…" pageSize={10} defaultSort={{ key: "date", dir: "desc" }} caption="Recent incidents" />
      </Panel>
    </>
  );
}
