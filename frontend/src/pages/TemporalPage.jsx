import { useState } from "react";
import PageHeader from "../components/PageHeader";
import Filters from "../components/Filters";
import DataStatus from "../components/DataStatus";
import Panel from "../components/Panel";
import Segmented from "../components/Segmented";
import DataTable from "../components/DataTable";
import Callout from "../components/Callout";
import TrendChart, { TrendLegend } from "../charts/TrendChart";
import { HourChart, WeekdayChart } from "../charts/BarCharts";
import { anomalyColumns } from "../lib/columns";
import { useExplore } from "../hooks/useExplore";
import { useFilters } from "../hooks/useFilters";
import { fmtDate, fmtInt, fmtPct, fmtSigned } from "../lib/format";

const METRIC_LABELS = { records: "All incidents", violent: "Violent incidents", arrests: "Arrests", domestic: "Domestic-related" };

export default function TemporalPage() {
  const { colorFor } = useFilters();
  const [granularity, setGranularity] = useState("daily");
  const [mode, setMode] = useState("total");
  const [showBaseline, setShowBaseline] = useState(true);
  const explore = useExplore({ granularity });
  const e = explore.data;
  const empty = Boolean(e) && e.totals.records === 0;
  const rvp = e?.recent_vs_prior;

  const comparisonRows = rvp ? Object.entries(rvp.metrics).map(([key, m]) => ({ key, label: METRIC_LABELS[key], ...m })) : [];
  const comparisonColumns = [
    { key: "label", label: "Measure" },
    { key: "prior", label: "Prior 7 days", align: "right", render: (r) => fmtInt(r.prior) },
    { key: "recent", label: "Last 7 days", align: "right", render: (r) => fmtInt(r.recent) },
    { key: "change_pct", label: "Change", align: "right", render: (r) => fmtSigned(r.change_pct) },
  ];

  return (
    <>
      <PageHeader eyebrow="Time-based evidence" title="Temporal analysis" subtitle="How recorded incidents vary over time. Temporal consistency is one input to the consensus layer; it is not a standalone forecast." />
      <Filters />
      <DataStatus />

      <Panel
        title="Observed incident trend"
        subtitle="Historical reported incidents only — changes describe the selected records and are not a forecast"
        request={explore}
        empty={empty}
        actions={
          <>
            <Segmented label="Granularity" value={granularity} onChange={setGranularity} options={[{ value: "daily", label: "Daily" }, { value: "weekly", label: "Weekly" }, { value: "monthly", label: "Monthly" }]} />
            <Segmented label="Chart view" value={mode} onChange={setMode} options={[{ value: "total", label: "Total" }, { value: "category", label: "By category" }]} />
          </>
        }
        footer={e && (
          <div className="trend-foot">
            <TrendLegend mode={mode} categories={e.series_categories} colorFor={colorFor} showBaseline={showBaseline} granularity={granularity} hasAnomalies={e.anomalies.length > 0} />
            {mode === "total" && granularity === "daily" && <label className="toggle-inline"><input type="checkbox" checked={showBaseline} onChange={(ev) => setShowBaseline(ev.target.checked)} /> Show weekday baseline</label>}
          </div>
        )}
      >
        {e && <TrendChart series={e.series} daily={e.daily} anomalies={e.anomalies} granularity={granularity} mode={mode} categories={e.series_categories} colorFor={colorFor} showBaseline={showBaseline} height={340} />}
        {e?.dataset.last_day_partial && <p className="chart-note">The dataset ends at {fmtDate(e.dataset.end, true)}, so the final day is incomplete and drawn dashed.</p>}
      </Panel>

      <div className="grid grid-2">
        <Panel title="By hour of day" subtitle="Records with a known time" request={explore} empty={empty}>
          {e && (
            <>
              <HourChart data={e.by_hour} height={250} />
              {e.time_unknown.records > 0 && <p className="chart-note">{fmtInt(e.time_unknown.records)} records ({fmtPct(e.time_unknown.share)}) are stamped exactly 00:00:00 — the source often uses midnight when the time is unknown — and are excluded here.</p>}
            </>
          )}
        </Panel>
        <Panel title="By day of week" subtitle="All records in the selection" request={explore} empty={empty}>
          {e && <WeekdayChart data={e.by_weekday} height={250} />}
        </Panel>
      </div>

      <div className="grid grid-2">
        <Panel title="Last 7 complete days vs the 7 before" subtitle={rvp ? `${fmtDate(rvp.recent_start)} – ${fmtDate(rvp.recent_end)} compared with ${fmtDate(rvp.prior_start)} – ${fmtDate(rvp.prior_end)}` : "Period comparison"} request={explore} empty={empty}>
          {rvp ? <DataTable columns={comparisonColumns} rows={comparisonRows} rowKey={(r) => r.key} pageSize={6} dense /> : <p className="muted">The current selection has fewer than 14 complete days, so a 7-day comparison can’t be computed.</p>}
        </Panel>
        <Panel title="Unusual days" subtitle="Complete days far from the typical level for their weekday" request={explore} empty={empty}
          footer={e && <span className="foot-note">{e.anomaly_method.description}</span>}>
          {e && <DataTable columns={anomalyColumns} rows={e.anomalies} rowKey={(r) => r.date} pageSize={8} dense emptyText="No complete day exceeds the outlier threshold." />}
        </Panel>
      </div>

      <Callout tone="warn" title="How to read the temporal signal">
        <p>The investigation panel on the Hotspot Map shows the API’s experimental temporal-consistency signal. Interpret it alongside the ML, anomaly and spatial signals.</p>
        <p><strong>Model limitation:</strong> the input-based API temporal calculation has not yet been confirmed equivalent to the history-based feature used during training.</p>
      </Callout>
    </>
  );
}
