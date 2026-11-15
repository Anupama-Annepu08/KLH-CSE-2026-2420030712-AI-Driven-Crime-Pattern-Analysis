import PageHeader from "../components/PageHeader";
import Panel from "../components/Panel";
import KpiCard from "../components/KpiCard";
import Callout from "../components/Callout";
import DataTable from "../components/DataTable";
import { useApi } from "../hooks/useApi";
import { fmtDate, fmtInt, fmtNum, fmtPct } from "../lib/format";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import ChartTooltip from "../charts/ChartTooltip";
import { COLORS } from "../lib/theme";

function Availability({ ok }) {
  return <span className={`tag ${ok ? "tag-ok" : "tag-warn"}`}>{ok ? "Detected" : "Not detected"}</span>;
}

function DatasetCard({ title, role, available, children, request }) {
  return (
    <Panel title={title} subtitle={role} request={request} actions={<Availability ok={available} />}>
      <dl className="stat-list">{children}</dl>
    </Panel>
  );
}

const row = (label, value) => (<div key={label}><dt>{label}</dt><dd>{value}</dd></div>);

export default function DatasetsPage() {
  const health = useApi("/health");
  const quality = useApi("/chicago/data-quality");
  const ncrb = useApi("/ncrb/summary");
  const ncrbTrend = useApi("/ncrb/trend", { category: "Total All India" });
  const uci = useApi("/uci/summary");
  const uciContext = useApi("/uci/context", { limit: 10 });

  const sources = health.data?.data_sources;
  const q = quality.data;

  const completenessColumns = [
    { key: "column", label: "Column", render: (r) => <code>{r.column}</code> },
    { key: "missing", label: "Missing", align: "right", render: (r) => fmtInt(r.missing) },
    { key: "missing_pct", label: "% missing", align: "right", render: (r) => (
      <span className="miss-cell"><span className="miss-track"><i style={{ width: `${Math.min(100, r.missing_pct)}%` }} /></span>{fmtNum(r.missing_pct, 2)}%</span>
    ) },
  ];
  const contextColumns = [
    { key: "feature_name_clean", label: "Community attribute" },
    { key: "category", label: "Category" },
    { key: "spearman_rho", label: "Spearman ρ", align: "right", render: (r) => fmtNum(r.spearman_rho, 3) },
    { key: "adjusted_p_value", label: "Adj. p", align: "right", render: (r) => (r.adjusted_p_value < 0.001 ? "<0.001" : fmtNum(r.adjusted_p_value, 3)) },
    { key: "fdr_significant", label: "FDR sig.", align: "center", render: (r) => (r.fdr_significant ? <span className="tag tag-ok">Yes</span> : <span className="muted">No</span>) },
  ];

  return (
    <>
      <PageHeader eyebrow="Data catalog" title="Datasets & data quality" subtitle="Sources the backend detected, plus quality checks computed on the Chicago incident snapshot." />

      <div className="grid grid-3">
        <DatasetCard title="Chicago incidents" role="Operational crime intelligence · incident level" available={Boolean(sources?.chicago_local_dataset)} request={quality}>
          {q && [
            row("File", q.dataset.file),
            row("Rows × columns", `${fmtInt(q.dataset.rows)} × ${q.dataset.columns}`),
            row("Date range", `${fmtDate(q.dates.start)} – ${fmtDate(q.dates.end)}`),
            row("Beats / districts", `${fmtInt(q.cardinality.beats)} / ${fmtInt(q.cardinality.districts)}`),
            row("File modified", q.dataset.modified_utc ? fmtDate(q.dataset.modified_utc) : "—"),
          ]}
        </DatasetCard>
        <DatasetCard title="NCRB Crime in India" role="Annual State/UT context" available={Boolean(sources?.ncrb_local_dataset)} request={ncrb}>
          {ncrb.data && [
            row("File", ncrb.data.dataset),
            row("Rows", fmtInt(ncrb.data.rows)),
            row("Granularity", `${ncrb.data.granularity} · ${ncrb.data.geographic_level}`),
            row("States / UTs", fmtInt(ncrb.data.states_or_ut_count)),
          ]}
        </DatasetCard>
        <DatasetCard title="UCI Communities & Crime" role="Historical community-level context" available={Boolean(sources?.uci_local_dataset)} request={uci}>
          {uci.data && [
            row("File", uci.data.dataset),
            row("Rows × columns", `${fmtInt(uci.data.rows)} × ${uci.data.columns}`),
            row("Missing values", fmtInt(uci.data.missing_values)),
            row("Context artifact", <Availability ok={Boolean(sources?.uci_context_artifact)} />),
          ]}
        </DatasetCard>
      </div>
      <p className="foot-note">“Detected” means the API found the file; it does not certify completeness, freshness, or suitability for every analysis. The three sources are kept separate and are not merged into one prediction dataset.</p>

      <h3 className="section-title">Chicago data quality</h3>
      {q && (
        <section className="kpi-grid" aria-label="Chicago data quality summary">
          <KpiCard label="Records" icon="database" tone="blue" value={fmtInt(q.dataset.rows)} sub={`${fmtInt(q.dates.valid_dated_records)} with a valid date`} />
          <KpiCard label="With coordinates" icon="map" tone="ok" value={fmtPct(1 - q.coordinates.missing_pct / 100)} sub={`${fmtInt(q.coordinates.missing_coordinates)} missing (${fmtNum(q.coordinates.missing_pct, 1)}%)`} />
          <KpiCard label="Days spanned" icon="clock" tone="blue" value={fmtInt(q.dates.days_spanned)} sub={q.dates.last_day_partial ? "final day incomplete" : "all days complete"} />
          <KpiCard label="Time unknown (00:00:00)" icon="alert" tone="warn" value={fmtPct(q.dates.midnight_stamped_share)} sub={`${fmtInt(q.dates.midnight_stamped_records)} records`} />
          <KpiCard label="Duplicate IDs" icon="shield" tone="ok" value={fmtInt(q.duplicates.duplicate_ids)} sub={`${fmtInt(q.duplicates.records_sharing_case_number)} share a case number`} />
        </section>
      )}
      {!q && <Panel request={quality} minHeight={120} />}

      {q && q.notes.length > 0 && (
        <Callout tone="info" title="What to keep in mind">
          <ul className="plain-list">{q.notes.map((n) => <li key={n}>{n}</li>)}</ul>
        </Callout>
      )}

      <div className="grid grid-2">
        {q && (
          <Panel title="Column completeness" subtitle="Missing values per column in the Chicago snapshot">
            <DataTable columns={completenessColumns} rows={q.completeness} rowKey={(r) => r.column} pageSize={14} dense defaultSort={{ key: "missing_pct", dir: "desc" }} />
          </Panel>
        )}
        <Panel title="NCRB annual totals" subtitle="“Total All India” row of Table 1C.1 (values as recorded in the file)" request={ncrbTrend} empty={ncrbTrend.data && !ncrbTrend.data.records?.length}>
          {ncrbTrend.data && (
            <div className="chart" style={{ height: 260 }}>
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={ncrbTrend.data.records} margin={{ top: 10, right: 10, left: 4, bottom: 0 }} barCategoryGap="30%">
                  <CartesianGrid stroke={COLORS.grid} vertical={false} />
                  <XAxis dataKey="year" tick={{ fill: COLORS.axis, fontSize: 11 }} tickLine={false} axisLine={{ stroke: COLORS.grid }} />
                  <YAxis tick={{ fill: COLORS.axis, fontSize: 11 }} tickLine={false} axisLine={false} tickFormatter={(v) => `${Math.round(v / 1000)}k`} width={44} domain={[0, "dataMax"]} />
                  <Tooltip cursor={{ fill: "rgba(255,255,255,0.04)" }} content={<ChartTooltip valueFormatter={(v) => fmtInt(v)} />} />
                  <Bar dataKey="value" name="Annual total" fill={COLORS.blue} radius={[4, 4, 0, 0]} isAnimationActive={false} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </Panel>
      </div>

      <Panel title="UCI community context" subtitle="Strongest associations with violent-crime rate (descriptive, not causal)" request={uciContext} empty={uciContext.data && !uciContext.data.records?.length}
        footer={uciContext.data && <span className="foot-note">{uciContext.data.interpretation}</span>}>
        <DataTable columns={contextColumns} rows={uciContext.data?.records || []} rowKey={(r) => r.feature_column} pageSize={10} dense />
      </Panel>
    </>
  );
}
