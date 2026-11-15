import { useMemo, useState } from "react";
import PageHeader from "../components/PageHeader";
import Filters from "../components/Filters";
import DataStatus from "../components/DataStatus";
import Panel from "../components/Panel";
import Segmented from "../components/Segmented";
import DataTable from "../components/DataTable";
import TrendChart, { TrendLegend } from "../charts/TrendChart";
import CategoryDonut from "../charts/CategoryDonut";
import RankBars from "../charts/RankBars";
import { incidentColumns } from "../lib/columns";
import { useApi } from "../hooks/useApi";
import { useExplore } from "../hooks/useExplore";
import { useFilters } from "../hooks/useFilters";
import { COLORS } from "../lib/theme";
import { fmtInt, titleCase } from "../lib/format";

export default function CrimeAnalysisPage({ onOpenBeat }) {
  const { params, colorFor, filters, toggleCategory, patch } = useFilters();
  const [granularity, setGranularity] = useState("weekly");
  const explore = useExplore({ granularity, topN: 5 });
  const incidents = useApi("/chicago/incidents", { ...params, limit: 200 });
  const e = explore.data;
  const empty = Boolean(e) && e.totals.records === 0;

  const categoryItems = useMemo(
    () => (e?.categories || []).map((c) => ({ key: c.category, label: titleCase(c.category), value: c.count, color: colorFor(c.category) })),
    [e, colorFor]
  );
  const hasPartial = Boolean(e?.series?.some((r) => r.partial));

  return (
    <>
      <PageHeader eyebrow="Observed data" title="Crime analysis" subtitle="What was recorded and where. These summaries describe observed records, not future crime." />
      <Filters />
      <DataStatus />

      <div className="grid grid-2">
        <Panel title="Incidents by category" subtitle="All categories in the selection · click a bar to filter" request={explore} empty={empty}>
          <RankBars items={categoryItems} total={e?.totals.records} onToggle={toggleCategory} activeKeys={filters.categories} maxHeight={430} />
        </Panel>
        <Panel title="Category proportions" subtitle="Top 6 categories plus the remainder" request={explore} empty={empty}>
          {e && <CategoryDonut categories={e.categories} colorFor={colorFor} onToggle={toggleCategory} activeKeys={filters.categories} height={260} />}
        </Panel>
      </div>

      <Panel
        title="Top categories over time"
        subtitle="Comparison of the five largest categories in the selection"
        request={explore}
        empty={empty}
        actions={<Segmented label="Granularity" value={granularity} onChange={setGranularity} options={[{ value: "daily", label: "Daily" }, { value: "weekly", label: "Weekly" }, { value: "monthly", label: "Monthly" }]} />}
        footer={e && (
          <div className="trend-foot">
            <TrendLegend mode="category" categories={e.series_categories} colorFor={colorFor} />
            {hasPartial && <span className="foot-note">Partial periods at the edges of the data are not drawn.</span>}
          </div>
        )}
      >
        {e && <TrendChart series={e.series} daily={[]} anomalies={[]} granularity={granularity} mode="category" categories={e.series_categories} colorFor={colorFor} height={290} />}
      </Panel>

      <div className="grid grid-3">
        <Panel title="Districts" subtitle="Top 10 by incidents · click to filter" request={explore} empty={empty}>
          <RankBars
            items={(e?.top_districts || []).map((d) => ({ key: String(d.district), label: `District ${d.district}`, value: d.count, color: COLORS.blue }))}
            total={e?.totals.records}
            onToggle={(key) => patch({ district: filters.district === Number(key) ? "" : Number(key) })}
            activeKeys={filters.district === "" ? [] : [String(filters.district)]}
          />
        </Panel>
        <Panel title="Location types" subtitle="Where incidents were recorded" request={explore} empty={empty}>
          <RankBars items={(e?.top_locations || []).map((l) => ({ key: l.location, label: titleCase(l.location), value: l.count, color: COLORS.teal }))} total={e?.totals.records} />
        </Panel>
        <Panel title="Beats with the most records" subtitle="Click to open on the map" request={explore} empty={empty}>
          <RankBars items={(e?.top_beats || []).slice(0, 10).map((b) => ({ key: b.beat, label: `Beat ${b.beat}`, value: b.count, color: COLORS.accent, sub: b.top_category ? titleCase(b.top_category) : "" }))} onToggle={onOpenBeat} showShare={false} />
        </Panel>
      </div>

      <Panel title="Incident records" subtitle="Search and sort the records behind these charts" request={incidents} empty={incidents.data && incidents.data.records.length === 0}
        footer={incidents.data && <span className="foot-note">Latest {fmtInt(incidents.data.returned_records)} of {fmtInt(incidents.data.total_matching_records)} matching records.</span>}>
        <DataTable columns={incidentColumns} rows={incidents.data?.records || []} rowKey={(r) => r.id} searchable searchPlaceholder="Search description, location, case…" pageSize={15} defaultSort={{ key: "date", dir: "desc" }} caption="Incident records" />
      </Panel>
    </>
  );
}
