import { useSyncExternalStore } from "react";
import { useFilters } from "../hooks/useFilters";
import { fmtDate } from "../lib/format";
import { getLastSync, subscribeSync } from "../lib/syncStore";

// Compact panel: what time span the data covers, which days are complete, and when the API last answered.
export default function DataStatus() {
  const { options, optionsRequest } = useFilters();
  const lastSync = useSyncExternalStore(subscribeSync, getLastSync);
  const range = options?.date_range;

  return (
    <div className="data-status" aria-label="Data coverage and freshness">
      <div>
        <span>Data range</span>
        <strong>{range ? `${fmtDate(range.start)} – ${fmtDate(range.end)}` : optionsRequest.error ? "Unavailable" : "Loading…"}</strong>
      </div>
      <div>
        <span>Complete through</span>
        <strong>
          {range ? fmtDate(range.last_complete_day) : "—"}
          {range?.last_day_partial && <em className="tag tag-warn">last day partial</em>}
        </strong>
      </div>
      <div>
        <span>Snapshot</span>
        <strong>{options ? `${Number(options.records).toLocaleString()} records · historical, not live` : "—"}</strong>
      </div>
      <div>
        <span>Last successful API sync</span>
        <strong>{lastSync ? lastSync.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" }) : "—"}</strong>
      </div>
    </div>
  );
}
