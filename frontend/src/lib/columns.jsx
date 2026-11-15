import { fmtDate, fmtInt, fmtSigned, shortDate, titleCase } from "./format";

export const anomalyColumns = [
  { key: "date", label: "Date", render: (r) => `${r.weekday}, ${shortDate(r.date)}`, sortValue: (r) => r.date },
  { key: "count", label: "Incidents", align: "right", render: (r) => fmtInt(r.count) },
  { key: "expected", label: "Typical", align: "right", render: (r) => fmtInt(r.expected) },
  { key: "deviation_pct", label: "Deviation", align: "right", render: (r) => <span className={r.direction === "above" ? "text-accent" : "text-ok"}>{fmtSigned(r.deviation_pct, 0)}</span> },
];

export const incidentColumns = [
  { key: "date", label: "When", render: (r) => (<>{fmtDate(r.date, !r.time_unknown)}{r.time_unknown && <em className="tag">time n/a</em>}</>), sortValue: (r) => r.date, searchValue: (r) => r.date },
  { key: "primary_type", label: "Category", render: (r) => titleCase(r.primary_type) },
  { key: "description", label: "Description", render: (r) => <span className="cell-clip" title={r.description}>{titleCase(r.description)}</span> },
  { key: "location_description", label: "Location", render: (r) => <span className="cell-clip" title={r.location_description}>{titleCase(r.location_description)}</span> },
  { key: "beat", label: "Beat" },
  { key: "arrest", label: "Arrest", render: (r) => (r.arrest ? <span className="tag tag-ok">Yes</span> : <span className="muted">No</span>), sortValue: (r) => (r.arrest ? 1 : 0) },
];
