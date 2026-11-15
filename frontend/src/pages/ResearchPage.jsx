import PageHeader from "../components/PageHeader";
import Panel from "../components/Panel";
import Callout from "../components/Callout";
import DataTable from "../components/DataTable";
import { useApi } from "../hooks/useApi";
import { deployedModelRow } from "../lib/insights";
import { useFilters } from "../hooks/useFilters";
import { fmtDate, fmtInt, fmtNum } from "../lib/format";

const PIPELINE = [
  { title: "Data", text: "Chicago incident records (plus NCRB and UCI context kept separate)" },
  { title: "Features", text: "Daily, 7-day and 30-day counts, violent counts, temporal consistency" },
  { title: "Four signals", text: "XGBoost classifier · temporal consistency · Isolation Forest anomaly · DBSCAN spatial check" },
  { title: "Consensus", text: "Weighted score → LOW / MEDIUM / HIGH model risk" },
];

export default function ResearchPage() {
  const health = useApi("/health");
  const evaluation = useApi("/model/evaluation");
  const h = health.data;
  const w = evaluation.data?.protocol?.weights;
  const e4 = deployedModelRow(evaluation.data);
  const { options } = useFilters();
  const snapshot = options ? `${fmtInt(options.records)} records from ${fmtDate(options.date_range.start)} to ${fmtDate(options.date_range.end)}` : "a local set of records";

  const signalRows = [
    { signal: "ML probability", method: h?.model || "XGBoost", weight: w?.ml, active: h?.signals?.ml_prediction },
    { signal: "Temporal consistency", method: "Current vs 7-day / 30-day activity", weight: w?.temporal, active: h?.signals?.temporal_consistency },
    { signal: "Anomaly", method: h?.anomaly_model || "Isolation Forest", weight: w?.anomaly, active: h?.signals?.anomaly_detection },
    { signal: "Spatial verification", method: h?.spatial_model || "DBSCAN", weight: w?.spatial, active: h?.signals?.spatial_verification },
  ];
  const signalColumns = [
    { key: "signal", label: "Signal" },
    { key: "method", label: "Method" },
    { key: "weight", label: "Consensus weight", align: "right", render: (r) => (r.weight === undefined ? "—" : `${Math.round(r.weight * 100)}%`) },
    { key: "active", label: "API status", align: "center", render: (r) => <span className={`tag ${r.active ? "tag-ok" : "tag-warn"}`}>{r.active ? "Active" : h ? "Inactive" : "…"}</span> },
  ];

  return (
    <>
      <PageHeader eyebrow="Methods & validation" title="Research & about" subtitle="GARUDA AI is an AI-driven crime pattern analysis and public safety intelligence system under development." />

      <Panel title="How GARUDA works" subtitle="From observed records to a model risk estimate">
        <ol className="pipeline">
          {PIPELINE.map((step, i) => (
            <li key={step.title}><span className="pipeline-n">{i + 1}</span><strong>{step.title}</strong><span>{step.text}</span></li>
          ))}
        </ol>
      </Panel>

      <div className="grid grid-2">
        <Panel title="Signals in the consensus layer" subtitle="Weights and model names come from the running API and evaluation artifacts" request={h ? undefined : health}>
          <DataTable columns={signalColumns} rows={signalRows} rowKey={(r) => r.signal} pageSize={6} dense />
          {evaluation.data?.protocol?.default_threshold !== undefined && <p className="chart-note">Default consensus threshold: {evaluation.data.protocol.default_threshold}.</p>}
        </Panel>
        <Panel title="Model features" subtitle="Inputs expected by the deployed classifier" request={h ? undefined : health}>
          <ul className="chip-list">{(h?.features || []).map((f) => <li key={f}><code>{f}</code></li>)}</ul>
        </Panel>
      </div>

      <Callout tone="warn" title="Validation status">
        <p>The API and dashboard are connected and returning responses. That verifies the software path, not the predictive quality of the model.</p>
        <p>
          Prior experiments showed modest discrimination
          {e4 ? <> — the deployed configuration scores ROC-AUC {fmtNum(e4["ROC-AUC Mean"], 3)} on strict held-out dates (0.50 is chance)</> : null}
          , so claims about accuracy or operational effectiveness should be based on the evaluation metrics and limitations documented in the research artifacts.
        </p>
      </Callout>

      <Panel title="Known limitations" subtitle="What this dashboard cannot tell you">
        <ul className="plain-list spaced">
          <li>The Chicago data is a local snapshot ({snapshot}); it is not guaranteed to be the complete city record.</li>
          <li>Hotspots shown on the map are <strong>observed historical density</strong>. A beat with many past incidents is not thereby a confirmed future hotspot.</li>
          <li>Model estimates are produced only on demand for a single beat and are labelled separately from observed data everywhere.</li>
          <li>The input-based API temporal calculation has not yet been confirmed equivalent to the history-based feature used during training.</li>
          <li>Beat coordinates are medians of recorded incident locations, not official beat boundaries; no boundary polygons are available in the project data.</li>
          <li>Records without a known time are stamped 00:00:00 by the source and are left out of hour-of-day views; records without coordinates are left off the map.</li>
        </ul>
      </Panel>
    </>
  );
}
