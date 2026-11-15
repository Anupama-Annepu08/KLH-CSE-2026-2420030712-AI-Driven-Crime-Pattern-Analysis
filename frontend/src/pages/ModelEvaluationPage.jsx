import { useMemo, useState } from "react";
import PageHeader from "../components/PageHeader";
import Panel from "../components/Panel";
import KpiCard from "../components/KpiCard";
import Callout from "../components/Callout";
import DataTable from "../components/DataTable";
import Segmented from "../components/Segmented";
import RankBars from "../charts/RankBars";
import { AblationChart, ModelMetricChart, ThresholdChart } from "../charts/ModelCharts";
import { useApi } from "../hooks/useApi";
import { deployedModelRow } from "../lib/insights";
import { COLORS } from "../lib/theme";
import { fmtInt, fmtNum, fmtPct, titleCase } from "../lib/format";

const METRICS = [
  { value: "ROC-AUC", label: "ROC-AUC" },
  { value: "PR-AUC", label: "PR-AUC" },
  { value: "Accuracy", label: "Accuracy" },
  { value: "Sensitivity", label: "Sensitivity" },
  { value: "F1 Score", label: "F1" },
  { value: "MCC", label: "MCC" },
];

function ConfusionMatrix({ row }) {
  const cells = [
    { label: "True negative", value: row.TN, tone: "good" },
    { label: "False positive", value: row.FP, tone: "bad" },
    { label: "False negative", value: row.FN, tone: "bad" },
    { label: "True positive", value: row.TP, tone: "good" },
  ];
  const total = cells.reduce((s, c) => s + Number(c.value), 0);
  return (
    <div className="confusion" role="table" aria-label="Confusion matrix for GARUDA Hybrid">
      <span className="confusion-axis top-l">Predicted: not high-risk</span>
      <span className="confusion-axis top-r">Predicted: high-risk</span>
      <span className="confusion-axis left-t">Actual: not high-risk</span>
      <span className="confusion-axis left-b">Actual: high-risk</span>
      {cells.map((c) => (
        <div key={c.label} className={`confusion-cell ${c.tone}`} role="cell">
          <strong>{fmtInt(c.value)}</strong>
          <span>{c.label}</span>
          <em>{fmtPct(Number(c.value) / total)}</em>
        </div>
      ))}
    </div>
  );
}

export default function ModelEvaluationPage() {
  const request = useApi("/model/evaluation");
  const [metric, setMetric] = useState("ROC-AUC");
  const d = request.data;

  const models = useMemo(() => d?.models || [], [d]);
  const hybrid = models.find((m) => m.Model === "GARUDA Hybrid");
  const baseline = d?.baseline;
  const e4 = deployedModelRow(d);
  const split = d?.split_audit;
  const protocol = d?.protocol;

  const reference = useMemo(() => {
    if (!baseline) return {};
    if (metric === "ROC-AUC") return { value: 0.5, label: "chance 0.50", domain: [0.4, 0.65] };
    if (metric === "PR-AUC") return { value: baseline.positive_rate, label: `no-skill ${fmtNum(baseline.positive_rate, 3)}`, domain: [0.3, 0.5] };
    if (metric === "Accuracy") return { value: baseline.majority_class_accuracy, label: `always “not high-risk” ${fmtNum(baseline.majority_class_accuracy, 3)}`, domain: [0.4, 0.7] };
    if (metric === "MCC") return { value: 0, label: "no skill 0", domain: [-0.02, 0.1] };
    return { domain: [0, 1] };
  }, [metric, baseline]);

  const modelColumns = [
    { key: "Model", label: "Model", render: (r) => (r.Model === "GARUDA Hybrid" ? <strong className="text-accent">{r.Model}</strong> : r.Model) },
    { key: "Accuracy", label: "Accuracy", align: "right", render: (r) => fmtNum(r.Accuracy, 3) },
    { key: "Precision", label: "Precision", align: "right", render: (r) => fmtNum(r.Precision, 3) },
    { key: "Sensitivity", label: "Sensitivity", align: "right", render: (r) => fmtNum(r.Sensitivity, 3) },
    { key: "Specificity", label: "Specificity", align: "right", render: (r) => fmtNum(r.Specificity, 3) },
    { key: "F1 Score", label: "F1", align: "right", render: (r) => fmtNum(r["F1 Score"], 3) },
    { key: "ROC-AUC", label: "ROC-AUC", align: "right", render: (r) => fmtNum(r["ROC-AUC"], 3) },
    { key: "PR-AUC", label: "PR-AUC", align: "right", render: (r) => fmtNum(r["PR-AUC"], 3) },
    { key: "MCC", label: "MCC", align: "right", render: (r) => fmtNum(r.MCC, 3) },
  ];
  const ablationColumns = [
    { key: "Experiment", label: "Configuration", render: (r) => (String(r.Experiment).startsWith("E4") ? <strong className="text-accent">{r.Experiment}</strong> : r.Experiment) },
    { key: "ROC-AUC Mean", label: "ROC-AUC", align: "right", render: (r) => `${fmtNum(r["ROC-AUC Mean"], 3)} ± ${fmtNum(r["ROC-AUC Std"], 3)}` },
    { key: "Sensitivity Mean", label: "Sens.", align: "right", render: (r) => fmtNum(r["Sensitivity Mean"], 3) },
    { key: "F1 Score Mean", label: "F1", align: "right", render: (r) => fmtNum(r["F1 Score Mean"], 3) },
  ];

  const belowBaseline = hybrid && baseline && hybrid.Accuracy < baseline.majority_class_accuracy;

  return (
    <>
      <PageHeader eyebrow="Validation" title="Model evaluation" subtitle="Strict target-date hold-out results read directly from results/strict_v1. Dashboard filters do not apply here — the evaluation uses its own fixed test period." />

      {request.error && !d && <Panel request={request} />}
      {!d && !request.error && <Panel request={request} minHeight={200} />}

      {d && d.missing_files.length > 0 && (
        <Callout tone="warn" title="Some evaluation files are missing">
          {d.missing_files.join(", ")}. Run the strict evaluation (garuda_strict_evaluation_runner.py) to regenerate them; sections that depend on them are empty.
        </Callout>
      )}

      {d && hybrid && baseline && (
        <Callout tone="warn" title="Read this first">
          On the held-out dates, GARUDA Hybrid reaches {fmtPct(hybrid.Accuracy)} accuracy — {belowBaseline ? "below" : "above"} the {fmtPct(baseline.majority_class_accuracy)} you would get by always answering “not high-risk”. It flags only {fmtPct(hybrid.Sensitivity)} of the high-risk days (sensitivity), and ROC-AUC is {fmtNum(hybrid["ROC-AUC"], 3)} where 0.50 is chance. The pipeline runs end to end, but these results show weak discrimination — present it as exploratory.
        </Callout>
      )}

      {d && (
        <section className="kpi-grid" aria-label="Evaluation summary">
          <KpiCard label="Test rows" icon="database" tone="blue" value={fmtInt(split?.test_rows)} sub={split ? `${split.test_feature_date_start} → ${split.test_feature_date_end}` : ""} />
          <KpiCard label="Deployed config ROC-AUC" icon="model" tone="warn" caution value={e4 ? fmtNum(e4["ROC-AUC Mean"], 3) : "—"} sub={e4 ? `E4 · ±${fmtNum(e4["ROC-AUC Std"], 3)} over ${e4.Seed_Count} seeds · 0.50 = chance` : ""} />
          <KpiCard label="Hybrid accuracy" icon="shield" tone="blue" value={hybrid ? fmtPct(hybrid.Accuracy) : "—"} sub={baseline ? `baseline (always negative): ${fmtPct(baseline.majority_class_accuracy)}` : ""} />
          <KpiCard label="Hybrid sensitivity" icon="alert" tone="warn" value={hybrid ? fmtPct(hybrid.Sensitivity) : "—"} sub={hybrid ? `${fmtInt(hybrid.TP)} of ${fmtInt(Number(hybrid.TP) + Number(hybrid.FN))} high-risk days caught` : ""} />
          <KpiCard label="Positive class share" icon="analysis" tone="blue" value={baseline ? fmtPct(baseline.positive_rate) : "—"} sub="high-risk days in the test period" />
        </section>
      )}

      {d && models.length > 0 && (
        <div className="grid grid-trend">
          <Panel title="Model comparison" subtitle="Eight models on the same strict hold-out split"
            actions={<Segmented label="Metric" value={metric} onChange={setMetric} options={METRICS} />}
            footer={<span className="foot-note">The orange bar is GARUDA Hybrid. The dashed line is the no-skill reference for the chosen metric.</span>}>
            <ModelMetricChart models={models} metric={metric} reference={reference.value} referenceLabel={reference.label} domain={reference.domain || [0, 1]} />
          </Panel>
          {hybrid && (
            <Panel title="GARUDA Hybrid confusion matrix" subtitle={`Default consensus threshold ${protocol?.default_threshold ?? "—"}`}>
              <ConfusionMatrix row={hybrid} />
            </Panel>
          )}
        </div>
      )}

      {d && models.length > 0 && (
        <Panel title="All metrics" subtitle="Click a column header to sort">
          <DataTable columns={modelColumns} rows={models} rowKey={(r) => r.Model} pageSize={10} defaultSort={{ key: "ROC-AUC", dir: "desc" }} caption="Model comparison metrics" />
        </Panel>
      )}

      {d && d.ablation_summary.length > 0 && (
        <div className="grid grid-2">
          <Panel title="Signal ablation (E1–E8)" subtitle={`ROC-AUC mean ± std over ${d.ablation_summary[0].Seed_Count} seeds`}>
            <AblationChart rows={d.ablation_summary} />
          </Panel>
          <Panel title="Ablation details" subtitle="Which signals are combined in each configuration">
            <DataTable columns={ablationColumns} rows={d.ablation_summary} rowKey={(r) => r.Experiment} pageSize={8} dense />
          </Panel>
        </div>
      )}

      <div className="grid grid-2">
        {d && d.thresholds.length > 0 && (
          <Panel title="Threshold sensitivity" subtitle="GARUDA Hybrid metrics as the consensus threshold changes" footer={<span className="foot-note">Raising the threshold buys specificity and precision at the cost of sensitivity.</span>}>
            <ThresholdChart rows={d.thresholds} defaultThreshold={protocol?.default_threshold} />
          </Panel>
        )}
        {d && d.feature_importance.length > 0 && (
          <Panel title="XGBoost feature importance" subtitle="Built-in importance of the deployed classifier" footer={<span className="foot-note">Importance describes what the model uses, not whether the feature predicts crime. A value of 0 means the feature was never used in a split.</span>}>
            <RankBars
              items={d.feature_importance.map((f) => ({ key: f.feature, label: titleCase(String(f.feature).replace(/_/g, " ")), value: Number(f.importance), color: COLORS.purple }))}
              valueFormat={(v) => fmtNum(v, 3)}
              showShare={false}
            />
          </Panel>
        )}
      </div>

      {d && split && (
        <Panel title="Evaluation protocol & split audit" subtitle={protocol?.protocol ? titleCase(String(protocol.protocol).replace(/_/g, " ")) : undefined}>
          <dl className="stat-grid">
            <div><dt>Target definition</dt><dd>{split.target_definition}</dd></div>
            <div><dt>Train feature dates</dt><dd>{split.train_feature_date_start} → {split.train_feature_date_end}</dd></div>
            <div><dt>Test feature dates</dt><dd>{split.test_feature_date_start} → {split.test_feature_date_end}</dd></div>
            <div><dt>Train / test rows</dt><dd>{fmtInt(split.train_rows)} / {fmtInt(split.test_rows)}</dd></div>
            <div><dt>Shared target dates</dt><dd>{fmtInt(split.shared_target_dates)} (no overlap)</dd></div>
            <div><dt>Seeds</dt><dd>{(protocol?.seeds || []).join(", ")}</dd></div>
          </dl>
          {split.note && <Callout tone="info" title="Audit note">{split.note}</Callout>}
        </Panel>
      )}
    </>
  );
}
