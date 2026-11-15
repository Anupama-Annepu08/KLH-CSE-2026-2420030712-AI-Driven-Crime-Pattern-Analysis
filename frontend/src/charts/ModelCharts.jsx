import { Bar, BarChart, CartesianGrid, Cell, ErrorBar, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import ChartTooltip from "./ChartTooltip";
import { COLORS } from "../lib/theme";
import { fmtNum } from "../lib/format";

const axisTick = { fill: COLORS.axis, fontSize: 11 };

// Metric per model, with a reference line (e.g. 0.5 = chance for ROC-AUC).
export function ModelMetricChart({ models, metric, reference, referenceLabel, height = 300, highlight = "GARUDA Hybrid", domain = [0, 1] }) {
  const data = models.map((m) => ({ name: m.Model, value: Number(m[metric]) }));
  return (
    <div className="chart" style={{ height }}>
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} margin={{ top: 14, right: 12, left: -6, bottom: 0 }} barCategoryGap="22%">
          <CartesianGrid stroke={COLORS.grid} vertical={false} />
          <XAxis dataKey="name" tick={axisTick} tickLine={false} axisLine={{ stroke: COLORS.grid }} interval={0} tickFormatter={(v) => v.replace("GARUDA ", "").replace(" Neural Network", "").replace("HistGradientBoosting", "HistGB").replace("Logistic Regression", "LogReg")} />
          <YAxis tick={axisTick} tickLine={false} axisLine={false} domain={domain} tickFormatter={(v) => v.toFixed(2)} width={42} />
          <Tooltip cursor={{ fill: "rgba(255,255,255,0.04)" }} content={<ChartTooltip valueFormatter={(v) => fmtNum(v, 4)} />} />
          {reference !== undefined && (
            <ReferenceLine y={reference} stroke={COLORS.amber} strokeDasharray="5 4" label={{ value: referenceLabel, fill: COLORS.amber, fontSize: 11, position: "insideTopRight" }} />
          )}
          <Bar dataKey="value" name={metric} radius={[4, 4, 0, 0]} isAnimationActive={false}>
            {data.map((d) => (
              <Cell key={d.name} fill={d.name === highlight ? COLORS.accent : COLORS.blue} fillOpacity={d.name === highlight ? 1 : 0.7} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

// ROC-AUC mean ± std over repeated seeds for each ablation experiment.
export function AblationChart({ rows, height = 280, highlightPrefix = "E4" }) {
  const data = rows.map((r) => ({
    name: String(r.Experiment).split(" — ")[0],
    full: r.Experiment,
    value: Number(r["ROC-AUC Mean"]),
    err: Number(r["ROC-AUC Std"]) || 0,
  }));
  const lo = Math.min(...data.map((d) => d.value - d.err));
  const hi = Math.max(...data.map((d) => d.value + d.err));
  const domain = [Math.floor((Math.min(lo, 0.5) - 0.01) * 100) / 100, Math.ceil((hi + 0.01) * 100) / 100];
  return (
    <div className="chart" style={{ height }}>
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} margin={{ top: 14, right: 12, left: -6, bottom: 0 }} barCategoryGap="24%">
          <CartesianGrid stroke={COLORS.grid} vertical={false} />
          <XAxis dataKey="name" tick={axisTick} tickLine={false} axisLine={{ stroke: COLORS.grid }} />
          <YAxis tick={axisTick} tickLine={false} axisLine={false} domain={domain} tickFormatter={(v) => v.toFixed(2)} width={42} />
          <Tooltip cursor={{ fill: "rgba(255,255,255,0.04)" }} content={<ChartTooltip labelFormatter={(l, p) => p?.[0]?.payload?.full || l} valueFormatter={(v, p) => `${fmtNum(v, 4)} ± ${fmtNum(p.payload.err, 4)}`} />} />
          <ReferenceLine y={0.5} stroke={COLORS.amber} strokeDasharray="5 4" label={{ value: "chance (0.50)", fill: COLORS.amber, fontSize: 11, position: "insideTopRight" }} />
          <Bar dataKey="value" name="ROC-AUC (mean ± std)" radius={[4, 4, 0, 0]} isAnimationActive={false}>
            {data.map((d) => (
              <Cell key={d.name} fill={d.name.startsWith(highlightPrefix) ? COLORS.accent : COLORS.blue} fillOpacity={d.name.startsWith(highlightPrefix) ? 1 : 0.7} />
            ))}
            <ErrorBar dataKey="err" stroke="#e8ecf4" strokeWidth={1.4} width={6} />
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

export function ThresholdChart({ rows, defaultThreshold, height = 300 }) {
  const data = rows.map((r) => ({
    threshold: Number(r.Threshold),
    Precision: Number(r.Precision),
    Sensitivity: Number(r.Sensitivity),
    Specificity: Number(r.Specificity),
    "F1 Score": Number(r["F1 Score"]),
  }));
  return (
    <div className="chart" style={{ height }}>
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data} margin={{ top: 26, right: 14, left: -6, bottom: 0 }}>
          <CartesianGrid stroke={COLORS.grid} vertical={false} />
          <XAxis dataKey="threshold" tick={axisTick} tickLine={false} axisLine={{ stroke: COLORS.grid }} type="number" domain={["dataMin", "dataMax"]} tickFormatter={(v) => v.toFixed(2)} />
          <YAxis tick={axisTick} tickLine={false} axisLine={false} domain={[0, 1]} tickFormatter={(v) => v.toFixed(1)} width={36} />
          <Tooltip content={<ChartTooltip labelFormatter={(l) => `Consensus threshold ${Number(l).toFixed(2)}`} valueFormatter={(v) => fmtNum(v, 3)} />} />
          <Legend iconType="plainline" wrapperStyle={{ fontSize: 12, color: COLORS.text }} />
          {defaultThreshold !== undefined && (
            <ReferenceLine x={defaultThreshold} stroke={COLORS.text} strokeDasharray="3 3" label={{ value: `default ${defaultThreshold}`, fill: COLORS.text, fontSize: 11, position: "top" }} />
          )}
          <Line type="monotone" dataKey="Sensitivity" stroke={COLORS.accent} strokeWidth={2} dot={false} isAnimationActive={false} />
          <Line type="monotone" dataKey="Specificity" stroke={COLORS.teal} strokeWidth={2} dot={false} isAnimationActive={false} />
          <Line type="monotone" dataKey="Precision" stroke={COLORS.blue} strokeWidth={2} dot={false} isAnimationActive={false} />
          <Line type="monotone" dataKey="F1 Score" stroke={COLORS.purple} strokeWidth={2} dot={false} isAnimationActive={false} />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}
