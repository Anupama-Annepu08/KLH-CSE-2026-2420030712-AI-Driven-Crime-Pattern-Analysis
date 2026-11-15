// Shared dark tooltip for recharts. `rows` can override how each payload entry is shown.
export default function ChartTooltip({ active, payload, label, labelFormatter, valueFormatter, extra }) {
  if (!active || !payload || !payload.length) return null;
  const heading = labelFormatter ? labelFormatter(label, payload) : label;
  const entries = payload.filter((p) => p.value !== null && p.value !== undefined && p.name !== "_hidden");
  return (
    <div className="chart-tooltip">
      {heading !== undefined && heading !== null && <div className="chart-tooltip-title">{heading}</div>}
      {entries.map((p) => (
        <div className="chart-tooltip-row" key={p.dataKey || p.name}>
          <i style={{ background: p.color || p.stroke || p.fill }} />
          <span>{p.name}</span>
          <strong>{valueFormatter ? valueFormatter(p.value, p) : Number(p.value).toLocaleString()}</strong>
        </div>
      ))}
      {extra && <div className="chart-tooltip-extra">{extra(payload)}</div>}
    </div>
  );
}
