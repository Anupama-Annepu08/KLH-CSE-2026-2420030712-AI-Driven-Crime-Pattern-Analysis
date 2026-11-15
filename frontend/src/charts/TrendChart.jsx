import { useId, useMemo } from "react";
import { Area, CartesianGrid, ComposedChart, Line, ReferenceDot, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import ChartTooltip from "./ChartTooltip";
import { COLORS } from "../lib/theme";
import { fmtCompact, shortDate, titleCase } from "../lib/format";

function tickLabel(value, granularity) {
  if (granularity === "monthly") {
    const d = new Date(`${value}-01T00:00:00`);
    return Number.isNaN(d.getTime()) ? value : d.toLocaleDateString("en-US", { month: "short", year: "2-digit" });
  }
  return shortDate(value);
}

// mode "total": area of all incidents (+ optional weekday baseline and flagged unusual days)
// mode "category": one line per top category
export default function TrendChart({ series = [], daily = [], anomalies = [], granularity = "daily", mode = "total", categories = [], colorFor, showBaseline = true, height = 300 }) {
  const gradientId = useId().replace(/:/g, "");

  const data = useMemo(() => {
    const expectedByDate = new Map(daily.map((d) => [d.date, d.expected]));
    return series.map((row, i) => {
      const next = series[i + 1];
      const blanked = mode === "category" && row.partial ? Object.fromEntries(categories.map((c) => [c, null])) : {};
      return {
        ...row,
        ...blanked,
        complete: row.partial ? null : row.count,
        // partial periods are drawn as a dashed continuation so they aren't mistaken for a real drop
        partialValue: row.partial || (next && next.partial) ? row.count : null,
        expected: granularity === "daily" ? expectedByDate.get(row.period) ?? null : null,
      };
    });
  }, [series, daily, granularity, mode, categories]);

  if (!data.length) return null;
  const anomalyPoints = granularity === "daily" && mode === "total" ? anomalies.filter((a) => data.some((d) => d.period === a.date)) : [];

  const tooltip = (
    <Tooltip
      cursor={{ stroke: COLORS.axis, strokeDasharray: "3 3" }}
      content={
        <ChartTooltip
          labelFormatter={(label) => (granularity === "monthly" ? label : `${shortDate(label)}${granularity === "weekly" ? " (week of)" : ""}, ${label.slice(0, 4)}`)}
          extra={(payload) => {
            const row = payload[0]?.payload;
            if (!row) return null;
            const lines = [];
            if (row.partial) lines.push("Partial period — not a real drop");
            if (mode === "total" && row.expected) {
              const dev = ((row.count - row.expected) / row.expected) * 100;
              lines.push(`${dev >= 0 ? "+" : "−"}${Math.abs(dev).toFixed(0)}% vs typical weekday`);
            }
            return lines.length ? lines.map((l) => <div key={l}>{l}</div>) : null;
          }}
        />
      }
    />
  );

  return (
    <div className="chart" style={{ height }}>
      <ResponsiveContainer width="100%" height="100%">
        <ComposedChart data={data} margin={{ top: 10, right: 14, left: -8, bottom: 0 }}>
          <defs>
            <linearGradient id={gradientId} x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor={COLORS.accent} stopOpacity={0.38} />
              <stop offset="100%" stopColor={COLORS.accent} stopOpacity={0.02} />
            </linearGradient>
          </defs>
          <CartesianGrid stroke={COLORS.grid} vertical={false} />
          <XAxis dataKey="period" tickFormatter={(v) => tickLabel(v, granularity)} tick={{ fill: COLORS.axis, fontSize: 11 }} tickLine={false} axisLine={{ stroke: COLORS.grid }} minTickGap={28} />
          <YAxis tick={{ fill: COLORS.axis, fontSize: 11 }} tickLine={false} axisLine={false} tickFormatter={fmtCompact} width={48} />
          {tooltip}
          {mode === "total" ? (
            <>
              <Area type="monotone" dataKey="complete" name="Incidents" stroke={COLORS.accent} strokeWidth={2} fill={`url(#${gradientId})`} dot={false} activeDot={{ r: 4 }} connectNulls={false} isAnimationActive={false} />
              <Area type="monotone" dataKey="partialValue" name="Incidents (partial)" stroke={COLORS.accentSoft} strokeWidth={2} strokeDasharray="4 4" fill="none" dot={false} connectNulls={false} legendType="none" isAnimationActive={false} />
              {showBaseline && granularity === "daily" && (
                <Line type="monotone" dataKey="expected" name="Typical for weekday" stroke={COLORS.blue} strokeWidth={1.5} strokeDasharray="5 4" dot={false} isAnimationActive={false} />
              )}
              {anomalyPoints.map((a) => (
                <ReferenceDot key={a.date} x={a.date} y={a.count} r={5} fill={COLORS.accent} stroke="#fff" strokeWidth={1.5} ifOverflow="visible" />
              ))}
            </>
          ) : (
            categories.map((c) => (
              <Line key={c} type="monotone" dataKey={c} name={titleCase(c)} stroke={colorFor ? colorFor(c) : COLORS.accent} strokeWidth={2} dot={false} isAnimationActive={false} />
            ))
          )}
        </ComposedChart>
      </ResponsiveContainer>
    </div>
  );
}

export function TrendLegend({ mode, categories, colorFor, showBaseline, granularity, hasAnomalies }) {
  if (mode === "category") {
    return (
      <ul className="legend">
        {categories.map((c) => (
          <li key={c}><i style={{ background: colorFor(c) }} />{titleCase(c)}</li>
        ))}
      </ul>
    );
  }
  return (
    <ul className="legend">
      <li><i style={{ background: COLORS.accent }} />Incidents</li>
      {showBaseline && granularity === "daily" && <li><i className="dash" style={{ borderColor: COLORS.blue }} />Typical for weekday (median)</li>}
      <li><i className="dash" style={{ borderColor: COLORS.accentSoft }} />Partial period</li>
      {hasAnomalies && <li><i className="dot" style={{ background: COLORS.accent }} />Unusual day</li>}
    </ul>
  );
}

