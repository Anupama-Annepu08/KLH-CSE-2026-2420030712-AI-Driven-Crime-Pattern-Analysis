import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import ChartTooltip from "./ChartTooltip";
import { COLORS } from "../lib/theme";
import { fmtCompact, fmtInt, hourLabel } from "../lib/format";

function IntensityBars({ data, xKey, nameFormatter, height, tickFormatter, interval }) {
  const max = Math.max(1, ...data.map((d) => d.count));
  return (
    <div className="chart" style={{ height }}>
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} margin={{ top: 8, right: 8, left: -10, bottom: 0 }} barCategoryGap="18%">
          <CartesianGrid stroke={COLORS.grid} vertical={false} />
          <XAxis dataKey={xKey} tickFormatter={tickFormatter} tick={{ fill: COLORS.axis, fontSize: 11 }} tickLine={false} axisLine={{ stroke: COLORS.grid }} interval={interval} />
          <YAxis tick={{ fill: COLORS.axis, fontSize: 11 }} tickLine={false} axisLine={false} tickFormatter={fmtCompact} width={44} />
          <Tooltip cursor={{ fill: "rgba(255,255,255,0.04)" }} content={<ChartTooltip labelFormatter={nameFormatter} valueFormatter={(v) => `${fmtInt(v)} incidents`} />} />
          <Bar dataKey="count" name="Incidents" radius={[4, 4, 0, 0]} isAnimationActive={false}>
            {data.map((d) => (
              <Cell key={d[xKey]} fill={COLORS.accent} fillOpacity={0.3 + 0.7 * (d.count / max)} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

export function HourChart({ data, height = 220 }) {
  if (!data?.length) return null;
  return <IntensityBars data={data} xKey="hour" height={height} interval={2} tickFormatter={(h) => String(h).padStart(2, "0")} nameFormatter={(h) => `${hourLabel(h)}–${hourLabel((h + 1) % 24)}`} />;
}

export function WeekdayChart({ data, height = 220 }) {
  if (!data?.length) return null;
  return <IntensityBars data={data} xKey="label" height={height} nameFormatter={(l) => l} />;
}
