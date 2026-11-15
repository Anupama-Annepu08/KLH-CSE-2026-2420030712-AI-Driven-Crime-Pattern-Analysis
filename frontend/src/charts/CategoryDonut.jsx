import { useMemo } from "react";
import { Cell, Pie, PieChart, ResponsiveContainer, Tooltip } from "recharts";
import ChartTooltip from "./ChartTooltip";
import { COLORS } from "../lib/theme";
import { fmtInt, fmtPct, titleCase } from "../lib/format";

// Top `top` categories + "Other". Slices/legend rows are clickable to cross-filter.
export default function CategoryDonut({ categories, colorFor, top = 6, onToggle, activeKeys = [], centerLabel = "incidents", height = 230, palette }) {
  const { slices, total } = useMemo(() => {
    const sum = categories.reduce((s, c) => s + c.count, 0);
    const head = categories.slice(0, top).map((c, i) => ({ key: c.category, name: titleCase(c.category), value: c.count, color: palette ? palette[i % palette.length] : colorFor(c.category) }));
    const rest = categories.slice(top).reduce((s, c) => s + c.count, 0);
    if (rest > 0) head.push({ key: "__other", name: `Other (${categories.length - top})`, value: rest, color: COLORS.slate });
    return { slices: head, total: sum };
  }, [categories, colorFor, top, palette]);

  if (!slices.length) return null;
  const anyActive = activeKeys.length > 0;

  return (
    <div className="donut">
      <div className="donut-chart" style={{ height }}>
        <ResponsiveContainer width="100%" height="100%">
          <PieChart>
            <Tooltip content={<ChartTooltip valueFormatter={(v) => `${fmtInt(v)} (${fmtPct(v / total)})`} />} />
            <Pie data={slices} dataKey="value" nameKey="name" innerRadius="62%" outerRadius="88%" paddingAngle={2} stroke="none" isAnimationActive={false}
              onClick={(entry) => entry?.key && entry.key !== "__other" && onToggle && onToggle(entry.key)}>
              {slices.map((s) => (
                <Cell key={s.key} fill={s.color} fillOpacity={anyActive && !activeKeys.includes(s.key) ? 0.35 : 1} style={{ cursor: onToggle && s.key !== "__other" ? "pointer" : "default" }} />
              ))}
            </Pie>
          </PieChart>
        </ResponsiveContainer>
        <div className="donut-center">
          <strong>{fmtInt(total)}</strong>
          <span>{centerLabel}</span>
        </div>
      </div>
      <ul className="donut-legend">
        {slices.map((s) => (
          <li key={s.key}>
            <button type="button" disabled={!onToggle || s.key === "__other"} onClick={() => onToggle && onToggle(s.key)} aria-pressed={activeKeys.includes(s.key)}>
              <i style={{ background: s.color }} />
              <span>{s.name}</span>
              <strong>{fmtPct(s.value / total)}</strong>
            </button>
          </li>
        ))}
      </ul>
    </div>
  );
}
