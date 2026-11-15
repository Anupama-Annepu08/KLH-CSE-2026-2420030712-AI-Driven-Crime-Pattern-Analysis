import { fmtInt, fmtPct, fmtSigned, hourLabel, shortDate, titleCase } from "./format";

const WEEKDAYS = { Mon: "Monday", Tue: "Tuesday", Wed: "Wednesday", Thu: "Thursday", Fri: "Friday", Sat: "Saturday", Sun: "Sunday" };

// Plain-language findings computed directly from the /chicago/explore response. Descriptive only.
export function buildInsights(explore) {
  if (!explore?.totals?.records) return [];
  const out = [];

  const top = explore.categories?.[0];
  if (top) out.push({ icon: "analysis", text: `${titleCase(top.category)} is the most common category: ${fmtInt(top.count)} incidents (${fmtPct(top.share)} of the selection).` });

  const rvp = explore.recent_vs_prior;
  if (rvp?.metrics?.records) {
    const m = rvp.metrics.records;
    out.push({
      icon: m.change_pct > 0 ? "up" : "down",
      text: `Last 7 complete days (${shortDate(rvp.recent_start)}–${shortDate(rvp.recent_end)}): ${fmtInt(m.recent)} incidents, ${fmtSigned(m.change_pct)} vs the 7 days before.`,
    });
  }

  const hours = explore.by_hour || [];
  const peak = hours.reduce((a, b) => (b.count > (a?.count ?? -1) ? b : a), null);
  if (peak && peak.count > 0) {
    out.push({ icon: "clock", text: `Among records with a known time, incidents peak around ${hourLabel(peak.hour)} (${fmtInt(peak.count)}). ${fmtPct(explore.time_unknown?.share, 1)} of records carry no time and are excluded from this view.` });
  }

  const days = explore.by_weekday || [];
  const busiest = days.reduce((a, b) => (b.count > (a?.count ?? -1) ? b : a), null);
  if (busiest && busiest.count > 0) out.push({ icon: "overview", text: `${WEEKDAYS[busiest.label] || busiest.label} has the most incidents overall (${fmtInt(busiest.count)}).` });

  const an = explore.anomalies || [];
  if (an.length) {
    const a = an[0];
    out.push({ icon: "alert", text: `${an.length} day${an.length === 1 ? "" : "s"} deviate strongly from the typical weekday level. Largest: ${shortDate(a.date)} (${fmtSigned(a.deviation_pct, 0)} vs typical ${WEEKDAYS[a.weekday] || a.weekday}).` });
  } else {
    out.push({ icon: "info", text: "No complete day deviates strongly from its typical weekday level in this selection." });
  }

  const beat = explore.top_beats?.[0];
  if (beat) out.push({ icon: "map", text: `Beat ${beat.beat} has the most observed records (${fmtInt(beat.count)}, ${fmtPct(beat.share)} of the selection). This describes the past, not future risk.` });

  return out;
}

export function deployedModelRow(evaluation) {
  return (evaluation?.ablation_summary || []).find((r) => String(r.Experiment).startsWith("E4")) || null;
}
